"""
Dataset for Vesuvius Challenge

关键特点:
1. custom_collate 返回 list (不 stack)
2. GPU 增强在 DataModule.on_after_batch_transfer() 中逐样本处理
3. 增强配置: Flip×3 + Rotate90(xy) + RandRotated(±30°) + ShiftIntensity + GaussianNoise
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import time
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

import monai.transforms as MT


class VesuviusDataset(Dataset):
    """3D CT volume dataset"""

    def __init__(self, image_paths: List[str], label_paths: List[str],
                 medial_surface_paths: Optional[List[str]] = None):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.medial_surface_paths = medial_surface_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.load(self.image_paths[idx])
        label = np.load(self.label_paths[idx])
        frag_id = Path(self.image_paths[idx]).stem

        image_t = torch.from_numpy(image).half()
        label_t = torch.from_numpy(label).to(torch.uint8)

        if self.medial_surface_paths is not None:
            ms = np.load(self.medial_surface_paths[idx])
            ms_t = torch.from_numpy(ms).to(torch.uint8)
            return image_t, label_t, ms_t, frag_id

        return image_t, label_t, frag_id


def custom_collate(batch):
    """返回 list 而不是 stack，让 on_after_batch_transfer 处理"""
    return batch


def split_sequential(data_dir: str, val_ratio: float = 0.2, load_medial_surface: bool = False):
    """按顺序划分: 前 80% train, 后 20% val"""
    data_dir = Path(data_dir)

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv not found in {data_dir} or {data_dir.parent}/raw")

    df = pd.read_csv(csv_path)

    all_images, all_labels, all_ms = [], [], []
    ms_dir = data_dir / "medial_surfaces"
    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = str(data_dir / "images" / f"{vol_id}.npy")
        lbl_path = str(data_dir / "labels" / f"{vol_id}.npy")

        if os.path.exists(img_path):
            all_images.append(img_path)
            all_labels.append(lbl_path)
            if load_medial_surface:
                all_ms.append(str(ms_dir / f"{vol_id}.npy"))

    train_size = int(len(all_images) * (1 - val_ratio))

    print(f"Sequential split: Train={train_size}, Val={len(all_images) - train_size}")
    if load_medial_surface:
        return (all_images[:train_size], all_labels[:train_size], all_ms[:train_size],
                all_images[train_size:], all_labels[train_size:], all_ms[train_size:])
    return (all_images[:train_size], all_labels[:train_size],
            all_images[train_size:], all_labels[train_size:])


class VesuviusDataModule(pl.LightningDataModule):
    """DataModule with GPU augmentation"""

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 1,
        num_workers: int = 8,
        val_ratio: float = 0.2,
        profile_timing: bool = False,
        profile_sync_cuda: bool = True,
        load_medial_surface: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = MT.Compose([])
        self.profile_timing = profile_timing
        self.profile_sync_cuda = profile_sync_cuda
        self._last_aug_time = 0.0
        self.load_medial_surface = load_medial_surface

    def _get_train_transforms(self):
        """训练增强 (image, label, ms 同步变换)"""
        keys = ["image", "label", "ms"]
        return MT.Compose([
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=0, allow_missing_keys=True),
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=1, allow_missing_keys=True),
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=2, allow_missing_keys=True),
            # [关闭] RandRotate90d
            # MT.RandRotate90d(keys=keys, prob=0.5, spatial_axes=(1, 2)),
            MT.RandRotated(
                keys=keys,
                range_x=0.52, range_y=0.52, range_z=0.52,  # ±30° ≈ ±0.52 rad
                prob=0.5,
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="zeros",
                allow_missing_keys=True,
            ),
            # [消融实验] 暂时关闭 CoarseDropout
            # MT.RandCoarseDropoutd(
            #     keys=["image"], holes=20, spatial_size=(24, 24, 24),
            #     dropout_holes=True, fill_value=0, prob=0.5,
            # ),
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
        ], map_items=False)

    def setup(self, stage=None):
        if self.load_medial_surface:
            train_imgs, train_lbls, train_ms, val_imgs, val_lbls, val_ms = split_sequential(
                self.data_dir, val_ratio=self.val_ratio, load_medial_surface=True
            )
            self.train_dataset = VesuviusDataset(train_imgs, train_lbls, train_ms)
            self.val_dataset = VesuviusDataset(val_imgs, val_lbls, val_ms)
        else:
            train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(
                self.data_dir, val_ratio=self.val_ratio
            )
            self.train_dataset = VesuviusDataset(train_imgs, train_lbls)
            self.val_dataset = VesuviusDataset(val_imgs, val_lbls)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, collate_fn=custom_collate,
            pin_memory=True, persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None, drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, collate_fn=custom_collate,
            pin_memory=True, persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if not isinstance(batch, list):
            return batch

        device = self.trainer.strategy.root_device
        transforms = self.train_transforms if self.trainer.training else self.val_transforms

        # 解析 batch (支持有/无 medial_surface)
        has_ms = len(batch[0]) == 4
        if has_ms:
            images = torch.stack([x for x, y, ms, fid in batch]).to(device, non_blocking=True)
            labels = torch.stack([y for x, y, ms, fid in batch]).to(device, non_blocking=True)
            medial_surfaces = torch.stack([ms for x, y, ms, fid in batch]).to(device, non_blocking=True)
            frag_ids = [fid for x, y, ms, fid in batch]
        else:
            images = torch.stack([x for x, y, fid in batch]).to(device, non_blocking=True)
            labels = torch.stack([y for x, y, fid in batch]).to(device, non_blocking=True)
            frag_ids = [fid for x, y, fid in batch]

        timing_aug = self.profile_timing and self.trainer.training
        if timing_aug and self.profile_sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_aug_start = time.perf_counter() if timing_aug else None

        x_list, y_list, ms_list = [], [], []
        for i in range(len(frag_ids)):
            if has_ms:
                data = {"image": images[i], "label": labels[i], "ms": medial_surfaces[i]}
            else:
                data = {"image": images[i], "label": labels[i]}
            data = transforms(data)
            x_list.append(data["image"])
            y_list.append(data["label"])
            if has_ms:
                ms_list.append(data.get("ms", medial_surfaces[i]))

        if timing_aug:
            if self.profile_sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            self._last_aug_time = time.perf_counter() - t_aug_start
        else:
            self._last_aug_time = 0.0

        if has_ms:
            return torch.stack(x_list), torch.stack(y_list).long(), torch.stack(ms_list), frag_ids
        return torch.stack(x_list), torch.stack(y_list).long(), frag_ids


if __name__ == "__main__":
    print("Testing VesuviusDataset...")

    data_dir = "../data/npy_160_nearest"
    train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(data_dir)

    train_ds = VesuviusDataset(train_imgs, train_lbls)
    print(f"Train dataset size: {len(train_ds)}")

    image, label, frag_id = train_ds[0]
    print(f"Sample: {frag_id}")
    print(f"  Image: {image.shape}, {image.dtype}, range=[{image.min():.3f}, {image.max():.3f}]")
    print(f"  Label: {label.shape}, {label.dtype}, unique={torch.unique(label).tolist()}")

    print("\nTesting DataModule...")
    dm = VesuviusDataModule(data_dir, batch_size=2)
    dm.setup()

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")
    print("\nAll tests passed!")
