"""
Dataset for Vesuvius Challenge

关键特点:
1. 增强在 DataLoader worker (CPU) 中执行，提升吞吐
2. Lightning transfer_batch_to_device 只做 H2D
3. 增强配置: Flip×3 + RandRotated(±30°) + ShiftIntensity + GaussianNoise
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

    def __init__(
        self,
        image_paths: List[str],
        label_paths: List[str],
        transforms: Optional[MT.Compose] = None,
    ):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.load(self.image_paths[idx])
        label = np.load(self.label_paths[idx])
        frag_id = Path(self.image_paths[idx]).stem

        image_t = torch.from_numpy(image).half()
        label_t = torch.from_numpy(label).to(torch.uint8)

        if self.transforms is not None:
            data = {"image": image_t.float(), "label": label_t}
            data = self.transforms(data)
            image_t = data["image"].half()
            label_t = data["label"].to(torch.uint8)

        return image_t, label_t, frag_id


def split_sequential(data_dir: str, val_ratio: float = 0.2):
    """按顺序划分: 前 80% train, 后 20% val"""
    data_dir = Path(data_dir)

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"train.csv not found in {data_dir} or {data_dir.parent}/raw"
        )

    df = pd.read_csv(csv_path)

    all_images, all_labels = [], []
    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = str(data_dir / "images" / f"{vol_id}.npy")
        lbl_path = str(data_dir / "labels" / f"{vol_id}.npy")

        if os.path.exists(img_path):
            all_images.append(img_path)
            all_labels.append(lbl_path)

    train_size = int(len(all_images) * (1 - val_ratio))

    print(f"Sequential split: Train={train_size}, Val={len(all_images) - train_size}")
    return (
        all_images[:train_size],
        all_labels[:train_size],
        all_images[train_size:],
        all_labels[train_size:],
    )


class VesuviusDataModule(pl.LightningDataModule):
    """DataModule with DataLoader-worker augmentation"""

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 1,
        num_workers: int = 8,
        prefetch_factor: int = 2,
        val_ratio: float = 0.2,
        profile_timing: bool = False,
        profile_sync_cuda: bool = True,
        use_channels_last_3d: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.val_ratio = val_ratio
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = None
        self.profile_timing = profile_timing
        self.profile_sync_cuda = profile_sync_cuda
        self.use_channels_last_3d = use_channels_last_3d
        self._last_aug_time = 0.0
        self._last_h2d_time = 0.0

    def _get_train_transforms(self):
        """训练增强 (image, label 同步变换)"""
        keys = ["image", "label"]
        return MT.Compose(
            [
                MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
                MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
                MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
                # [关闭] RandRotate90d
                # MT.RandRotate90d(keys=keys, prob=0.5, spatial_axes=(1, 2)),
                MT.RandRotated(
                    keys=keys,
                    range_x=0.52,
                    range_y=0.52,
                    range_z=0.52,  # ±30° ≈ ±0.52 rad
                    prob=0.5,
                    mode=["bilinear", "nearest"],
                    padding_mode="zeros",
                ),
                # [消融实验] 暂时关闭 CoarseDropout
                # MT.RandCoarseDropoutd(
                #     keys=["image"], holes=20, spatial_size=(24, 24, 24),
                #     dropout_holes=True, fill_value=0, prob=0.5,
                # ),
                MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
                MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
            ],
            map_items=False,
        )

    def setup(self, stage=None):
        train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(
            self.data_dir, val_ratio=self.val_ratio
        )
        self.train_dataset = VesuviusDataset(
            train_imgs, train_lbls, transforms=self.train_transforms
        )
        self.val_dataset = VesuviusDataset(val_imgs, val_lbls, transforms=self.val_transforms)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        timing = self.profile_timing and getattr(self.trainer, "training", False)
        if timing and self.profile_sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter() if timing else None

        images, labels, frag_ids = batch
        if self.use_channels_last_3d:
            images = images.to(
                device,
                non_blocking=True,
                dtype=torch.float32,
                memory_format=torch.channels_last_3d,
            )
        else:
            images = images.to(device, non_blocking=True, dtype=torch.float32)

        labels = labels.to(device, non_blocking=True, dtype=torch.long)
        self._last_aug_time = 0.0

        if timing:
            if self.profile_sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            self._last_h2d_time = time.perf_counter() - t0
        else:
            self._last_h2d_time = 0.0

        return images, labels, frag_ids


if __name__ == "__main__":
    print("Testing VesuviusDataset...")

    data_dir = "../../data/npy_160_nearest"
    train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(data_dir)

    train_ds = VesuviusDataset(train_imgs, train_lbls)
    print(f"Train dataset size: {len(train_ds)}")

    image, label, frag_id = train_ds[0]
    print(f"Sample: {frag_id}")
    print(
        f"  Image: {image.shape}, {image.dtype}, range=[{image.min():.3f}, {image.max():.3f}]"
    )
    print(
        f"  Label: {label.shape}, {label.dtype}, unique={torch.unique(label).tolist()}"
    )

    print("\nTesting DataModule...")
    dm = VesuviusDataModule(data_dir, batch_size=2)
    dm.setup()

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")
    print("\nAll tests passed!")
