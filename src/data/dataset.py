"""
Dataset for Vesuvius Challenge

关键特点:
1. 增强在 DataLoader worker (CPU) 中执行，提升吞吐
2. Lightning transfer_batch_to_device 只做 H2D
3. 数据划分：分层+空间分离（各 scroll 比例均匀，无空间泄露）
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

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


def _find_csv(data_dir: Path) -> Path:
    """查找 train.csv 文件"""
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent.parent / "raw" / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"train.csv not found in {data_dir} or parent directories"
        )
    return csv_path


def split_data(data_dir: str, val_ratio: float = 0.2,
               kfold_file: Optional[str] = None, fold: Optional[int] = None):
    """
    数据划分（支持 ratio 模式和 k-fold 模式）

    模式 1 (默认): 分层 + 空间分离
        按 scroll_id 分层，每组内按 ID 排序取后 val_ratio 作为验证集

    模式 2 (k-fold): 读取预生成的 fold 文件
        kfold_file + fold 同时指定时启用

    Args:
        data_dir: 数据目录（包含 images/ 和 labels/ 子目录）
        val_ratio: 验证集比例（仅 ratio 模式）
        kfold_file: kfold_splits.json 路径（k-fold 模式）
        fold: fold 索引 0~K-1（k-fold 模式）

    Returns:
        (train_images, train_labels, val_images, val_labels)
    """
    data_dir = Path(data_dir)

    # ===== K-Fold 模式 =====
    if kfold_file is not None and fold is not None:
        from data.kfold import load_fold_split

        train_ids_str, val_ids_str = load_fold_split(kfold_file, fold)

        train_images, train_labels = [], []
        val_images, val_labels = [], []

        for vol_id in train_ids_str:
            img_path = data_dir / "images" / f"{vol_id}.npy"
            lbl_path = data_dir / "labels" / f"{vol_id}.npy"
            if img_path.exists():
                train_images.append(str(img_path))
                train_labels.append(str(lbl_path))

        for vol_id in val_ids_str:
            img_path = data_dir / "images" / f"{vol_id}.npy"
            lbl_path = data_dir / "labels" / f"{vol_id}.npy"
            if img_path.exists():
                val_images.append(str(img_path))
                val_labels.append(str(lbl_path))

        print(f"K-Fold split (fold {fold}): Train={len(train_images)}, Val={len(val_images)}")
        return train_images, train_labels, val_images, val_labels

    # ===== Ratio 模式（原始逻辑）=====
    csv_path = _find_csv(data_dir)
    df = pd.read_csv(csv_path)

    # 过滤出实际存在的文件
    existing_ids = []
    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = data_dir / "images" / f"{vol_id}.npy"
        if img_path.exists():
            existing_ids.append(vol_id)

    df = df[df["id"].isin(existing_ids)].copy()

    train_images, train_labels = [], []
    val_images, val_labels = [], []

    # 按 scroll_id 分组处理
    scroll_stats = []
    for scroll_id in sorted(df["scroll_id"].unique()):
        # 该 scroll 的所有样本，按 ID 排序（空间顺序）
        sub = df[df["scroll_id"] == scroll_id].sort_values("id")
        ids = sub["id"].tolist()

        # 后 val_ratio 作为验证集
        val_size = max(1, int(len(ids) * val_ratio))
        train_ids = ids[:-val_size]
        val_ids = ids[-val_size:]

        # 构建路径
        for vol_id in train_ids:
            train_images.append(str(data_dir / "images" / f"{vol_id}.npy"))
            train_labels.append(str(data_dir / "labels" / f"{vol_id}.npy"))

        for vol_id in val_ids:
            val_images.append(str(data_dir / "images" / f"{vol_id}.npy"))
            val_labels.append(str(data_dir / "labels" / f"{vol_id}.npy"))

        scroll_stats.append((scroll_id, len(train_ids), len(val_ids)))

    # 打印统计信息
    print(f"Data split: Train={len(train_images)}, Val={len(val_images)}")
    print("  Per-scroll distribution:")
    for scroll_id, n_train, n_val in scroll_stats:
        total = n_train + n_val
        print(f"    {scroll_id}: {n_train:3d} train + {n_val:2d} val = {total:3d} total")

    return train_images, train_labels, val_images, val_labels


class VesuviusDataModule(pl.LightningDataModule):
    """DataModule with DataLoader-worker augmentation"""

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 1,
        num_workers: int = 8,
        prefetch_factor: int = 2,
        val_ratio: float = 0.2,
        kfold_file: Optional[str] = None,
        fold: Optional[int] = None,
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
        self.kfold_file = kfold_file
        self.fold = fold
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
                MT.RandRotated(
                    keys=keys,
                    range_x=0.52,
                    range_y=0.52,
                    range_z=0.52,  # ±30° ≈ ±0.52 rad
                    prob=0.5,
                    mode=["bilinear", "nearest"],
                    padding_mode="zeros",
                ),
                MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
                MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
            ],
            map_items=False,
        )

    def setup(self, stage=None):
        train_imgs, train_lbls, val_imgs, val_lbls = split_data(
            self.data_dir, val_ratio=self.val_ratio,
            kfold_file=self.kfold_file, fold=self.fold,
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
    print()

    data_dir = "../../data/npy_160_nearest"

    # 测试数据划分
    print("=" * 60)
    train_imgs, train_lbls, val_imgs, val_lbls = split_data(data_dir)
    print()

    # 测试 Dataset
    train_ds = VesuviusDataset(train_imgs, train_lbls)
    print(f"Train dataset size: {len(train_ds)}")

    image, label, frag_id = train_ds[0]
    print(f"Sample: {frag_id}")
    print(f"  Image: {image.shape}, {image.dtype}, range=[{image.min():.3f}, {image.max():.3f}]")
    print(f"  Label: {label.shape}, {label.dtype}, unique={torch.unique(label).tolist()}")

    # 测试 DataModule
    print("\nTesting DataModule...")
    dm = VesuviusDataModule(data_dir, batch_size=2)
    dm.setup()

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")
    print("\nAll tests passed!")
