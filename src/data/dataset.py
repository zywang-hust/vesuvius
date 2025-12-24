"""
Dataset for Vesuvius Challenge

关键特点:
1. custom_collate 返回 list (不 stack)
2. GPU 增强在 DataModule.on_after_batch_transfer() 中逐样本处理
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

import monai.transforms as MT


class VesuviusDataset(Dataset):
    """
    3D CT volume dataset

    返回: (image, label, frag_id) tuple
    - image: (1, D, H, W) float16 tensor (已归一化)
    - label: (1, D, H, W) uint8 tensor (0/1/2)
    """

    def __init__(self, image_paths: List[str], label_paths: List[str]):
        self.image_paths = image_paths
        self.label_paths = label_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Returns:
            image: (1, D, H, W) float16, range [0, 1]
            label: (1, D, H, W) uint8 (0/1/2)
            frag_id: str
        """
        # 加载数据 (npy 文件已经是 (1, D, H, W) 格式)
        # 支持 float16 和 float32 格式
        image = np.load(self.image_paths[idx])
        label = np.load(self.label_paths[idx]).astype(np.uint8)

        # 获取 frag_id
        frag_id = Path(self.image_paths[idx]).stem

        # 转换为 torch tensor (直接用 half，支持 float16/float32 输入)
        image_t = torch.from_numpy(image.astype(np.float16)).half()
        label_t = torch.from_numpy(label).to(torch.uint8)

        return image_t, label_t, frag_id


def custom_collate(batch):
    """
    Custom collate function - 完全对齐 Baseline

    返回 list 而不是 stack，让 on_after_batch_transfer 处理
    """
    return batch  # 直接返回 list [(x, y, id), ...]


def split_by_scroll_id(
    data_dir: str,
    val_scroll_ids: List[int] = [26002],
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    按 scroll_id 划分训练集和验证集

    Args:
        data_dir: 数据目录 (如 ../data/npy_160)
        val_scroll_ids: 验证集 scroll_id

    Returns:
        train_images, train_labels, val_images, val_labels
    """
    data_dir = Path(data_dir)

    # 查找 train.csv
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv not found in {data_dir} or {data_dir.parent}/raw")

    df = pd.read_csv(csv_path)

    train_images, train_labels = [], []
    val_images, val_labels = [], []

    for _, row in df.iterrows():
        vol_id = row["id"]
        scroll_id = row["scroll_id"]

        img_path = str(data_dir / "images" / f"{vol_id}.npy")
        lbl_path = str(data_dir / "labels" / f"{vol_id}.npy")

        # 检查文件是否存在
        if not os.path.exists(img_path):
            continue

        if scroll_id in val_scroll_ids:
            val_images.append(img_path)
            val_labels.append(lbl_path)
        else:
            train_images.append(img_path)
            train_labels.append(lbl_path)

    print(f"Split by scroll_id: Train={len(train_images)}, Val={len(val_images)}")
    return train_images, train_labels, val_images, val_labels


def split_sequential(
    data_dir: str,
    val_ratio: float = 0.2,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    按顺序划分训练集和验证集

    前 80% 作为训练集，后 20% 作为验证集
    不做任何随机打乱

    Args:
        data_dir: 数据目录 (如 ../data/npy_160)
        val_ratio: 验证集比例 (default: 0.2 = 20%)

    Returns:
        train_images, train_labels, val_images, val_labels
    """
    data_dir = Path(data_dir)

    # 查找 train.csv
    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv not found in {data_dir} or {data_dir.parent}/raw")

    df = pd.read_csv(csv_path)

    # 收集所有样本（按原始顺序）
    all_images, all_labels = [], []
    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = str(data_dir / "images" / f"{vol_id}.npy")
        lbl_path = str(data_dir / "labels" / f"{vol_id}.npy")

        # 检查文件是否存在
        if os.path.exists(img_path):
            all_images.append(img_path)
            all_labels.append(lbl_path)

    # 按顺序划分：前 80% train，后 20% val
    train_size = int(len(all_images) * (1 - val_ratio))

    train_images = all_images[:train_size]
    train_labels = all_labels[:train_size]
    val_images = all_images[train_size:]
    val_labels = all_labels[train_size:]

    print(f"Sequential split: Train={len(train_images)}, Val={len(val_images)}")
    return train_images, train_labels, val_images, val_labels


class VesuviusDataModule(pl.LightningDataModule):
    """
    DataModule

    关键特点:
    - custom_collate 返回 list
    - GPU 增强在 on_after_batch_transfer() 中逐样本处理
    - 训练增强: Resize + RandFlip×3 + RandRotate + ShiftIntensity + GaussianNoise
    - 验证增强: 只有 Resize
    - 数据划分: 按顺序划分 (前 80% train, 后 20% val)
    """

    def __init__(
        self,
        data_dir: str,
        input_size: int = 160,
        batch_size: int = 1,
        num_workers: int = 8,
        val_ratio: float = 0.2,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.input_size = input_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio

        # 准备 GPU transforms (在 on_after_batch_transfer 中使用)
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = self._get_val_transforms()

    def _get_train_transforms(self):
        """训练增强 - 激进方案（大旋转 + 15% 遮挡，社区验证）"""
        return MT.Compose([
            # ========== 几何变换 (image, label 同步) ==========
            MT.RandFlipd(
                keys=["image", "label"],
                prob=0.5,
                spatial_axis=0,
            ),
            MT.RandFlipd(
                keys=["image", "label"],
                prob=0.5,
                spatial_axis=1,
            ),
            MT.RandFlipd(
                keys=["image", "label"],
                prob=0.5,
                spatial_axis=2,
            ),
            # 大范围旋转（社区推荐：提升旋转不变性）
            MT.RandRotated(
                keys=["image", "label"],
                range_x=0.52,   # ±30° (π/6 rad)
                range_y=0.52,
                range_z=0.52,
                prob=0.5,       # 提高到 50%
                keep_size=True,
                mode=["bilinear", "nearest"],
            ),

            # ========== 遮挡增强（只遮挡 image）==========
            MT.RandCoarseDropoutd(
                keys=["image"],           # 只遮挡输入，不遮挡标签
                holes=20,                 # 更多更小的方块
                spatial_size=(24, 24, 24), # 每块 24³，适配 160³ 输入 (~6.8% 遮挡)
                dropout_holes=True,       # 动态数量 [1, 20]
                fill_value=0,             # 黑色（模拟扫描空洞）
                prob=0.5,                 # 50% 触发
            ),

            # ========== 强度变换（只应用于 image）==========
            MT.RandShiftIntensityd(
                keys=["image"],
                offsets=0.1,
                prob=0.5,
            ),
            MT.RandGaussianNoised(
                keys=["image"],
                prob=0.3,
                mean=0.0,
                std=0.01,
            ),
        ])

    def _get_val_transforms(self):
        """验证增强 - 数据已是目标尺寸，无需 transform"""
        # 数据已经是 input_size，验证时不需要任何 transform
        return MT.Compose([])  # 空的 compose

    def setup(self, stage: Optional[str] = None):
        """划分数据集"""
        train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(
            self.data_dir,
            val_ratio=self.val_ratio,
        )

        self.train_dataset = VesuviusDataset(train_imgs, train_lbls)
        self.val_dataset = VesuviusDataset(val_imgs, val_lbls)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=custom_collate,  # 返回 list
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,  # 添加预取
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=custom_collate,  # 返回 list
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,  # 添加预取
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        """
        GPU 增强 - 在 GPU 上应用数据增强

        优化：先批量传输，再逐个增强
        IMPORTANT: MONAI transforms 不支持 batch dimension，必须逐样本增强

        Returns:
            (images, labels, frag_ids)
        """
        # batch 是 list [(x, y, id), ...]
        if not isinstance(batch, list):
            return super().on_after_batch_transfer(batch, dataloader_idx)

        device = self.trainer.strategy.root_device if self.trainer else torch.device("cuda")
        transforms = self.train_transforms if self.trainer.training else self.val_transforms

        # 1. 先 stack 再批量传输（减少 kernel 启动次数）
        images = torch.stack([x for x, y, fid in batch])
        labels = torch.stack([y for x, y, fid in batch])
        frag_ids = [fid for x, y, fid in batch]

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # 2. 逐个样本增强 (MONAI 不支持 batch dimension)
        x_list, y_list = [], []
        for i in range(len(frag_ids)):
            data = {
                "image": images[i],
                "label": labels[i],
            }
            data = transforms(data)
            x_list.append(data["image"])
            y_list.append(data["label"])

        images_aug = torch.stack(x_list)
        labels_aug = torch.stack(y_list).long()

        return (images_aug, labels_aug, frag_ids)


if __name__ == "__main__":
    # Test dataset
    print("Testing VesuviusDataset...")

    data_dir = "../data/npy_160"
    train_imgs, train_lbls, val_imgs, val_lbls = split_by_scroll_id(data_dir)

    train_ds = VesuviusDataset(train_imgs, train_lbls)
    print(f"Train dataset size: {len(train_ds)}")

    # Test loading
    image, label, frag_id = train_ds[0]
    print(f"Sample: {frag_id}")
    print(f"  Image: {image.shape}, {image.dtype}, range=[{image.min():.3f}, {image.max():.3f}]")
    print(f"  Label: {label.shape}, {label.dtype}, unique={torch.unique(label).tolist()}")

    print("\nTesting DataModule with GPU transforms...")
    dm = VesuviusDataModule(data_dir, input_size=160, batch_size=2)
    dm.setup()

    train_loader = dm.train_dataloader()
    print(f"Train loader: {len(train_loader)} batches")

    # Test batch (需要 Lightning Trainer 才能测试 on_after_batch_transfer)
    batch = next(iter(train_loader))
    print(f"Batch type: {type(batch)}")
    print(f"Batch length: {len(batch)}")
    if isinstance(batch, list):
        x, y, frag_id = batch[0]
        print(f"First item: x={x.shape}, y={y.shape}, id={frag_id}")

    print("\nAll tests passed!")
