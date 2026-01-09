"""
Dataset for Vesuvius Challenge

关键特点:
1. custom_collate 返回 list (不 stack)
2. GPU 增强在 DataModule.on_after_batch_transfer() 中执行
3. 增强配置: Flip×3 + RandRotated(±30°) + ShiftIntensity + GaussianNoise
   - 采用 batched 自定义 GPU augment，替代 MONAI 逐样本串行变换
"""

import os
from pathlib import Path
from typing import List

import numpy as np
import time
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

import torch.nn.functional as F


# ==================== GPU 增强参数 ====================
FLIP_PROB = 0.5
ROTATE_PROB = 0.5
ROTATE_RANGE = 0.52  # ±30° ≈ ±0.52 rad
SHIFT_PROB = 0.5
SHIFT_OFFSETS = 0.1
NOISE_PROB = 0.3
NOISE_STD = 0.01
PADDING_MODE = "zeros"
ALIGN_CORNERS = False
# =====================================================


def _build_rotation_matrices(angles: torch.Tensor) -> torch.Tensor:
    """
    构建 3D 旋转矩阵 (B, 3, 3)。

    angles: (B, 3) 对应 MONAI 的 (x, y, z) 语义：
        - angle[0]: 绕第 0 维旋转（D 轴）
        - angle[1]: 绕第 1 维旋转（H 轴）
        - angle[2]: 绕第 2 维旋转（W 轴）

    grid_sample 的坐标顺序为 (x, y, z) = (W, H, D)，
    因此需要将角度映射到 (z, y, x) 的旋转轴并按 MONAI 的
    顺序组合：Rz(angle0) @ Ry(angle1) @ Rx(angle2)
    """
    # map to grid axes
    az = angles[:, 0]  # D -> z
    ay = angles[:, 1]  # H -> y
    ax = angles[:, 2]  # W -> x

    cz, sz = torch.cos(az), torch.sin(az)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cx, sx = torch.cos(ax), torch.sin(ax)

    b = angles.shape[0]
    device = angles.device
    dtype = angles.dtype

    # Rz
    Rz = torch.zeros((b, 3, 3), device=device, dtype=dtype)
    Rz[:, 0, 0] = cz
    Rz[:, 0, 1] = -sz
    Rz[:, 1, 0] = sz
    Rz[:, 1, 1] = cz
    Rz[:, 2, 2] = 1.0

    # Ry
    Ry = torch.zeros((b, 3, 3), device=device, dtype=dtype)
    Ry[:, 0, 0] = cy
    Ry[:, 0, 2] = sy
    Ry[:, 1, 1] = 1.0
    Ry[:, 2, 0] = -sy
    Ry[:, 2, 2] = cy

    # Rx
    Rx = torch.zeros((b, 3, 3), device=device, dtype=dtype)
    Rx[:, 0, 0] = 1.0
    Rx[:, 1, 1] = cx
    Rx[:, 1, 2] = -sx
    Rx[:, 2, 1] = sx
    Rx[:, 2, 2] = cx

    # MONAI 顺序: axis0 -> axis1 -> axis2
    return torch.bmm(torch.bmm(Rz, Ry), Rx)


def _apply_batched_gpu_aug(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched GPU augmentation.

    images: (B, 1, D, H, W), float
    labels: (B, 1, D, H, W), uint8/long
    """
    b, _, d, h, w = images.shape
    device = images.device

    # ---- 1) 随机翻转（逐轴） ----
    flip_z = torch.rand(b, device=device) < FLIP_PROB
    flip_y = torch.rand(b, device=device) < FLIP_PROB
    flip_x = torch.rand(b, device=device) < FLIP_PROB

    if flip_z.any():
        images[flip_z] = torch.flip(images[flip_z], dims=[2])
        labels[flip_z] = torch.flip(labels[flip_z], dims=[2])
    if flip_y.any():
        images[flip_y] = torch.flip(images[flip_y], dims=[3])
        labels[flip_y] = torch.flip(labels[flip_y], dims=[3])
    if flip_x.any():
        images[flip_x] = torch.flip(images[flip_x], dims=[4])
        labels[flip_x] = torch.flip(labels[flip_x], dims=[4])

    # ---- 2) 随机旋转（仅对需要旋转的样本做 grid_sample） ----
    rot_mask = torch.rand(b, device=device) < ROTATE_PROB
    if rot_mask.any():
        idx = torch.nonzero(rot_mask, as_tuple=False).squeeze(1)
        n = idx.numel()

        angles = torch.empty((n, 3), device=device, dtype=torch.float32)
        angles[:, 0] = (torch.rand(n, device=device) * 2 - 1) * ROTATE_RANGE
        angles[:, 1] = (torch.rand(n, device=device) * 2 - 1) * ROTATE_RANGE
        angles[:, 2] = (torch.rand(n, device=device) * 2 - 1) * ROTATE_RANGE

        rot = _build_rotation_matrices(angles)
        theta = torch.zeros((n, 3, 4), device=device, dtype=rot.dtype)
        theta[:, :3, :3] = rot
        theta = theta.to(dtype=imgs.dtype)

        imgs = images[idx]
        lbls = labels[idx].to(dtype=imgs.dtype)
        grid = F.affine_grid(theta, size=imgs.size(), align_corners=ALIGN_CORNERS)
        if grid.dtype != imgs.dtype:
            grid = grid.to(dtype=imgs.dtype)

        imgs = F.grid_sample(
            imgs, grid, mode="bilinear", padding_mode=PADDING_MODE, align_corners=ALIGN_CORNERS
        )
        lbls = F.grid_sample(
            lbls, grid, mode="nearest", padding_mode=PADDING_MODE, align_corners=ALIGN_CORNERS
        )

        images[idx] = imgs
        labels[idx] = lbls

    # ---- 3) 强度偏移 ----
    shift_mask = torch.rand(b, device=device) < SHIFT_PROB
    if shift_mask.any():
        shifts = (torch.rand(int(shift_mask.sum()), device=device, dtype=images.dtype) * 2 - 1) * SHIFT_OFFSETS
        images[shift_mask] = images[shift_mask] + shifts.view(-1, 1, 1, 1, 1)

    # ---- 4) 高斯噪声 ----
    noise_mask = torch.rand(b, device=device) < NOISE_PROB
    if noise_mask.any():
        noise = torch.randn_like(images[noise_mask]) * NOISE_STD
        images[noise_mask] = images[noise_mask] + noise

    return images, labels


class VesuviusDataset(Dataset):
    """3D CT volume dataset"""

    def __init__(self, image_paths: List[str], label_paths: List[str]):
        self.image_paths = image_paths
        self.label_paths = label_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.load(self.image_paths[idx])
        label = np.load(self.label_paths[idx]).astype(np.uint8)
        frag_id = Path(self.image_paths[idx]).stem

        image_t = torch.from_numpy(image.astype(np.float16)).half()
        label_t = torch.from_numpy(label).to(torch.uint8)

        return image_t, label_t, frag_id


def custom_collate(batch):
    """返回 list 而不是 stack，让 on_after_batch_transfer 处理"""
    return batch


def split_sequential(data_dir: str, val_ratio: float = 0.2):
    """按顺序划分: 前 80% train, 后 20% val"""
    data_dir = Path(data_dir)

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv not found in {data_dir} or {data_dir.parent}/raw")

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
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.profile_timing = profile_timing
        self.profile_sync_cuda = profile_sync_cuda
        self._last_aug_time = 0.0

    def setup(self, stage=None):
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
        images = torch.stack([x for x, y, fid in batch]).to(device, non_blocking=True)
        labels = torch.stack([y for x, y, fid in batch]).to(device, non_blocking=True)
        frag_ids = [fid for x, y, fid in batch]

        timing_aug = self.profile_timing and self.trainer.training
        if timing_aug and self.profile_sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_aug_start = time.perf_counter() if timing_aug else None

        if self.trainer.training:
            images, labels = _apply_batched_gpu_aug(images, labels)

        if timing_aug:
            if self.profile_sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            self._last_aug_time = time.perf_counter() - t_aug_start
        else:
            self._last_aug_time = 0.0

        return images, labels.long(), frag_ids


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
