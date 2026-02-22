"""
Patch DataModule - PyTorch Lightning封装

特点:
1. 自动划分训练/验证集（支持 ratio 和 k-fold 两种模式）
2. 加载 class_locations.pkl
3. 支持 DDP
4. 验证时固定种子
"""

import pickle
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from data.patch_dataset import PatchDataset


# 常量配置 (从外部传入，这里仅供参考)
DEFAULT_OVERSAMPLE_FOREGROUND = 0.33
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_USE_CHANNELS_LAST_3D = True


class PatchDataModule(pl.LightningDataModule):
    """
    Patch-based DataModule (支持 DDP)

    Args:
        data_dir: 数据目录 (npy_fullres)
        class_locations_file: class_locations.pkl 文件名
        patch_size: patch大小
        batch_size: 训练batch大小
        num_workers: DataLoader workers
        val_ratio: 验证集比例（ratio 模式）
        kfold_file: kfold_splits.json 路径（k-fold 模式）
        fold: fold 索引 0~K-1（k-fold 模式）
        num_patches_per_epoch: 每epoch的迭代次数 (每个GPU)
        val_patches: 验证集patch数量
        val_batch_size: 验证batch大小
        val_seed: 验证固定种子
        oversample_foreground_percent: 前景过采样比例
        prefetch_factor: DataLoader prefetch
        use_channels_last_3d: 是否使用 channels_last_3d
        train_transforms: 训练增强
        val_transforms: 验证增强
    """

    def __init__(
        self,
        data_dir: str,
        class_locations_file: str,
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        batch_size: int = 2,
        num_workers: int = 4,
        val_ratio: float = 0.2,
        kfold_file: Optional[str] = None,
        fold: Optional[int] = None,
        num_patches_per_epoch: int = 250,
        val_patches: int = 200,
        val_batch_size: int = 8,
        val_seed: int = 42,
        oversample_foreground_percent: float = DEFAULT_OVERSAMPLE_FOREGROUND,
        prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
        use_channels_last_3d: bool = DEFAULT_USE_CHANNELS_LAST_3D,
        train_transforms=None,
        val_transforms=None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.class_locations_file = class_locations_file
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.kfold_file = kfold_file
        self.fold = fold
        self.num_patches_per_epoch = num_patches_per_epoch
        self.val_patches = val_patches
        self.val_batch_size = val_batch_size
        self.val_seed = val_seed
        self.oversample_foreground_percent = oversample_foreground_percent
        self.prefetch_factor = prefetch_factor
        self.use_channels_last_3d = use_channels_last_3d

        self.train_transforms = train_transforms
        self.val_transforms = val_transforms

    def _get_rank_and_world_size(self):
        """获取当前 DDP rank 和 world_size"""
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()
        else:
            rank = 0
            world_size = 1
        return rank, world_size

    def setup(self, stage=None):
        # 加载 class_locations
        class_loc_path = self.data_dir / self.class_locations_file
        if not class_loc_path.exists():
            raise FileNotFoundError(
                f"class_locations.pkl not found: {class_loc_path}\n"
                "Run preprocess_fullres.py first!"
            )

        try:
            with open(class_loc_path, "rb") as f:
                self.class_locations = pickle.load(f)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load class_locations.pkl: {e}"
            )

        # 获取所有 vol_ids
        all_vol_ids = sorted(self.class_locations.keys())

        # ===== K-Fold 模式 =====
        if self.kfold_file is not None and self.fold is not None:
            from data.kfold import load_fold_split

            train_ids_str, val_ids_str = load_fold_split(self.kfold_file, self.fold)

            # 过滤：只保留 class_locations 中存在的 vol_id
            all_vol_ids_str = set(str(v) for v in all_vol_ids)
            self.train_vol_ids = [
                v for v in all_vol_ids
                if str(v) in set(train_ids_str) and str(v) in all_vol_ids_str
            ]
            self.val_vol_ids = [
                v for v in all_vol_ids
                if str(v) in set(val_ids_str) and str(v) in all_vol_ids_str
            ]

            print(f"K-Fold split (fold {self.fold}): "
                  f"Train={len(self.train_vol_ids)}, Val={len(self.val_vol_ids)}")
        else:
            # ===== Ratio 模式（原始逻辑）=====
            train_size = int(len(all_vol_ids) * (1 - self.val_ratio))
            self.train_vol_ids = all_vol_ids[:train_size]
            self.val_vol_ids = all_vol_ids[train_size:]

            print(f"Train volumes: {len(self.train_vol_ids)}")
            print(f"Val volumes:   {len(self.val_vol_ids)}")

        # 打印 shape 分布
        shapes = [
            self.class_locations[vid].get("shape", (0, 0, 0)) for vid in all_vol_ids
        ]
        shape_counter = Counter(shapes)
        print("Volume shape distribution:")
        for shape, count in shape_counter.most_common():
            print(f"  {shape}: {count}")

    def train_dataloader(self):
        rank, world_size = self._get_rank_and_world_size()
        dataset = PatchDataset(
            data_dir=str(self.data_dir),
            vol_ids=self.train_vol_ids,
            class_locations=self.class_locations,
            patch_size=self.patch_size,
            oversample_foreground_percent=self.oversample_foreground_percent,
            num_patches=self.num_patches_per_epoch * self.batch_size,
            batch_size=self.batch_size,
            is_train=True,
            transforms=self.train_transforms,
            seed=None,  # 训练不固定种子
            rank=rank,
            world_size=world_size,
        )
        return DataLoader(
            dataset,
            batch_size=None,  # dataset 已经返回 batch
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
        )

    def val_dataloader(self):
        rank, world_size = self._get_rank_and_world_size()
        dataset = PatchDataset(
            data_dir=str(self.data_dir),
            vol_ids=self.val_vol_ids,
            class_locations=self.class_locations,
            patch_size=self.patch_size,
            oversample_foreground_percent=0.0,  # 验证集不做前景过采样
            num_patches=self.val_patches,
            batch_size=self.val_batch_size,
            is_train=False,
            transforms=self.val_transforms,
            seed=self.val_seed,  # 固定种子保证可比
            rank=rank,
            world_size=world_size,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        """转换 dtype 和 memory format（batch 已在目标设备）"""
        images, labels = batch

        # batch 已经在目标设备上，只需转换格式
        device = images.device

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

        return images, labels
