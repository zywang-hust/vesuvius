#!/usr/bin/env python3
"""
Patch-based 训练脚本 - nnUNet 风格 (多卡 DDP 支持)

核心特点:
1. 原始分辨率 (320³/256³/384³) 上训练，不降采样
2. 有放回随机采样 patch (infinite mode)
3. 33% 前景过采样 (foreground oversampling)
4. 67% 从已标注区域采样 (避开 ignore=2)
5. 每 epoch 固定迭代次数
6. 损失函数和增强与现有配置一致
7. 支持多卡 DDP，也可退化到单卡
"""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

from monai.networks.nets import SegResNetDS
import monai.transforms as MT

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from losses.dice_focal import DiceFocalLoss


# ==================== 硬编码配置 ====================
# 数据
DATA_DIR = "../../../data/npy_fullres"
CLASS_LOCATIONS_FILE = "class_locations.pkl"

# Patch 采样
PATCH_SIZE = (192, 192, 192)  # 192³ patch 训练 (网络输入)
# 为减少旋转带来的 padding，训练时先采更大的 patch 再裁回 PATCH_SIZE
SAMPLE_PATCH_SIZE = (192, 256, 256)
ROTATE_RANGE_RAD = 0.52  # ±30° on all axes
OVERSAMPLE_FOREGROUND_PERCENT = 0.33  # nnUNet 默认
IGNORE_LABEL = 2

# 训练 (对齐原版 train.py)
ITERATIONS_PER_EPOCH = 50  # 每 epoch 的迭代次数 (每个 GPU)
NUM_EPOCHS = 200
BATCH_SIZE = 8
ACCUMULATE_GRAD_BATCHES = 1  # effective batch = 8 * 1 * 8 = 64
LEARNING_RATE = 5e-4  # 160³ 训练，降低学习率
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 10
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"

# 吞吐优化
USE_CHANNELS_LAST_3D = True

# Early Stopping (对齐原版)
EARLY_STOP_PATIENCE = 40
EARLY_STOP_MIN_DELTA = 0.001

# 模型 (SegResNetDS)
INIT_FILTERS = 32
DS_DEPTH = 3
DS_WEIGHTS = [1.0, 0.5, 0.25]

# Loss (对齐原版)
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
LABEL_SMOOTHING = 0.0

# 验证
VAL_RATIO = 0.1
VAL_PATCHES = 200  # 验证时采样的 patch 数（固定种子）
VAL_BATCH_SIZE = 8  # 验证时的 batch size
VAL_SEED = 42  # 验证时的随机种子（固定以保证指标可比）

# K-Fold (n-fold + ensemble: 训练每个 fold，推理再做 ensemble)
NUM_FOLDS = 4
FOLD_INDEX = int(os.environ.get("FOLD", "0"))
KFOLD_SHUFFLE = True
KFOLD_SEED = 42

# DataLoader
NUM_WORKERS = 10  # DDP 环境下增加并发
PREFETCH_FACTOR = 2

# Profiling (控制台输出)
ENABLE_PROFILING = True
PROFILE_LOG_EVERY = 20

# 多卡配置 (设为 1 则退化到单卡)
NUM_DEVICES = 8
NUM_NODES = 1

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
# ========================================================================


class PatchDataset(IterableDataset):
    """
    nnUNet 风格的 Patch 采样 Dataset (支持 DDP)

    特点:
    - 有放回随机采样 (每次迭代都是新的随机 patch)
    - 33% 前景过采样
    - 67% 从已标注区域采样 (避开 ignore)
    - 验证时可固定种子保证指标可比
    - DDP: 每个 rank 使用不同的随机种子，确保数据不重复
    """

    def __init__(
        self,
        data_dir: str,
        vol_ids: list,
        class_locations: dict,
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        oversample_foreground_percent: float = 0.33,
        num_patches: int = 250,
        batch_size: int = 2,
        is_train: bool = True,
        transforms=None,
        seed: Optional[int] = None,  # 固定种子用于验证
        rank: int = 0,  # DDP rank
        world_size: int = 1,  # DDP world size
    ):
        self.data_dir = Path(data_dir)
        self.vol_ids = vol_ids
        self.class_locations = class_locations
        self.patch_size = np.array(patch_size)
        self.oversample = oversample_foreground_percent
        self.num_patches = num_patches
        self.batch_size = batch_size
        self.is_train = is_train
        self.transforms = transforms
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

        # 缓存已加载的 volumes (内存允许的话)
        self._cache = {}
        self._cache_enabled = False  # 默认关闭，太大了

    def _load_volume(self, vol_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """加载 volume，支持缓存"""
        if self._cache_enabled and vol_id in self._cache:
            return self._cache[vol_id]

        image = np.load(self.data_dir / "images" / f"{vol_id}.npy")
        label = np.load(self.data_dir / "labels" / f"{vol_id}.npy")

        if self._cache_enabled:
            self._cache[vol_id] = (image, label)

        return image, label

    def _get_patch_center(
        self, vol_id: str, force_fg: bool, rng: np.random.RandomState
    ) -> Optional[np.ndarray]:
        """
        选择 patch 中心

        Args:
            vol_id: volume ID
            force_fg: 是否强制包含前景
            rng: 随机数生成器

        Returns:
            center coordinates (D, H, W) 或 None (随机采样)
        """
        locs = self.class_locations.get(vol_id, {})

        if force_fg:
            # 从前景采样
            coords = locs.get("foreground", np.array([]))
            if len(coords) > 0:
                idx = rng.randint(len(coords))
                return coords[idx]

        # 从已标注区域采样 (避开 ignore)
        coords = locs.get("annotated", np.array([]))
        if len(coords) > 0:
            idx = rng.randint(len(coords))
            return coords[idx]

        return None  # fallback 到随机

    def _crop_patch(
        self,
        image: np.ndarray,
        label: np.ndarray,
        center: Optional[np.ndarray],
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        裁剪 patch

        Args:
            image: (1, D, H, W)
            label: (1, D, H, W)
            center: 中心坐标 (D, H, W) 或 None

        Returns:
            patch_image, patch_label: (1, pD, pH, pW)
        """

        # image/label shape: (1, D, H, W)
        vol_shape = np.array(image.shape[1:])  # (D, H, W)

        if center is not None:
            # 以 center 为中心裁剪
            bbox_lbs = center - self.patch_size // 2
            bbox_ubs = bbox_lbs + self.patch_size

            # 确保在边界内
            for d in range(3):
                if bbox_lbs[d] < 0:
                    bbox_lbs[d] = 0
                    bbox_ubs[d] = self.patch_size[d]
                if bbox_ubs[d] > vol_shape[d]:
                    bbox_ubs[d] = vol_shape[d]
                    bbox_lbs[d] = vol_shape[d] - self.patch_size[d]
        else:
            # 随机裁剪
            bbox_lbs = np.array(
                [
                    rng.randint(0, max(1, vol_shape[d] - self.patch_size[d] + 1))
                    for d in range(3)
                ]
            )
            bbox_ubs = bbox_lbs + self.patch_size

        # 裁剪
        d0, d1 = bbox_lbs[0], bbox_ubs[0]
        h0, h1 = bbox_lbs[1], bbox_ubs[1]
        w0, w1 = bbox_lbs[2], bbox_ubs[2]

        patch_image = image[:, d0:d1, h0:h1, w0:w1].copy()
        patch_label = label[:, d0:d1, h0:h1, w0:w1].copy()

        return patch_image, patch_label

    def __iter__(self):
        """生成器：每次迭代返回一个 batch"""
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        # 验证时固定种子，训练时每个 rank + worker 使用不同种子
        if self.seed is not None:
            base_seed = self.seed + self.rank * 1000 + worker_id
        else:
            base_seed = (
                int(time.time() * 1000) % (2**31)
                + self.rank * 10000
                + worker_id * 100
            )
        rng = np.random.RandomState(base_seed)

        num_iterations = (self.num_patches + self.batch_size - 1) // self.batch_size

        for _ in range(worker_id, num_iterations, num_workers):
            # 有放回随机选择 batch_size 个 volume
            selected_ids = rng.choice(self.vol_ids, self.batch_size, replace=True)

            batch_images = []
            batch_labels = []

            for idx, vol_id in enumerate(selected_ids):
                # 决定是否强制前景 (后 33% 强制)
                force_fg = idx >= round(self.batch_size * (1 - self.oversample))

                # 选择 patch 中心（使用同一个 rng）
                center = self._get_patch_center(vol_id, force_fg, rng)

                # 加载并裁剪
                image, label = self._load_volume(vol_id)
                patch_img, patch_lbl = self._crop_patch(image, label, center, rng)

                if self.transforms is not None:
                    data = {"image": patch_img, "label": patch_lbl}
                    data = self.transforms(data)
                    patch_img = data["image"]
                    patch_lbl = data["label"]

                if isinstance(patch_img, np.ndarray):
                    patch_img = torch.from_numpy(patch_img)
                if isinstance(patch_lbl, np.ndarray):
                    patch_lbl = torch.from_numpy(patch_lbl)

                patch_img = patch_img.float()
                patch_lbl = patch_lbl.to(torch.uint8)

                batch_images.append(patch_img)
                batch_labels.append(patch_lbl)

            # Stack batch
            images = torch.stack(batch_images)  # (B, 1, D, H, W)
            labels = torch.stack(batch_labels)  # (B, 1, D, H, W)

            yield images, labels

    def __len__(self):
        return (self.num_patches + self.batch_size - 1) // self.batch_size


def get_train_transforms():
    """训练增强 (参考高分方案优化)"""
    keys = ["image", "label"]
    return MT.Compose(
        [
            # 几何变换
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            MT.RandRotate90d(keys=keys, prob=0.5, spatial_axes=(1, 2)),
            MT.RandRotated(
                keys=keys,
                range_x=ROTATE_RANGE_RAD,
                range_y=ROTATE_RANGE_RAD,
                range_z=ROTATE_RANGE_RAD,
                prob=0.5,
                keep_size=True,
                mode=["bilinear", "nearest"],
            ),
            # 强度变换
            MT.RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.5),  # 增大到0.15
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
            MT.RandGaussianSmoothd(
                keys=["image"],
                prob=0.2,
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
            ),
            MT.RandAdjustContrastd(keys=["image"], prob=0.2, gamma=(0.8, 1.2)),
            # 小块随机遮挡 (参考高分方案: 6块×(2-8)³)
            MT.RandCoarseDropoutd(
                keys=["image"],
                holes=6,
                spatial_size=(8, 8, 8),  # 固定8³小块
                fill_value=0.0,
                prob=0.5,
            ),
            MT.CenterSpatialCropd(keys=keys, roi_size=PATCH_SIZE),
        ]
    )


class PatchDataModule(pl.LightningDataModule):
    """Patch-based DataModule (支持 DDP)"""

    def __init__(
        self,
        data_dir: str,
        class_locations_file: str,
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        batch_size: int = 2,
        num_workers: int = 4,
        val_ratio: float = 0.2,
        num_patches_per_epoch: int = 250,
        val_patches: int = 200,
        val_batch_size: int = 8,
        val_seed: int = 42,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.class_locations_file = class_locations_file
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.num_patches_per_epoch = num_patches_per_epoch
        self.val_patches = val_patches
        self.val_batch_size = val_batch_size
        self.val_seed = val_seed

        self.train_transforms = get_train_transforms()
        self.val_transforms = MT.Compose([])  # 验证不做增强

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

        with open(class_loc_path, "rb") as f:
            self.class_locations = pickle.load(f)

        # 获取所有 vol_ids
        all_vol_ids = sorted(self.class_locations.keys())

        # K-Fold 划分 (用于 n-fold 训练 + ensemble)
        if NUM_FOLDS > 1:
            if not (0 <= FOLD_INDEX < NUM_FOLDS):
                raise ValueError(
                    f"Invalid FOLD={FOLD_INDEX}, expected 0 <= FOLD < {NUM_FOLDS}"
                )

            if KFOLD_SHUFFLE:
                rng = np.random.RandomState(KFOLD_SEED)
                rng.shuffle(all_vol_ids)

            # 避免 numpy.str_ 造成 dict key lookup 不一致，这里用纯 Python 切分
            fold_sizes = [len(all_vol_ids) // NUM_FOLDS] * NUM_FOLDS
            for i in range(len(all_vol_ids) % NUM_FOLDS):
                fold_sizes[i] += 1
            folds = []
            start = 0
            for sz in fold_sizes:
                folds.append(all_vol_ids[start : start + sz])
                start += sz

            self.val_vol_ids = folds[FOLD_INDEX]
            self.train_vol_ids = [
                vid
                for fold_i, fold_ids in enumerate(folds)
                if fold_i != FOLD_INDEX
                for vid in fold_ids
            ]
            print(
                f"KFold split: folds={NUM_FOLDS} fold={FOLD_INDEX} "
                f"(shuffle={KFOLD_SHUFFLE}, seed={KFOLD_SEED}) "
                f"(ignore val_ratio={self.val_ratio})"
            )
        else:
            # 顺序划分 (holdout)
            train_size = int(len(all_vol_ids) * (1 - self.val_ratio))
            self.train_vol_ids = all_vol_ids[:train_size]
            self.val_vol_ids = all_vol_ids[train_size:]

        print(f"Train volumes: {len(self.train_vol_ids)}")
        print(f"Val volumes:   {len(self.val_vol_ids)}")

        # 打印 shape 分布
        shapes = [
            self.class_locations[vid].get("shape", (0, 0, 0)) for vid in all_vol_ids
        ]
        from collections import Counter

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
            patch_size=SAMPLE_PATCH_SIZE,
            oversample_foreground_percent=OVERSAMPLE_FOREGROUND_PERCENT,
            num_patches=self.num_patches_per_epoch
            * self.batch_size,  # 每 epoch 的 patch 总数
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
            prefetch_factor=PREFETCH_FACTOR if self.num_workers > 0 else None,
        )

    def val_dataloader(self):
        rank, world_size = self._get_rank_and_world_size()
        dataset = PatchDataset(
            data_dir=str(self.data_dir),
            vol_ids=self.val_vol_ids,
            class_locations=self.class_locations,
            patch_size=self.patch_size,
            oversample_foreground_percent=0.5,  # 验证时多看前景
            num_patches=self.val_patches,  # 200 个 patch
            batch_size=self.val_batch_size,  # batch=8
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
            prefetch_factor=PREFETCH_FACTOR if self.num_workers > 0 else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        """仅做 H2D，增强留在 DataLoader worker"""
        images, labels = batch
        device = self.trainer.strategy.root_device

        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images)
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)

        if USE_CHANNELS_LAST_3D:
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


class StepTimeLogger(pl.Callback):
    """轻量级 step 计时，直接输出到控制台"""

    def __init__(self, enabled: bool, log_every: int = 20):
        self.enabled = enabled
        self.log_every = log_every
        self._last_batch_end = None
        self._batch_start = None
        self._data_time = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.enabled:
            return
        now = time.perf_counter()
        self._data_time = now - self._last_batch_end if self._last_batch_end else None
        self._batch_start = now

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled:
            return
        end = time.perf_counter()
        batch_time = end - self._batch_start if self._batch_start else None
        if trainer.is_global_zero and self.log_every > 0:
            if batch_idx % self.log_every == 0:
                data_time = self._data_time if self._data_time is not None else -1.0
                print(
                    f"[profile] step={batch_idx} data={data_time:.3f}s batch={batch_time:.3f}s"
                )
        self._last_batch_end = end


class VesuviusPatchModule(pl.LightningModule):
    """Lightning Module for Patch-based Training - SegResNetDS"""

    def __init__(
        self, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=NUM_EPOCHS
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
            dsdepth=DS_DEPTH,
        )
        if USE_CHANNELS_LAST_3D:
            self.model = self.model.to(memory_format=torch.channels_last_3d)

        self.loss_fn = DiceFocalLoss(
            ignore_index=IGNORE_LABEL,
            gamma=FOCAL_GAMMA,
            alpha=FOCAL_ALPHA,
            label_smoothing=LABEL_SMOOTHING,
        )
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision
        if isinstance(outputs, list):
            total_loss = 0.0
            total_dice = 0.0
            total_focal = 0.0
            for i, logits in enumerate(outputs):
                if i > 0:
                    scale = 2**i
                    labels_scaled = torch.nn.functional.interpolate(
                        labels.float(), scale_factor=1 / scale, mode="nearest"
                    ).long()
                else:
                    labels_scaled = labels

                loss_dict = self.loss_fn(logits, labels_scaled, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                total_dice += self.ds_weights[i] * loss_dict["dice"]
                total_focal += self.ds_weights[i] * loss_dict["focal"]

            weight_sum = sum(self.ds_weights[: len(outputs)])
            loss_val = total_loss / weight_sum
            dice_val = total_dice / weight_sum
            focal_val = total_focal / weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            dice_val = loss_dict["dice"]
            focal_val = loss_dict["focal"]

        self.log(
            "train/loss",
            loss_val,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
            batch_size=batch_size,
        )
        self.log(
            "train/dice_loss",
            dice_val,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            "train/focal_loss",
            focal_val,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        batch_size = images.shape[0]

        logits = self(images)
        if isinstance(logits, list):
            logits = logits[0]

        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = labels != IGNORE_LABEL

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = (preds_bin * labels_bin * mask.float()).sum()
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        self.log(
            "val/loss",
            loss_val,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            "val/dice_score",
            dice,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        warmup_scheduler = LambdaLR(
            optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS)
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS),
            eta_min=1e-7,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[WARMUP_EPOCHS],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = local_rank == 0

    script_dir = Path(__file__).parent
    data_dir = script_dir / DATA_DIR

    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        print("Run preprocess_fullres.py first!")
        return

    dm = PatchDataModule(
        data_dir=str(data_dir),
        class_locations_file=CLASS_LOCATIONS_FILE,
        patch_size=PATCH_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
        num_patches_per_epoch=ITERATIONS_PER_EPOCH,
        val_patches=VAL_PATCHES,
        val_batch_size=VAL_BATCH_SIZE,
        val_seed=VAL_SEED,
    )
    dm.setup()

    model = VesuviusPatchModule(
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=NUM_EPOCHS
    )

    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = (
        f"segresnetds_patch{PATCH_SIZE[0]}_f{INIT_FILTERS}_fold{FOLD_INDEX}"
        f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}_{timestamp}"
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"../../../logs/{run_name}/checkpoints",
        filename="epoch_{epoch:03d}_dice_{val/dice_score:.4f}",
        monitor="val/dice_score",
        mode="max",
        save_top_k=3,
        save_last=True,
        auto_insert_metric_name=False,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    early_stop = EarlyStopping(
        monitor="val/dice_score",
        mode="max",
        patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_MIN_DELTA,
        verbose=True,
    )

    callbacks = [checkpoint_callback, early_stop]
    if is_rank0:
        callbacks.append(lr_monitor)
    callbacks.append(
        StepTimeLogger(
            enabled=ENABLE_PROFILING and is_rank0, log_every=PROFILE_LOG_EVERY
        )
    )

    wandb_logger = None
    if is_rank0:
        wandb_group_default = (
            f"segresnetds_patch{PATCH_SIZE[0]}_f{INIT_FILTERS}"
            f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}"
        )
        wandb_group = os.environ.get("WANDB_GROUP", wandb_group_default)
        wandb_logger = WandbLogger(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            name=run_name,
            group=wandb_group,
            tags=[f"kfold{NUM_FOLDS}", f"fold{FOLD_INDEX}"],
            save_dir="../../../logs",
            offline=False,
        )

    hparams = {
        "model": "SegResNetDS",
        "patch_size": PATCH_SIZE,
        "sample_patch_size": SAMPLE_PATCH_SIZE,
        "init_filters": INIT_FILTERS,
        "ds_depth": DS_DEPTH,
        "ds_weights": DS_WEIGHTS,
        "batch_size": BATCH_SIZE,
        "accumulate": ACCUMULATE_GRAD_BATCHES,
        "effective_batch": BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES,
        "lr": LEARNING_RATE,
        "precision": PRECISION,
        "loss": f"DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})",
        "iterations_per_epoch": ITERATIONS_PER_EPOCH,
        "oversample_foreground": OVERSAMPLE_FOREGROUND_PERCENT,
        "num_devices": NUM_DEVICES,
        "num_folds": NUM_FOLDS,
        "fold_index": FOLD_INDEX,
        "kfold_shuffle": KFOLD_SHUFFLE,
        "kfold_seed": KFOLD_SEED,
    }
    if is_rank0 and wandb_logger is not None:
        wandb_logger.log_hyperparams(hparams)

    # 根据设备数选择策略
    if NUM_DEVICES > 1:
        strategy = DDPStrategy(
            find_unused_parameters=False,
            static_graph=True,
            gradient_as_bucket_view=True,
        )
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator="gpu",
        devices=NUM_DEVICES,
        num_nodes=NUM_NODES,
        strategy=strategy,
        precision=PRECISION,
        accumulate_grad_batches=ACCUMULATE_GRAD_BATCHES,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        gradient_clip_algorithm="norm",
        callbacks=callbacks,
        logger=wandb_logger if is_rank0 else False,
        log_every_n_steps=10,
        val_check_interval=1.0,
        benchmark=True,
    )

    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("\n" + "=" * 60)
    print(f"Patch-based Training - SegResNetDS (DDP)")
    print("=" * 60)
    print(f"Patch Size:       {PATCH_SIZE}")
    print(f"Sample Patch:     {SAMPLE_PATCH_SIZE}")
    print(f"Train Batch:      {BATCH_SIZE}")
    print(f"Accumulate:       {ACCUMULATE_GRAD_BATCHES}")
    print(f"Devices:          {NUM_DEVICES} (nodes={NUM_NODES})")
    if NUM_FOLDS > 1:
        print(f"KFold:            {NUM_FOLDS} folds (fold={FOLD_INDEX})")
    print(f"Effective Batch:  {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES}")
    print(f"Patches/Epoch:    {ITERATIONS_PER_EPOCH * BATCH_SIZE} (per GPU)")
    print(f"Oversample FG:    {OVERSAMPLE_FOREGROUND_PERCENT * 100:.0f}%")
    print("-" * 60)
    print(f"Val Patches:      {VAL_PATCHES} (fixed seed={VAL_SEED})")
    print(f"Val Batch:        {VAL_BATCH_SIZE}")
    print("-" * 60)
    print(f"Model:            SegResNetDS (filters={INIT_FILTERS}, depth={DS_DEPTH})")
    print(f"Loss:             DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})")
    print(f"Data:             {data_dir}")
    print("=" * 60 + "\n")

    trainer.fit(model, dm)

    print("\nTraining completed!")
    print(f"Checkpoints: ../../../logs/{run_name}/checkpoints/")


if __name__ == "__main__":
    main()
