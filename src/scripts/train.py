#!/usr/bin/env python3
"""
本地训练脚本 - Vesuvius Challenge Surface Detection

- Model: SegResNetDS (Deep Supervision)
- Input: 160³
- Data: ../data/npy_160
"""

import argparse
from datetime import datetime

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader

import monai.transforms as MT
from monai.networks.nets import SegResNetDS


# ==================== 硬编码配置 ====================
MODEL_NAME = "segresnetds"
MODEL_INPUT_SIZE = 160
MAX_EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"
WARMUP_EPOCHS = 10
ACCUMULATE_GRAD_BATCHES = 12
BATCH_SIZE = 3

# Early Stopping 配置
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0.001

# SegResNetDS 参数
INIT_FILTERS = 32
DSDEPTH = 3
DS_WEIGHTS = [1.0, 0.5, 0.25]  # Deep Supervision loss weights

# 数据划分
VAL_RATIO = 0.2

# 本地数据目录
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = str(SCRIPT_DIR.parent.parent / "data" / "npy_160")
NUM_WORKERS = 8

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
# ========================================================================


# ==================== Loss ====================
class CombinedLoss(nn.Module):
    """TverskyLoss(α=0.3, β=0.7) + CE - favor recall to avoid splits

    Manual implementation to correctly handle ignore regions.
    Previous bug: ignore regions (target=[0,0]) caused ALL predictions
    to be counted as FP due to fp = pred * (1-target) = pred * [1,1]
    """

    def __init__(self, ignore_index: int = 2, alpha: float = 0.3, beta: float = 0.7):
        super().__init__()
        self.ignore_index = ignore_index
        self.alpha = alpha  # FP weight (lower = tolerate false positives)
        self.beta = beta    # FN weight (higher = penalize missing, favor recall)
        self.smooth = 1e-5

    def forward(self, logits, targets, return_dict=False):
        """
        Args:
            logits: (B, 2, D, H, W) - raw model output
            targets: (B, 1, D, H, W) - values in {0, 1, 2}
        """
        # Valid region mask (exclude ignore_index=2)
        mask = (targets != self.ignore_index).float()  # (B, 1, D, H, W)

        # Foreground probability after softmax
        probs = torch.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]  # (B, 1, D, H, W)

        # Ground truth foreground
        target_fg = (targets == 1).float()  # (B, 1, D, H, W)

        # ===== Tversky Loss (only on valid regions) =====
        # Multiply by mask to exclude ignore regions from ALL terms
        tp = (pred_fg * target_fg * mask).sum()
        fp = (pred_fg * (1 - target_fg) * mask).sum()  # mask ensures ignore regions contribute 0
        fn = ((1 - pred_fg) * target_fg * mask).sum()

        tversky = 1.0 - (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        # ===== Cross Entropy Loss (with ignore_index) =====
        # PyTorch CE natively supports ignore_index
        ce = nn.functional.cross_entropy(
            logits, targets.squeeze(1).long(), ignore_index=self.ignore_index
        )

        total_loss = tversky + ce

        if return_dict:
            return {"loss": total_loss, "tversky": tversky, "ce": ce}
        return total_loss


# ==================== Dataset ====================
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
    return batch


def split_sequential(data_dir: str, val_ratio: float = 0.2):
    """按顺序划分: 前 80% train, 后 20% val"""
    data_dir = Path(data_dir)

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = data_dir.parent / "raw" / "train.csv"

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

    def __init__(self, data_dir: str, batch_size: int = 1, num_workers: int = 8, val_ratio: float = 0.2):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = MT.Compose([])

    def _get_train_transforms(self):
        return MT.Compose([
            # 几何变换
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(0, 1)),
            MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(1, 2)),
            MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(0, 2)),
            # 遮挡
            MT.RandCoarseDropoutd(
                keys=["image"], holes=20, spatial_size=(24, 24, 24),
                dropout_holes=True, fill_value=0, prob=0.5,
            ),
            # 强度变换
            MT.RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.5),  # 对比度 ±15%
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
            # Clamp 到 [0,1] 保持与推理时输入分布一致
            MT.Lambdad(keys=["image"], func=lambda x: torch.clamp(x, 0, 1)),
        ])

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
        transforms = self.train_transforms if self.trainer.training else self.val_transforms

        images = torch.stack([x for x, y, fid in batch]).to(device, non_blocking=True)
        labels = torch.stack([y for x, y, fid in batch]).to(device, non_blocking=True)
        frag_ids = [fid for x, y, fid in batch]

        x_list, y_list = [], []
        for i in range(len(frag_ids)):
            data = {"image": images[i], "label": labels[i]}
            data = transforms(data)
            x_list.append(data["image"])
            y_list.append(data["label"])

        return torch.stack(x_list), torch.stack(y_list).long(), frag_ids


# ==================== Model ====================
class VesuviusModule(pl.LightningModule):
    """Lightning Module - SegResNetDS with Deep Supervision"""

    def __init__(self, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
            dsdepth=DSDEPTH,
        )

        self.loss_fn = CombinedLoss(ignore_index=2)
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision: outputs is list[3] at scales [160³, 80³, 40³]
        if isinstance(outputs, list):
            ds_weight_sum = float(sum(self.ds_weights))
            if ds_weight_sum <= 0:
                raise ValueError(f"Invalid DS weights: {self.ds_weights} (sum={ds_weight_sum})")

            total_loss = 0
            loss_components = {"tversky": 0, "ce": 0}

            for i, logits in enumerate(outputs):
                # Downsample labels to match scale
                if i > 0:
                    scale_factor = 1 / (2 ** i)
                    labels_down = torch.nn.functional.interpolate(
                        labels.float(), scale_factor=scale_factor, mode='nearest'
                    ).long()
                else:
                    labels_down = labels

                loss_dict = self.loss_fn(logits, labels_down, return_dict=True)
                weighted_loss = loss_dict["loss"] * self.ds_weights[i]
                total_loss += weighted_loss

                loss_components["tversky"] += loss_dict["tversky"] * self.ds_weights[i]
                loss_components["ce"] += loss_dict["ce"] * self.ds_weights[i]

            # Normalize so loss scale matches non-DS experiments (avoids implicit LR/clip changes).
            loss_val = total_loss / ds_weight_sum
            loss_components["tversky"] = loss_components["tversky"] / ds_weight_sum
            loss_components["ce"] = loss_components["ce"] / ds_weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            loss_components = {"tversky": loss_dict["tversky"], "ce": loss_dict["ce"]}

        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/tversky", loss_components["tversky"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/ce", loss_components["ce"], on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Use full-resolution output for metrics
        if isinstance(outputs, list):
            logits = outputs[0]
        else:
            logits = outputs

        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = (labels != 2)

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = ((preds_bin * labels_bin * mask.float()).sum())
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        self.log("val/loss", loss_val, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dice_score", dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)

        warmup_scheduler = LambdaLR(
            optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS)
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer, T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS), eta_min=1e-6
        )
        scheduler = SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
        )

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


# ==================== Main ====================
def main():
    if not Path(DATA_DIR).exists():
        print(f"Data directory not found: {DATA_DIR}")
        print(f"Run preprocessing first: python -m data.preprocess --size {MODEL_INPUT_SIZE}")
        return

    dm = VesuviusDataModule(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
    )
    dm.setup()

    model = VesuviusModule(lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS)

    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = f"segresnetds_160_tversky03_rot90_{timestamp}"

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"../logs/{run_name}/checkpoints",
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

    callbacks = [checkpoint_callback, lr_monitor, early_stop]

    wandb_logger = WandbLogger(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=run_name,
        save_dir="../logs",
        offline=False,
    )
    wandb_logger.experiment.config.update({
        "model": MODEL_NAME,
        "input_size": MODEL_INPUT_SIZE,
        "batch_size": BATCH_SIZE,
        "accumulate": ACCUMULATE_GRAD_BATCHES,
        "effective_batch": BATCH_SIZE * ACCUMULATE_GRAD_BATCHES,
        "lr": LEARNING_RATE,
        "precision": PRECISION,
        "loss": "TverskyLoss(α=0.3,β=0.7) + CE",
        "dsdepth": DSDEPTH,
        "init_filters": INIT_FILTERS,
    })

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu",
        devices=1,
        precision=PRECISION,
        accumulate_grad_batches=ACCUMULATE_GRAD_BATCHES,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        gradient_clip_algorithm="norm",
        callbacks=callbacks,
        logger=wandb_logger,
        log_every_n_steps=10,
        val_check_interval=1.0,
        benchmark=True,
    )

    torch.set_float32_matmul_precision('medium')

    print("\n" + "="*60)
    print("Local Training - SegResNetDS 160³")
    print("="*60)
    print(f"Model:       {MODEL_NAME}")
    print(f"Input:       {MODEL_INPUT_SIZE}³")
    print(f"Batch:       {BATCH_SIZE}")
    print(f"Accumulate:  {ACCUMULATE_GRAD_BATCHES}")
    print(f"Effective:   {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES}")
    print(f"DS Depth:    {DSDEPTH}")
    print(f"Init Filters:{INIT_FILTERS}")
    print(f"Data:        {DATA_DIR}")
    print("="*60 + "\n")

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")

    trainer.fit(model, dm)

    print("\nTraining completed!")
    print(f"Checkpoints: ../logs/{run_name}/checkpoints/")


if __name__ == "__main__":
    main()
