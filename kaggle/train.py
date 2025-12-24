#!/usr/bin/env python3
"""
Kaggle 训练脚本 - Vesuvius Challenge Surface Detection

专为 Kaggle 环境优化:
- Model: SegResNetDS (Deep Supervision)
- Input: 256³ float16
- Data: /kaggle/input/vesuvius-3d-npy256-fp16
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
from monai.losses import TverskyLoss, DiceCELoss


# ==================== 硬编码配置 ====================
MODEL_NAME = "segresnetds"
MODEL_INPUT_SIZE = 256
MAX_EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"
WARMUP_EPOCHS = 10
ACCUMULATE_GRAD_BATCHES = 4

# Early Stopping 配置
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0.001

# SegResNetDS 参数
INIT_FILTERS = 32
DROPOUT_PROB = 0.2

# 数据划分
VAL_RATIO = 0.2

# Kaggle 数据目录
DATA_DIR = "/kaggle/input/vesuvius-3d-npy256-fp16"
NUM_WORKERS = 4

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
# ========================================================================


# ==================== Loss ====================
class CombinedLoss(nn.Module):
    """TverskyLoss(α=0.5, β=0.5) + DiceCELoss"""

    def __init__(self, ignore_index: int = 2):
        super().__init__()
        self.ignore_index = ignore_index

        self.tversky = TverskyLoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
            alpha=0.5,
            beta=0.5,
        )

        self.dice_ce = DiceCELoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
        )

    def forward(self, logits, targets, return_dict=False):
        mask = (targets != self.ignore_index)
        targets_sq = targets.squeeze(1)
        targets_clean = torch.where(
            mask.squeeze(1),
            targets_sq,
            torch.tensor(0, device=targets.device, dtype=targets_sq.dtype)
        )

        targets_onehot = torch.nn.functional.one_hot(
            targets_clean.long(), num_classes=logits.shape[1]
        ).float()
        targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3)
        targets_masked = targets_onehot * mask.float()

        loss_tversky = self.tversky(logits, targets_masked)
        loss_dice_ce = self.dice_ce(logits, targets_masked)
        total_loss = loss_tversky + loss_dice_ce

        if return_dict:
            return {"loss": total_loss, "tversky": loss_tversky, "dice_ce": loss_dice_ce}
        return total_loss


# ==================== Dataset ====================
class VesuviusDataset(Dataset):
    """3D CT volume dataset - float16 版本"""

    def __init__(self, image_paths: List[str], label_paths: List[str]):
        self.image_paths = image_paths
        self.label_paths = label_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        # 加载 float16 数据
        image = np.load(self.image_paths[idx])  # 已经是 float16
        label = np.load(self.label_paths[idx]).astype(np.uint8)
        frag_id = Path(self.image_paths[idx]).stem

        image_t = torch.from_numpy(image).half()  # float16
        label_t = torch.from_numpy(label).to(torch.uint8)

        return image_t, label_t, frag_id


def custom_collate(batch):
    return batch


def split_sequential(data_dir: str, val_ratio: float = 0.2):
    """按顺序划分: 前 80% train, 后 20% val"""
    data_dir = Path(data_dir)

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        csv_path = Path("/kaggle/input/vesuvius-challenge-3d-scrolls") / "train.csv"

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

    def __init__(self, data_dir: str, batch_size: int = 1, num_workers: int = 4, val_ratio: float = 0.2):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = MT.Compose([])

    def _get_train_transforms(self):
        return MT.Compose([
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            MT.RandRotated(
                keys=["image", "label"],
                range_x=0.52, range_y=0.52, range_z=0.52,
                prob=0.5, keep_size=True,
                mode=["bilinear", "nearest"],
            ),
            MT.RandCoarseDropoutd(
                keys=["image"], holes=20, spatial_size=(38, 38, 38),
                dropout_holes=True, fill_value=0, prob=0.5,
            ),
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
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
    """Lightning Module - SegResNetDS"""

    def __init__(self, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS):
        super().__init__()
        self.save_hyperparameters()

        self.model = SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dsdepth=3,
            dropout_prob=DROPOUT_PROB,
        )

        self.loss_fn = CombinedLoss(ignore_index=2)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        outputs = self(images)

        if isinstance(outputs, list):
            total_loss = 0
            weights = [1.0, 0.5, 0.25]
            loss_dict_main = None
            for i, logits in enumerate(outputs):
                if i == 0:
                    target = labels
                else:
                    scale = 2 ** i
                    lbl = labels.float() if labels.dim() == 5 else labels.float().unsqueeze(1)
                    target = torch.nn.functional.interpolate(
                        lbl, scale_factor=1/scale, mode='nearest'
                    ).long()

                loss_dict = self.loss_fn(logits, target, return_dict=True)
                total_loss += weights[i] * loss_dict["loss"]
                if i == 0:
                    loss_dict_main = loss_dict

            loss_val = total_loss / sum(weights[:len(outputs)])
        else:
            loss_dict_main = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict_main["loss"]

        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/tversky", loss_dict_main["tversky"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/dice_ce", loss_dict_main["dice_ce"], on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        outputs = self(images)
        logits = outputs[0] if isinstance(outputs, list) else outputs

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if not Path(DATA_DIR).exists():
        print(f"Data directory not found: {DATA_DIR}")
        return

    dm = VesuviusDataModule(
        data_dir=DATA_DIR,
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
    )
    dm.setup()

    model = VesuviusModule(lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS)

    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = f"segresnetds_256_kaggle_{timestamp}"

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"/kaggle/working/checkpoints",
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
        save_dir="/kaggle/working",
        offline=args.offline,
    )
    wandb_logger.experiment.config.update({
        "model": MODEL_NAME,
        "input_size": MODEL_INPUT_SIZE,
        "batch_size": args.batch_size,
        "accumulate": ACCUMULATE_GRAD_BATCHES,
        "lr": LEARNING_RATE,
        "precision": PRECISION,
        "loss": "TverskyLoss(α=0.5,β=0.5) + DiceCELoss",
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
    print("Kaggle Training - SegResNetDS 256³")
    print("="*60)
    print(f"Model:       {MODEL_NAME}")
    print(f"Input:       {MODEL_INPUT_SIZE}³ (float16)")
    print(f"Batch:       {args.batch_size}")
    print(f"Accumulate:  {ACCUMULATE_GRAD_BATCHES}")
    print(f"Data:        {DATA_DIR}")
    print(f"Offline:     {args.offline}")
    print("="*60 + "\n")

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")

    trainer.fit(model, dm)

    print("\nTraining completed!")
    print("Checkpoints: /kaggle/working/checkpoints/")


if __name__ == "__main__":
    main()
