#!/usr/bin/env python3
"""
训练脚本 - Vesuvius Challenge Surface Detection

- Model: MedNeXt (ConvNeXt-based, 2023)
- Loss: TverskyLoss(α=0.5, β=0.5) + DiceCELoss
- Input: 160³
- Batch: 1, Accumulate: 24 (有效 batch=24)
- LR: 1e-3, WD: 1e-4
- Scheduler: 10-epoch Warmup + CosineAnnealingLR
- Gradient Clip: 1.0
- Precision: 16-mixed
- Epochs: 200, Early Stop: 20
"""

import argparse
from datetime import datetime

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

import sys
from pathlib import Path

# 添加 src 目录到 Python 路径
_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent
sys.path.insert(0, str(_SRC_DIR))

from core.models import build_model
from losses.combined import CombinedLoss
from data.dataset import VesuviusDataModule


# ==================== 硬编码配置 ====================
MODEL_NAME = "mednext"
MODEL_INPUT_SIZE = 160
BATCH_SIZE = 1
ACCUMULATE_GRAD_BATCHES = 24  # 有效 batch = 1 × 24 = 24
MAX_EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"
WARMUP_EPOCHS = 10

# Early Stopping 配置
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0.001

# SegResNetDS 参数
INIT_FILTERS = 32  # SegResNetDS 默认值
DROPOUT_PROB = 0.2

# 数据划分
VAL_RATIO = 0.2

# 数据 - 使用绝对路径
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = str(SCRIPT_DIR.parent.parent / "data" / "npy_160")
NUM_WORKERS = 8

# 调试/离线模式
DEBUG_MODE = False  # True: fast_dev_run=2
OFFLINE_MODE = False  # True: wandb offline
# ========================================================================


class VesuviusModule(pl.LightningModule):
    """
    Lightning Module - Vesuvius Surface Detection
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        input_size: int = MODEL_INPUT_SIZE,
        lr: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        max_epochs: int = MAX_EPOCHS,
        init_filters: int = INIT_FILTERS,
        dropout_prob: float = DROPOUT_PROB,
    ):
        super().__init__()
        self.save_hyperparameters()

        # 模型 - SegResNet
        self.model = build_model(
            name=model_name,
            in_channels=1,
            out_channels=2,
            init_filters=init_filters,
            dropout_prob=dropout_prob,
        )

        # Loss
        self.loss_fn = CombinedLoss(ignore_index=2)

        # 验证时收集预测
        self.val_preds = []
        self.val_labels = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """训练步骤 - 支持 Deep Supervision"""
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        # 前向传播
        outputs = self(images)  # SegResNetDS 返回 list

        # Deep Supervision: 对多尺度输出计算 loss
        if isinstance(outputs, list):
            total_loss = 0
            weights = [1.0, 0.5, 0.25]  # 主输出权重最高
            loss_dict_main = None
            for i, logits in enumerate(outputs):
                # 下采样 label 到对应尺度
                if i == 0:
                    target = labels
                else:
                    scale = 2 ** i
                    # labels: (B, 1, D, H, W)
                    if labels.dim() == 4:
                        lbl = labels.float().unsqueeze(1)
                    else:
                        lbl = labels.float()
                    # 保持 (B, 1, D, H, W) 格式
                    target = torch.nn.functional.interpolate(
                        lbl,
                        scale_factor=1/scale,
                        mode='nearest'
                    ).long()

                loss_dict = self.loss_fn(logits, target, return_dict=True)
                total_loss += weights[i] * loss_dict["loss"]
                if i == 0:
                    loss_dict_main = loss_dict

            loss_val = total_loss / sum(weights[:len(outputs)])
        else:
            loss_dict_main = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict_main["loss"]

        # 记录
        self.log("train/loss", loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log("train/tversky", loss_dict_main["tversky"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log("train/dice_ce", loss_dict_main["dice_ce"], on_step=False, on_epoch=True, batch_size=batch_size)

        return loss_val

    def validation_step(self, batch, batch_idx):
        """验证步骤 - 只用主输出"""
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        # 前向传播
        outputs = self(images)

        # Deep Supervision: 只用第一个输出（全分辨率）
        logits = outputs[0] if isinstance(outputs, list) else outputs

        # 计算 loss
        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        # 计算 Dice (简单的二分类 dice)
        preds = torch.softmax(logits, dim=1)[:, 1:2]  # (B, 1, D, H, W) - 取 class 1 的概率
        mask = (labels != 2)  # 忽略 class 2

        # 简单 Dice
        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = ((preds_bin * labels_bin * mask.float()).sum())
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        # 记录
        self.log("val/loss", loss_val, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dice_score", dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.log("val/tversky", loss_dict["tversky"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dice_ce", loss_dict["dice_ce"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        """配置优化器和调度器 - 10-epoch Warmup + CosineAnnealing"""
        # AdamW
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        # Warmup: 前 10 个 epoch 线性升到目标 LR
        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS),
        )

        # Cosine: 从 warmup 结束后开始
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS),
            eta_min=1e-6,
        )

        # 组合: Warmup (epoch 0-9) → Cosine (其余 epoch)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[WARMUP_EPOCHS],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def main():
    # 检查数据目录
    if not Path(DATA_DIR).exists():
        print(f"Data directory not found: {DATA_DIR}")
        print(f"Run preprocessing first: python -m data.preprocess --size {MODEL_INPUT_SIZE}")
        return

    # ========== DataModule ==========
    dm = VesuviusDataModule(
        data_dir=DATA_DIR,
        input_size=MODEL_INPUT_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
    )
    dm.setup()

    # ========== Model ==========
    model = VesuviusModule(
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_epochs=MAX_EPOCHS,
        init_filters=INIT_FILTERS,
        dropout_prob=DROPOUT_PROB,
    )

    # ========== Callbacks ==========
    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = f"mednext_160_k7_{timestamp}"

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

    # Early Stopping
    early_stop = EarlyStopping(
        monitor="val/dice_score",
        mode="max",
        patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_MIN_DELTA,
        verbose=True,
        check_on_train_epoch_end=False,
    )

    callbacks = [checkpoint_callback, lr_monitor, early_stop]

    # ========== Logger ==========
    if not DEBUG_MODE:
        wandb_logger = WandbLogger(
            entity="1278117059-huazhong-university-of-science-and-technology",
            project="vesuvius-challenge",
            name=run_name,
            save_dir="../logs",
            offline=OFFLINE_MODE,
        )
        wandb_logger.experiment.config.update({
            "model": MODEL_NAME,
            "input_size": MODEL_INPUT_SIZE,
            "batch_size": BATCH_SIZE,
            "accumulate": ACCUMULATE_GRAD_BATCHES,
            "effective_batch": BATCH_SIZE * ACCUMULATE_GRAD_BATCHES,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP_VAL,
            "precision": PRECISION,
            "epochs": MAX_EPOCHS,
            "scheduler": f"warmup{WARMUP_EPOCHS}+cosine",
            "warmup_epochs": WARMUP_EPOCHS,
            "val_ratio": VAL_RATIO,
            "init_filters": INIT_FILTERS,
            "dropout_prob": DROPOUT_PROB,
            "loss": "TverskyLoss(α=0.5,β=0.5) + DiceCELoss",
            "augmentation": "rot±30°, dropout24³×20holes",
        })
    else:
        wandb_logger = None

    # ========== Trainer ==========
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
        fast_dev_run=2 if DEBUG_MODE else False,
        detect_anomaly=False,
        enable_model_summary=False,
    )

    torch.set_float32_matmul_precision('medium')

    # ========== 打印配置 ==========
    print("\n" + "="*60)
    print("Training Configuration")
    print("="*60)
    print(f"Model:           {MODEL_NAME}")
    print(f"Input Size:      {MODEL_INPUT_SIZE}³")
    print(f"Batch Size:      {BATCH_SIZE}")
    print(f"Accumulate:      {ACCUMULATE_GRAD_BATCHES} (effective={BATCH_SIZE * ACCUMULATE_GRAD_BATCHES})")
    print(f"Epochs:          {MAX_EPOCHS}")
    print(f"Learning Rate:   {LEARNING_RATE}")
    print(f"Weight Decay:    {WEIGHT_DECAY}")
    print(f"Gradient Clip:   {GRADIENT_CLIP_VAL}")
    print(f"Precision:       {PRECISION}")
    print(f"Val Ratio:       {VAL_RATIO} (sequential split)")
    print(f"Data Dir:        {DATA_DIR}")
    print(f"Run Name:        {run_name}")
    print(f"Loss:            TverskyLoss(α=0.5,β=0.5) + DiceCELoss")
    print("="*60 + "\n")

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {trainable_params/1e6:.1f}M / {total_params/1e6:.1f}M")
    print(f"Train Samples: {len(dm.train_dataset)}")
    print(f"Val Samples:   {len(dm.val_dataset)}")
    print()

    # ========== Training ==========
    trainer.fit(model, dm)

    print("\nTraining completed!")
    print(f"Checkpoints: ../logs/{run_name}/checkpoints/")


if __name__ == "__main__":
    main()
