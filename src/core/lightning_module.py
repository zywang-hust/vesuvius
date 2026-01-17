"""
统一的Lightning模块 - Vesuvius Challenge Surface Detection

支持：
- 全图训练 (train.py)
- Patch训练 (train_patch.py)
- Deep Supervision
- DDP训练
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR


class VesuviusSegmentationModule(pl.LightningModule):
    """
    通用分割模块

    Args:
        model: 分割网络 (SegResNetDS, UNet, etc.)
        loss_fn: 损失函数 (DiceFocalLoss, etc.)
        ds_weights: Deep Supervision 权重列表 [1.0, 0.5, 0.25]
        lr: 学习率
        weight_decay: 权重衰减
        max_epochs: 最大训练轮数
        warmup_epochs: Warmup轮数
        eta_min: CosineAnnealing 最小学习率
        ignore_label: 忽略的标签值 (default: 2)
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        ds_weights: list,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 200,
        warmup_epochs: int = 10,
        eta_min: float = 5e-6,
        ignore_label: int = 2,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['model', 'loss_fn'])

        self.model = model
        self.loss_fn = loss_fn
        self.ds_weights = ds_weights
        self.ignore_label = ignore_label

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        # 处理不同的batch格式
        # train.py: (images, labels, frag_ids)
        # train_patch.py: (images, labels)
        if len(batch) == 3:
            images, labels, frag_ids = batch
        else:
            images, labels = batch

        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision: 多尺度输出
        if isinstance(outputs, list):
            total_loss = 0.0
            total_dice = 0.0
            total_focal = 0.0
            for i, logits in enumerate(outputs):
                # 下采样labels到对应尺度
                if i > 0:
                    scale = 2**i
                    # 确保 labels 有 channel 维度以便 interpolate
                    if labels.dim() == 4:
                        labels_for_interp = labels.unsqueeze(1).float()
                    else:
                        labels_for_interp = labels.float()

                    labels_scaled = torch.nn.functional.interpolate(
                        labels_for_interp,
                        scale_factor=1 / scale,
                        mode="nearest",
                    ).long()

                    # 恢复到原始维度格式
                    if labels.dim() == 4:
                        labels_scaled = labels_scaled.squeeze(1)
                else:
                    labels_scaled = labels

                loss_dict = self.loss_fn(logits, labels_scaled, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                total_dice += self.ds_weights[i] * loss_dict["dice"]
                total_focal += self.ds_weights[i] * loss_dict["focal"]

            # 归一化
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
        # 处理不同的batch格式
        if len(batch) == 3:
            images, labels, frag_ids = batch
        else:
            images, labels = batch

        batch_size = images.shape[0]

        logits = self(images)
        # 验证时只用全分辨率输出
        if isinstance(logits, list):
            logits = logits[0]

        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = labels != self.ignore_label

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        # Sample-wise Dice 计算（避免 DDP 不同 batch size 的问题）
        batch_size = images.shape[0]
        dices = []
        for i in range(batch_size):
            pred_i = preds_bin[i]
            label_i = labels_bin[i]
            mask_i = mask[i]

            intersection_i = (pred_i * label_i * mask_i.float()).sum()
            union_i = ((pred_i + label_i) * mask_i.float()).sum()
            dice_i = (2.0 * intersection_i + 1e-6) / (union_i + 1e-6)
            dices.append(dice_i)

        dice = torch.stack(dices).mean()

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
            optimizer,
            lr_lambda=lambda epoch: min(1.0, (epoch + 1) / self.hparams.warmup_epochs)
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.hparams.max_epochs - self.hparams.warmup_epochs),
            eta_min=self.hparams.eta_min,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.hparams.warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
