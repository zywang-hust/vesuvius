"""
统一的Lightning模块 - Vesuvius Challenge Surface Detection

支持：
- 全图训练 (train.py)
- Patch训练 (train_patch.py)
- Deep Supervision
- DDP训练

学习率策略: Warmup + PolyLR (nnUNet 风格)
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, SequentialLR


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
        eta_min: 最小学习率
        poly_power: PolyLR 的 power 参数 (default: 0.9, nnUNet 默认)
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
        eta_min: float = 1e-5,
        poly_power: float = 0.9,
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
            # 检查权重数量匹配输出数量（在循环前检查，避免 IndexError）
            if len(outputs) != len(self.ds_weights):
                raise ValueError(
                    f"Deep Supervision outputs count ({len(outputs)}) != "
                    f"ds_weights count ({len(self.ds_weights)})"
                )

            total_loss = 0.0
            total_dice = 0.0
            total_focal = 0.0
            for i, logits in enumerate(outputs):
                # 下采样labels到对应尺度
                if i > 0:
                    scale = 2**i
                    # 确保 labels 有 channel 维度以便 interpolate
                    if labels.dim() == 4:  # (B, D, H, W)
                        labels_for_interp = labels.unsqueeze(1).float()
                        need_squeeze = True
                    else:  # (B, 1, D, H, W)
                        labels_for_interp = labels.float()
                        need_squeeze = False

                    labels_scaled = torch.nn.functional.interpolate(
                        labels_for_interp,
                        scale_factor=1 / scale,
                        mode="nearest",
                    ).long()

                    # 恢复到原始维度格式
                    if need_squeeze:
                        labels_scaled = labels_scaled.squeeze(1)
                else:
                    labels_scaled = labels

                loss_dict = self.loss_fn(logits, labels_scaled, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                total_dice += self.ds_weights[i] * loss_dict["dice"]
                total_focal += self.ds_weights[i] * loss_dict["focal"]

            # 归一化
            weight_sum = sum(self.ds_weights)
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

        # Batch-wise Dice 计算（Micro-averaging，所有 voxels 池化）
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

        # Warmup: 线性增长到 base_lr
        def warmup_lambda(epoch):
            if self.hparams.warmup_epochs <= 0:
                return 1.0
            return min(1.0, (epoch + 1) / self.hparams.warmup_epochs)

        warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

        # PolyLR: lr = base_lr * (1 - epoch/max_epochs)^power
        # 比 CosineAnnealing 衰减更平缓，后期学习率更高
        poly_epochs = max(1, self.hparams.max_epochs - self.hparams.warmup_epochs)
        eta_min_ratio = self.hparams.eta_min / self.hparams.lr

        def poly_lambda(epoch):
            # epoch 是相对于 poly 阶段的 epoch（从 0 开始）
            progress = epoch / poly_epochs
            poly_factor = (1 - progress) ** self.hparams.poly_power
            return max(eta_min_ratio, poly_factor)

        poly_scheduler = LambdaLR(optimizer, lr_lambda=poly_lambda)

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, poly_scheduler],
            milestones=[self.hparams.warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
