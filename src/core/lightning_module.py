"""
统一的Lightning模块 - Vesuvius Challenge Surface Detection

支持：
- 全图训练 (train.py)
- Patch训练 (train_patch.py)
- Deep Supervision
- DDP训练
- 可选 Topology loss (Betti matching)

学习率策略: Warmup + PolyLR (nnUNet 风格)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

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
        topo_loss_fn: Optional[nn.Module] = None,
        topo_weight: float = 0.0,
        topo_warmup_steps: int = 0,
        topo_every_n_steps: int = 1,
        topo_cross_block_size: Optional[int] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['model', 'loss_fn', 'topo_loss_fn'])

        self.model = model
        self.loss_fn = loss_fn
        self.ds_weights = ds_weights
        self.ignore_label = ignore_label
        self.topo_loss_fn = topo_loss_fn
        self.topo_weight = float(topo_weight)
        self.topo_warmup_steps = max(0, int(topo_warmup_steps))
        self.topo_every_n_steps = max(1, int(topo_every_n_steps))
        self.topo_cross_block_size = (
            None if topo_cross_block_size is None else int(topo_cross_block_size)
        )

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
            seg_loss = total_loss / weight_sum
            dice_val = total_dice / weight_sum
            focal_val = total_focal / weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            seg_loss = loss_dict["loss"]
            dice_val = loss_dict["dice"]
            focal_val = loss_dict["focal"]

        topo_loss = None
        topo_stats: Optional[Dict[str, Any]] = None
        should_topo = (
            self.topo_loss_fn is not None
            and self.topo_weight > 0
            and (self.global_step % self.topo_every_n_steps == 0)
        )
        if should_topo:
            logits0 = outputs[0] if isinstance(outputs, list) else outputs
            try:
                try:
                    topo_out = self.topo_loss_fn(
                        logits0,
                        labels,
                        return_dict=True,
                        cross_block_size=self.topo_cross_block_size,
                    )
                except TypeError:
                    topo_out = self.topo_loss_fn(logits0, labels, return_dict=True)

                if isinstance(topo_out, dict):
                    topo_loss = topo_out.get("loss")
                    stats = topo_out.get("stats")
                    if stats is not None:
                        topo_stats = {
                            "seconds_prepare_numpy": float(
                                getattr(stats, "seconds_prepare_numpy", 0.0)
                            ),
                            "seconds_compute_matching": float(
                                getattr(stats, "seconds_compute_matching", 0.0)
                            ),
                            "seconds_gather_and_reduce": float(
                                getattr(stats, "seconds_gather_and_reduce", 0.0)
                            ),
                            "matched_terms": float(getattr(stats, "matched_pairs", 0.0)),
                            "unmatched_terms": float(
                                getattr(stats, "unmatched_pairs_input1", 0.0)
                            ),
                        }
                    cross_block = topo_out.get("cross_block")
                    if isinstance(cross_block, dict):
                        topo_stats = topo_stats or {}
                        matched_total = float(cross_block.get("input1_matched_total", 0))
                        matched_cross = float(cross_block.get("input1_matched_cross", 0))
                        unmatched_total = float(cross_block.get("input1_unmatched_total", 0))
                        unmatched_cross = float(cross_block.get("input1_unmatched_cross", 0))
                        all_total = matched_total + unmatched_total
                        all_cross = matched_cross + unmatched_cross
                        topo_stats["cross_block_input1_total_ratio"] = (
                            all_cross / all_total if all_total > 0 else 0.0
                        )
                        topo_stats["cross_block_input1_match_ratio"] = (
                            matched_cross / matched_total if matched_total > 0 else 0.0
                        )
                        topo_stats["cross_block_input1_unmatched_ratio"] = (
                            unmatched_cross / unmatched_total if unmatched_total > 0 else 0.0
                        )
                else:
                    topo_loss = topo_out
            except Exception as e:
                topo_loss = None
                topo_stats = {"error": str(e)}

        if topo_loss is not None:
            topo_weight_eff = self.topo_weight
            if self.topo_warmup_steps > 0:
                topo_weight_eff = self.topo_weight * min(
                    1.0, float(self.global_step + 1) / float(self.topo_warmup_steps)
                )
            self.log(
                "train/topo_weight_eff",
                torch.tensor(topo_weight_eff, device=seg_loss.device, dtype=torch.float32),
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )
            topo_term = topo_weight_eff * topo_loss
            self.log(
                "train/topo_loss_weighted",
                topo_term,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )
            self.log(
                "train/topo_weighted_to_seg_ratio",
                topo_term.detach() / (seg_loss.detach() + 1e-12),
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )
            loss_val = seg_loss + topo_weight_eff * topo_loss
        else:
            loss_val = seg_loss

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
            "train/seg_loss",
            seg_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            sync_dist=False,
            batch_size=batch_size,
        )
        if topo_loss is not None:
            self.log(
                "train/topo_loss",
                topo_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )
        if topo_stats is not None:
            for k, v in topo_stats.items():
                if k == "error":
                    continue
                self.log(
                    f"train/topo/{k}",
                    torch.tensor(v, device=loss_val.device, dtype=torch.float32),
                    on_step=True,
                    on_epoch=False,
                    prog_bar=False,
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
        decay_params = []
        no_decay_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = AdamW(
            [
                {"params": decay_params, "weight_decay": self.hparams.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
        )

        # Warmup: 线性增长到 base_lr
        def warmup_lambda(epoch):
            if self.hparams.warmup_epochs <= 0:
                return 1.0
            return min(1.0, (epoch + 1) / self.hparams.warmup_epochs)

        warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

        # CosineAnnealing: warmup 结束后余弦衰减到 eta_min
        cosine_epochs = max(1, self.hparams.max_epochs - self.hparams.warmup_epochs)
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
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
