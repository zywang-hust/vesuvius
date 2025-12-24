"""
Combined Loss

TverskyLoss(α=0.5, β=0.5) + DiceCELoss

α=0.5, β=0.5 等价于标准 Dice Loss，平衡 FP/FN
"""

import torch
import torch.nn as nn
from monai.losses import TverskyLoss, DiceCELoss


class CombinedLoss(nn.Module):
    """
    组合 Loss: TverskyLoss(α=0.5, β=0.5) + DiceCELoss
    """

    def __init__(self, ignore_index: int = 2):
        super().__init__()
        self.ignore_index = ignore_index

        self.tversky = TverskyLoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
            alpha=0.5,  # FN 权重
            beta=0.5,   # FP 权重
        )

        self.dice_ce = DiceCELoss(
            softmax=True,
            to_onehot_y=False,
            include_background=True,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        return_dict: bool = False,
    ):
        """
        Args:
            logits: (B, C=2, D, H, W) - 网络输出
            targets: (B, 1, D, H, W) - 标签 (0/1/2)
            return_dict: 是否返回 dict (用于 logging)

        Returns:
            如果 return_dict=False: total_loss (scalar)
            如果 return_dict=True: dict with 'loss', 'tversky', 'dice_ce'
        """
        # 处理 ignore_index (class 2)
        mask = (targets != self.ignore_index)

        # 准备 targets - 替换 ignore_index 为 0
        targets_sq = targets.squeeze(1)  # (B, D, H, W)
        targets_clean = torch.where(
            mask.squeeze(1),
            targets_sq,
            torch.tensor(0, device=targets.device, dtype=targets_sq.dtype)
        )

        # One-Hot Encoding: (B, D, H, W) -> (B, C=2, D, H, W)
        targets_onehot = torch.nn.functional.one_hot(
            targets_clean.long(),
            num_classes=logits.shape[1]  # C=2
        ).float()
        targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3)  # (B, C, D, H, W)

        # Mask One-Hot Targets
        targets_masked = targets_onehot * mask.float()

        # 计算 Loss
        loss_tversky = self.tversky(logits, targets_masked)
        loss_dice_ce = self.dice_ce(logits, targets_masked)
        total_loss = loss_tversky + loss_dice_ce

        if return_dict:
            return {
                "loss": total_loss,
                "tversky": loss_tversky,
                "dice_ce": loss_dice_ce,
            }
        return total_loss
