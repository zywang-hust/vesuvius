"""
DiceFocalLoss with ignore_index support

Dice Loss: 区域级overlap，天然对类别不平衡鲁棒
Focal Loss: 关注困难样本（边界），提升SurfaceDice

手动实现以正确处理 ignore regions (label=2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """DiceFocalLoss = DiceLoss + FocalLoss (with ignore_index support)

    Args:
        ignore_index: 忽略的标签值 (default: 2)
        gamma: Focal Loss 的 gamma 参数 (default: 2.0)
        alpha: Focal Loss 的前景权重 (default: 0.75)
        lambda_dice: Dice Loss 权重 (default: 1.0)
        lambda_focal: Focal Loss 权重 (default: 1.0)
    """

    def __init__(
        self,
        ignore_index: int = 2,
        gamma: float = 2.0,
        alpha: float = 0.75,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.smooth = smooth

    def forward(self, logits, targets, return_dict=False):
        """
        Args:
            logits: (B, 2, D, H, W) - raw model output
            targets: (B, 1, D, H, W) or (B, D, H, W) - values in {0, 1, 2}
        """
        # 确保targets是正确的shape
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)  # (B, D, H, W) -> (B, 1, D, H, W)

        # Valid region mask (exclude ignore_index=2)
        mask = (targets != self.ignore_index).float()  # (B, 1, D, H, W)

        # Softmax probabilities
        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]  # (B, 1, D, H, W) - 前景概率
        pred_bg = probs[:, 0:1]  # (B, 1, D, H, W) - 背景概率

        # Ground truth
        target_fg = (targets == 1).float()  # (B, 1, D, H, W)
        target_bg = (targets == 0).float()  # (B, 1, D, H, W)

        # ===== Dice Loss (only on valid regions) =====
        # 只计算前景类的Dice
        intersection = (pred_fg * target_fg * mask).sum()
        pred_sum = (pred_fg * mask).sum()
        target_sum = (target_fg * mask).sum()

        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        dice_loss = 1.0 - dice

        # ===== Focal Loss (only on valid regions) =====
        # Focal Loss: -alpha * (1-pt)^gamma * log(pt)
        # 对前景: pt = pred_fg, alpha = self.alpha
        # 对背景: pt = pred_bg, alpha = 1 - self.alpha

        # 前景的focal loss
        pt_fg = pred_fg * target_fg + pred_bg * (1 - target_fg)  # pt for each voxel
        # 但我们需要分别处理前景和背景

        # 更简洁的实现：使用交叉熵 + focal权重
        # CE = -log(pt)
        # Focal = (1-pt)^gamma * CE

        eps = 1e-7
        # 前景voxel: target=1
        focal_fg = -self.alpha * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
        focal_fg = (focal_fg * target_fg * mask).sum()

        # 背景voxel: target=0
        focal_bg = -(1 - self.alpha) * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)
        focal_bg = (focal_bg * target_bg * mask).sum()

        # 归一化
        num_valid = mask.sum() + eps
        focal_loss = (focal_fg + focal_bg) / num_valid

        # ===== Total Loss =====
        total_loss = self.lambda_dice * dice_loss + self.lambda_focal * focal_loss

        if return_dict:
            return {
                "loss": total_loss,
                "dice": dice_loss,
                "focal": focal_loss,
            }
        return total_loss
