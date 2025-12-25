"""
Combined Loss

TverskyLoss(α=0.3, β=0.7) + FocalLoss(γ=2, α=0.75)

- Tversky: 控制召回/精度平衡（宏观）
- Focal: 聚焦难分类样本，降低易分类背景的梯度贡献（微观）
手动实现以正确处理 ignore regions
"""

import torch
import torch.nn as nn


class CombinedLoss(nn.Module):
    """TverskyLoss(α=0.3, β=0.7) + FocalLoss(γ=2, α=0.75)

    Manual implementation to correctly handle ignore regions.
    - Tversky: 控制召回/精度平衡（宏观）
    - Focal: 聚焦难分类样本，降低易分类背景的梯度贡献（微观）
    """

    def __init__(
        self,
        ignore_index: int = 2,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.75,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        # Tversky params
        self.tversky_alpha = tversky_alpha  # FP weight
        self.tversky_beta = tversky_beta    # FN weight
        self.smooth = 1e-5
        # Focal params
        self.focal_gamma = focal_gamma  # focusing parameter
        self.focal_alpha = focal_alpha  # foreground class weight

    def forward(self, logits, targets, return_dict=False):
        """
        Args:
            logits: (B, 2, D, H, W) - raw model output
            targets: (B, 1, D, H, W) - values in {0, 1, 2}
        """
        # Valid region mask (exclude ignore_index=2)
        mask = (targets != self.ignore_index).float()  # (B, 1, D, H, W)

        # Softmax probabilities
        probs = torch.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]  # (B, 1, D, H, W)

        # Ground truth foreground
        target_fg = (targets == 1).float()  # (B, 1, D, H, W)

        # ===== Tversky Loss (only on valid regions) =====
        tp = (pred_fg * target_fg * mask).sum()
        fp = (pred_fg * (1 - target_fg) * mask).sum()
        fn = ((1 - pred_fg) * target_fg * mask).sum()

        tversky = 1.0 - (tp + self.smooth) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.smooth
        )

        # ===== Focal Loss (with ignore handling) =====
        targets_sq = targets.squeeze(1)  # (B, D, H, W)
        valid_mask = (targets_sq != self.ignore_index)

        # Replace ignore with 0 (won't affect loss due to mask)
        targets_clean = torch.where(valid_mask, targets_sq, torch.zeros_like(targets_sq))

        # One-hot encoding
        targets_onehot = nn.functional.one_hot(targets_clean.long(), num_classes=2)
        targets_onehot = targets_onehot.permute(0, 4, 1, 2, 3).float()  # (B, 2, D, H, W)

        # p_t: probability of true class
        p_t = (probs * targets_onehot).sum(dim=1)  # (B, D, H, W)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.focal_gamma

        # Class weight: alpha for foreground, (1-alpha) for background
        alpha_t = torch.where(targets_clean == 1, self.focal_alpha, 1 - self.focal_alpha)

        # Focal loss: -alpha_t * (1-p_t)^gamma * log(p_t)
        focal_ce = -torch.log(p_t.clamp(min=1e-8))
        focal_per_pixel = alpha_t * focal_weight * focal_ce

        # Mean over valid pixels only
        focal = (focal_per_pixel * valid_mask.float()).sum() / (valid_mask.sum() + 1e-8)

        total_loss = tversky + focal

        if return_dict:
            return {"loss": total_loss, "tversky": tversky, "focal": focal}
        return total_loss
