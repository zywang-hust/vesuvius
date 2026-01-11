"""
DiceFocalLoss with ignore_index support and optional label smoothing

Dice Loss: 区域级overlap，天然对类别不平衡鲁棒
Focal Loss: 关注困难样本（边界），提升SurfaceDice
Label Smoothing: 仅对 FocalLoss 应用，软化 target 防止过拟合

手动实现以正确处理 ignore regions (label=2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """DiceFocalLoss = DiceLoss + FocalLoss + MSRecallLoss (with ignore_index support)

    Args:
        ignore_index: 忽略的标签值 (default: 2)
        gamma: Focal Loss 的 gamma 参数 (default: 2.0)
        alpha: Focal Loss 的前景权重 (default: 0.75)
        lambda_dice: Dice Loss 权重 (default: 1.0)
        lambda_focal: Focal Loss 权重 (default: 1.0)
        lambda_msrec: Medial Surface Recall Loss 权重 (default: 0.0, 需显式启用)
        label_smoothing: 仅对 FocalLoss 应用的平滑系数 (default: 0.0)
    """

    def __init__(
        self,
        ignore_index: int = 2,
        gamma: float = 2.0,
        alpha: float = 0.75,
        lambda_dice: float = 1.0,
        lambda_focal: float = 1.0,
        lambda_msrec: float = 0.0,
        smooth: float = 1e-5,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_dice = lambda_dice
        self.lambda_focal = lambda_focal
        self.lambda_msrec = lambda_msrec
        self.smooth = smooth
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, medial_surface=None, return_dict=False):
        """
        Args:
            logits: (B, 2, D, H, W) - raw model output
            targets: (B, 1, D, H, W) or (B, D, H, W) - values in {0, 1, 2}
            medial_surface: (B, 1, D, H, W) or (B, D, H, W) - binary mask, optional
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

        # Ground truth (hard labels for Dice)
        target_fg = (targets == 1).float()  # (B, 1, D, H, W)
        target_bg = (targets == 0).float()  # (B, 1, D, H, W)

        # ===== Dice Loss (保持 hard label，不受 smoothing 影响) =====
        intersection = (pred_fg * target_fg * mask).sum()
        pred_sum = (pred_fg * mask).sum()
        target_sum = (target_fg * mask).sum()

        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        dice_loss = 1.0 - dice

        # ===== Focal Loss (应用 label smoothing) =====
        eps = 1e-7
        ε = self.label_smoothing

        if ε > 0:
            # Label smoothing: soft_target = hard_target * (1-ε) + ε/K, K=2
            # 前景 voxel (target=1): soft_fg = 1*(1-ε) + ε/2 = 1 - ε/2
            # 背景 voxel (target=0): soft_fg = 0*(1-ε) + ε/2 = ε/2
            soft_target_fg = target_fg * (1 - ε) + ε / 2  # 各 voxel 对前景类的 soft target
            soft_target_bg = target_bg * (1 - ε) + ε / 2  # 各 voxel 对背景类的 soft target

            # Focal Loss with soft targets:
            # L = -α * soft_fg * (1-pred_fg)^γ * log(pred_fg)
            #     -(1-α) * soft_bg * (1-pred_bg)^γ * log(pred_bg)
            focal_fg = -self.alpha * soft_target_fg * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
            focal_bg = -(1 - self.alpha) * soft_target_bg * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)

            # mask 确保 ignore 区域不贡献 loss
            focal_loss_raw = (focal_fg + focal_bg) * mask
        else:
            # 无 smoothing: 原始实现
            # 前景voxel: target=1
            focal_fg = -self.alpha * ((1 - pred_fg + eps) ** self.gamma) * torch.log(pred_fg + eps)
            focal_fg = focal_fg * target_fg * mask

            # 背景voxel: target=0
            focal_bg = -(1 - self.alpha) * ((1 - pred_bg + eps) ** self.gamma) * torch.log(pred_bg + eps)
            focal_bg = focal_bg * target_bg * mask

            focal_loss_raw = focal_fg + focal_bg

        # 归一化
        num_valid = mask.sum() + eps
        focal_loss = focal_loss_raw.sum() / num_valid

        # ===== Medial Surface Recall Loss =====
        msrec_loss = torch.tensor(0.0, device=logits.device)
        if medial_surface is not None and self.lambda_msrec > 0:
            if medial_surface.dim() == 4:
                medial_surface = medial_surface.unsqueeze(1)
            ms_mask = (medial_surface == 1).float()  # (B, 1, D, H, W)
            # Recall = TP / (TP + FN) = sum(pred * ms) / sum(ms)
            # 只在 valid region (mask) 内计算
            ms_valid = ms_mask * mask
            inter = (pred_fg * ms_valid).sum()
            total_ms = ms_valid.sum()
            ms_recall = (inter + self.smooth) / (total_ms + self.smooth)
            msrec_loss = 1.0 - ms_recall

        # ===== Total Loss =====
        total_loss = self.lambda_dice * dice_loss + self.lambda_focal * focal_loss + self.lambda_msrec * msrec_loss

        if return_dict:
            return {
                "loss": total_loss,
                "dice": dice_loss,
                "focal": focal_loss,
                "msrec": msrec_loss,
            }
        return total_loss
