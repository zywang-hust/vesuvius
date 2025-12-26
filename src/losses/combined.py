"""
Combined Loss

TverskyLoss(α=0.3, β=0.7) + CrossEntropyLoss

α=0.3, β=0.7 追求召回（penalize FN more），避免断裂
手动实现以正确处理 ignore regions
"""

import torch
import torch.nn as nn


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
