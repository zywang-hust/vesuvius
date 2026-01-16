"""
Ignore-aware Asymmetric Unified Focal Loss (A-UFL)

Based on MONAI's `AsymmetricUnifiedFocalLoss`, adapted to support `ignore_index`
for Vesuvius labels {0, 1, 2} where 2 means ignore.

Key idea:
- Asymmetric focal CE: strongly suppress background gradients (focal only on bg).
- Asymmetric focal Tversky: use delta to bias recall (penalize FN more).
- Ignore voxels are removed from BOTH focal term reduction and Tversky tp/fp/fn.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricUnifiedFocalLossIgnore(nn.Module):
    """
    Ignore-aware Asymmetric Unified Focal Loss for binary segmentation.

    Args:
        ignore_index: label value to ignore (default: 2).
        weight: weight of asymmetric focal CE term (default: 0.5).
        gamma: focal exponent for background term (default: 0.5, following MONAI).
        gamma_tversky: focal exponent for the Tversky foreground term (default: None -> use `gamma`).
        delta: recall bias in Tversky + foreground weight in CE (default: 0.7).
        epsilon: numerical stability constant (default: 1e-7).
    """

    def __init__(
        self,
        ignore_index: int = 2,
        weight: float = 0.5,
        gamma: float = 0.5,
        gamma_tversky: float | None = None,
        delta: float = 0.7,
        epsilon: float = 1e-7,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.weight = float(weight)
        self.gamma = float(gamma)
        self.gamma_tversky = float(gamma if gamma_tversky is None else gamma_tversky)
        self.delta = float(delta)
        self.epsilon = float(epsilon)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, return_dict: bool = False):
        """
        Args:
            logits: (B, 2, D, H, W)
            targets: (B, 1, D, H, W) or (B, D, H, W) with values in {0,1,ignore_index}
        """
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)
        targets = targets.long()

        mask = (targets != self.ignore_index).float()  # (B, 1, ...)

        probs = torch.softmax(logits.float(), dim=1)
        probs = torch.clamp(probs, self.epsilon, 1.0 - self.epsilon)

        # One-hot labels for bg/fg, ignore voxels become all-zeros.
        y_true_bg = (targets == 0).float()
        y_true_fg = (targets == 1).float()
        y_true = torch.cat([y_true_bg, y_true_fg], dim=1)  # (B, 2, ...)

        # ===== Asymmetric Focal CE (focal on background only) =====
        cross_entropy = -y_true * torch.log(probs)

        back_ce = torch.pow(1.0 - probs[:, 0:1], self.gamma) * cross_entropy[:, 0:1]
        back_ce = (1.0 - self.delta) * back_ce

        fore_ce = self.delta * cross_entropy[:, 1:2]

        focal_map = back_ce + fore_ce  # (B, 1, ...)
        num_valid = mask.sum().clamp_min(self.epsilon)
        focal = (focal_map * mask).sum() / num_valid

        # ===== Asymmetric Focal Tversky (ignore-aware fp too) =====
        axis = list(range(2, probs.dim()))
        tp = torch.sum(y_true * probs * mask, dim=axis)  # (B, 2)
        fn = torch.sum(y_true * (1.0 - probs) * mask, dim=axis)
        fp = torch.sum((1.0 - y_true) * probs * mask, dim=axis)

        tversky_index = (tp + self.epsilon) / (
            tp + self.delta * fn + (1.0 - self.delta) * fp + self.epsilon
        )

        back_tversky = 1.0 - tversky_index[:, 0]
        fore_tversky = (1.0 - tversky_index[:, 1]) * torch.pow(
            1.0 - tversky_index[:, 1] + self.epsilon, -self.gamma_tversky
        )
        tversky = torch.mean(torch.stack([back_tversky, fore_tversky], dim=-1))

        loss = self.weight * focal + (1.0 - self.weight) * tversky

        if return_dict:
            return {"loss": loss, "focal": focal, "tversky": tversky}
        return loss
