#!/usr/bin/env python3
"""
Minimal correctness tests for ignore-aware Asymmetric Unified Focal Loss.

Run from `src/scripts`:
  python test_auf_ignore_loss.py
"""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))  # Add src/ to path
from losses.asymmetric_unified_focal import AsymmetricUnifiedFocalLossIgnore


class TestAsymmetricUnifiedFocalLossIgnore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.loss_fn = AsymmetricUnifiedFocalLossIgnore(
            ignore_index=2,
            weight=0.5,
            gamma=0.5,
            delta=0.7,
        )

    def test_ignore_invariance(self):
        b, d, h, w = 2, 8, 8, 8
        logits = torch.randn(b, 2, d, h, w, requires_grad=True)
        targets = torch.randint(0, 2, (b, 1, d, h, w), dtype=torch.long)
        targets[:, :, :2] = 2  # ignore a slab

        loss1 = self.loss_fn(logits, targets)

        logits2 = logits.detach().clone().requires_grad_(True)
        ignore_mask = (targets == 2).float()
        noise = torch.randn_like(logits2) * ignore_mask.expand_as(logits2) * 10.0
        with torch.no_grad():
            logits2 += noise

        loss2 = self.loss_fn(logits2, targets)
        self.assertTrue(torch.allclose(loss1, loss2, atol=1e-6, rtol=1e-6))

    def test_monotonicity_better_prediction_lower_loss(self):
        b, d, h, w = 1, 6, 6, 6
        targets = torch.zeros(b, 1, d, h, w, dtype=torch.long)
        targets[:, :, :, :3] = 1  # foreground half

        logits_good = torch.full((b, 2, d, h, w), -5.0)
        logits_good[:, 0] = torch.where(targets.squeeze(1) == 0, 5.0, -5.0)
        logits_good[:, 1] = torch.where(targets.squeeze(1) == 1, 5.0, -5.0)

        logits_bad = -logits_good

        loss_good = self.loss_fn(logits_good, targets)
        loss_bad = self.loss_fn(logits_bad, targets)
        self.assertLess(loss_good.item(), loss_bad.item())

    def test_backward_finite(self):
        b, d, h, w = 2, 8, 8, 8
        logits = torch.randn(b, 2, d, h, w, requires_grad=True)
        targets = torch.randint(0, 3, (b, 1, d, h, w), dtype=torch.long)
        loss = self.loss_fn(logits, targets)
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_all_ignore_is_zero(self):
        b, d, h, w = 1, 6, 6, 6
        logits = torch.randn(b, 2, d, h, w)
        targets = torch.full((b, 1, d, h, w), 2, dtype=torch.long)
        loss = self.loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), 0.0, places=7)


if __name__ == "__main__":
    unittest.main()

