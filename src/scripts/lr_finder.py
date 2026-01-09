#!/usr/bin/env python3
"""
使用 MONAI LearningRateFinder 的学习率范围测试（对齐 train.py 配置）
"""

import os
# 显存优化 - 必须在 import torch 之前设置
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from monai.networks.nets import SegResNetDS
from monai.optimizers import LearningRateFinder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from losses.dice_focal import DiceFocalLoss
from data.dataset import VesuviusDataset, split_sequential, VesuviusDataModule


# ==================== 硬编码配置（对齐 train.py） ====================
MODEL_NAME = "segresnetds"
INIT_FILTERS = 32
DS_DEPTH = 3
DS_WEIGHTS = [1.0, 0.5, 0.25]

FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
LABEL_SMOOTHING = 0.0

LEARNING_RATE = 1e-6  # 起始 LR（可改）
END_LR = 1.0          # 终止 LR（可改）
NUM_ITER = 100
STEP_MODE = "exp"     # "exp" or "linear"
SMOOTH_F = 0.05
DIVERGE_TH = 5
AMP = True

# 训练端真实配置（用于对齐 8 卡全局 batch）
TRAIN_BATCH_SIZE = 2
TRAIN_ACCUMULATE_GRAD_BATCHES = 2
NUM_DEVICES = 8

# lr_finder 单卡配置（如 OOM，降这个）
FINDER_BATCH_SIZE = 1

VAL_RATIO = 0.2
BATCH_SIZE = FINDER_BATCH_SIZE
GLOBAL_TRAIN_BATCH = TRAIN_BATCH_SIZE * TRAIN_ACCUMULATE_GRAD_BATCHES * NUM_DEVICES
if GLOBAL_TRAIN_BATCH % BATCH_SIZE != 0:
    raise ValueError(f"GLOBAL_TRAIN_BATCH={GLOBAL_TRAIN_BATCH} not divisible by BATCH_SIZE={BATCH_SIZE}")
ACCUMULATE_GRAD_BATCHES = GLOBAL_TRAIN_BATCH // BATCH_SIZE
NUM_WORKERS = 2
APPLY_AUG = True

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = str(SCRIPT_DIR.parent.parent / "data" / "npy_320_nearest")
OUTPUT_DIR = SCRIPT_DIR.parent.parent / "visualizations" / "lr_finder"

SKIP_START = 0
SKIP_END = 0
# ===================================================================


def build_model() -> torch.nn.Module:
    return SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=INIT_FILTERS,
        dsdepth=DS_DEPTH,
    )


def build_loss_fn():
    return DiceFocalLoss(
        ignore_index=2,
        gamma=FOCAL_GAMMA,
        alpha=FOCAL_ALPHA,
        label_smoothing=LABEL_SMOOTHING,
    )


def ds_loss_wrapper(loss_fn, outputs, labels):
    if isinstance(outputs, list):
        total_loss = 0.0
        for i, logits in enumerate(outputs):
            if i > 0:
                scale = 2 ** i
                labels_scaled = torch.nn.functional.interpolate(
                    labels.float(),
                    scale_factor=1 / scale,
                    mode="nearest",
                ).long()
            else:
                labels_scaled = labels

            loss_dict = loss_fn(logits, labels_scaled, return_dict=True)
            total_loss += DS_WEIGHTS[i] * loss_dict["loss"]

        weight_sum = sum(DS_WEIGHTS[:len(outputs)])
        return total_loss / weight_sum

    loss_dict = loss_fn(outputs, labels, return_dict=True)
    return loss_dict["loss"]


def make_collate(train_transforms):
    def _collate(batch: List[Tuple[torch.Tensor, torch.Tensor, str]]):
        images = torch.stack([x for x, y, fid in batch])
        labels = torch.stack([y for x, y, fid in batch])

        if APPLY_AUG and train_transforms is not None:
            x_list, y_list = [], []
            for i in range(images.shape[0]):
                data = {"image": images[i], "label": labels[i]}
                data = train_transforms(data)
                x_list.append(data["image"])
                y_list.append(data["label"])
            images = torch.stack(x_list)
            labels = torch.stack(y_list)

        return images.float(), labels.long()

    return _collate


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("MONAI LearningRateFinder (对齐 train.py)")
    print("=" * 60)
    print(f"Data Dir: {DATA_DIR}")
    print(f"Device: {device}")
    train_global = GLOBAL_TRAIN_BATCH
    finder_global = BATCH_SIZE * ACCUMULATE_GRAD_BATCHES
    print(f"Batch Size: {BATCH_SIZE}, Accum Steps: {ACCUMULATE_GRAD_BATCHES}")
    print(f"Train Global Batch: {train_global}, Finder Global Batch: {finder_global}")
    print(f"LR Range: {LEARNING_RATE} -> {END_LR} ({STEP_MODE}, iters={NUM_ITER})")
    print(f"Augment: {APPLY_AUG}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_imgs, train_lbls, val_imgs, val_lbls = split_sequential(DATA_DIR, val_ratio=VAL_RATIO)
    train_ds = VesuviusDataset(train_imgs, train_lbls)

    dm = VesuviusDataModule(DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, val_ratio=VAL_RATIO)
    train_transforms = dm._get_train_transforms()

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=make_collate(train_transforms),
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
        drop_last=True,
    )

    model = build_model()
    if AMP:
        class _AmpWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                if x.is_cuda:
                    with torch.autocast("cuda", dtype=torch.float16):
                        return self.inner(x)
                return self.inner(x)

        model = _AmpWrapper(model)
    loss_fn = build_loss_fn()

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    def criterion(outputs, labels):
        return ds_loss_wrapper(loss_fn, outputs, labels)

    lr_finder = LearningRateFinder(
        model,
        optimizer,
        criterion,
        device=device,
        amp=False,
        verbose=True,
    )

    lr_finder.range_test(
        train_loader,
        val_loader=None,
        start_lr=LEARNING_RATE,
        end_lr=END_LR,
        num_iter=NUM_ITER,
        step_mode=STEP_MODE,
        smooth_f=SMOOTH_F,
        diverge_th=DIVERGE_TH,
        accumulation_steps=ACCUMULATE_GRAD_BATCHES,
        non_blocking_transfer=True,
        auto_reset=True,
    )

    lr_at_grad, loss_at_grad = lr_finder.get_steepest_gradient(skip_start=SKIP_START, skip_end=SKIP_END)
    print(f"\n[Result] Steepest gradient lr={lr_at_grad}, loss={loss_at_grad}")

    history_path = OUTPUT_DIR / "lr_finder_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(lr_finder.history, f, indent=2)
    print(f"Saved history: {history_path}")

    # Plot (optional)
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        lr_finder.plot(skip_start=SKIP_START, skip_end=SKIP_END, log_lr=True, ax=ax, steepest_lr=True)
        fig_path = OUTPUT_DIR / "lr_finder_plot.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot: {fig_path}")
    except Exception as e:
        print(f"[WARN] Skip plot: {e}")


if __name__ == "__main__":
    main()
