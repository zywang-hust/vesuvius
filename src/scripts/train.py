#!/usr/bin/env python3
"""
本地训练脚本 - Vesuvius Challenge Surface Detection

- Model: SegResNetDS (Deep Supervision)
- Loss: DiceFocalLoss (Dice + Focal)
- Input: 160³
- Data: ../data/npy_160
"""

import os

# 显存优化 - 必须在 import torch 之前设置
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from datetime import datetime
from pathlib import Path
import sys

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy

sys.path.insert(0, str(Path(__file__).parent.parent))  # Add src/ to path
from core.models import build_model
from core.lightning_module import VesuviusSegmentationModule
from core.callbacks import StepProfiler
from data.augmentations import get_train_transforms, get_val_transforms
from losses.dice_focal import DiceFocalLoss
from data.dataset import VesuviusDataModule


# ==================== 硬编码配置 ====================
MODEL_NAME = "segresnetds"
MODEL_INPUT_SIZE = 160  # 160³ 输入
MAX_EPOCHS = 200
LEARNING_RATE = 5e-4  # 8卡大batch适当降低
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"
WARMUP_EPOCHS = 10  # 5% warmup
ACCUMULATE_GRAD_BATCHES = 1
BATCH_SIZE = 12

# Early Stopping 配置
EARLY_STOP_PATIENCE = 20  # 12 epoch 对应
EARLY_STOP_MIN_DELTA = 0.001

# SegResNetDS 参数
INIT_FILTERS = 32
DS_DEPTH = 3  # Deep Supervision 层数
DS_WEIGHTS = [1.0, 0.5, 0.25]  # 各层权重

# DiceFocalLoss 参数
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75  # 前景权重
LABEL_SMOOTHING = 0.0  # 关闭 label smoothing
IGNORE_LABEL = 2

# 数据划分
VAL_RATIO = 0.2
# K-Fold 交叉验证 (0~4, 设 None 则走 VAL_RATIO 模式)
FOLD = 0
KFOLD_FILE = str(Path(__file__).parent.parent.parent / "data" / "kfold_splits.json")

# 断点续训
RESUME_CKPT = None  # 从头训练

# 本地数据目录
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = str(
    SCRIPT_DIR.parent.parent / "data" / "npy_160_nearest"
)  # 160³ nearest 数据
NUM_WORKERS = 2

# 单机 8 卡
NUM_DEVICES = 8
NUM_NODES = 1

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"

# Profiling（关闭）
ENABLE_PROFILING = False
PROFILE_WARMUP_STEPS = 5
PROFILE_STEPS = 50
PROFILE_LOG_EVERY = 10
PROFILE_DIR = "../logs/profile"
PROFILE_SYNC_CUDA = True
# ========================================================================


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = local_rank == 0

    if not Path(DATA_DIR).exists():
        print(f"Data directory not found: {DATA_DIR}")
        print(
            f"Run preprocessing first: python -m data.preprocess --size {MODEL_INPUT_SIZE}"
        )
        return

    # DataModule (使用统一增强配置)
    dm = VesuviusDataModule(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
        kfold_file=KFOLD_FILE if FOLD is not None else None,
        fold=FOLD,
        profile_timing=ENABLE_PROFILING,
        profile_sync_cuda=PROFILE_SYNC_CUDA,
    )
    # 覆盖增强配置 (使用统一的 augmentations.py)
    dm.train_transforms = get_train_transforms(mode='full')
    dm.val_transforms = get_val_transforms()
    dm.setup()

    # Model
    model_net = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        init_filters=INIT_FILTERS,
    )

    loss_fn = DiceFocalLoss(
        ignore_index=IGNORE_LABEL,
        gamma=FOCAL_GAMMA,
        alpha=FOCAL_ALPHA,
        label_smoothing=LABEL_SMOOTHING,
    )

    # Lightning Module (统一)
    model = VesuviusSegmentationModule(
        model=model_net,
        loss_fn=loss_fn,
        ds_weights=DS_WEIGHTS,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_epochs=MAX_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        eta_min=1e-5,
        ignore_label=IGNORE_LABEL,
    )

    timestamp = datetime.now().strftime("%m%d_%H%M")
    fold_tag = f"_fold{FOLD}" if FOLD is not None else ""
    run_name = (
        f"segresnetds_f{INIT_FILTERS}_{MODEL_INPUT_SIZE}"
        f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}{fold_tag}_{timestamp}"
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"../logs/{run_name}/checkpoints",
        filename="epoch_{epoch:03d}_dice_{val/dice_score:.4f}",
        monitor="val/dice_score",
        mode="max",
        save_top_k=3,
        save_last=True,
        auto_insert_metric_name=False,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    early_stop = EarlyStopping(
        monitor="val/dice_score",
        mode="max",
        patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_MIN_DELTA,
        verbose=True,
    )

    callbacks = [checkpoint_callback, early_stop]
    if is_rank0:
        callbacks.append(lr_monitor)

    # 使用统一的 StepProfiler
    profile_cb = StepProfiler(
        enabled=ENABLE_PROFILING and is_rank0,
        mode='file',
        warmup_steps=PROFILE_WARMUP_STEPS,
        max_steps=PROFILE_STEPS,
        log_every=PROFILE_LOG_EVERY,
        out_dir=PROFILE_DIR,
        sync_cuda=PROFILE_SYNC_CUDA,
    )
    callbacks.append(profile_cb)

    wandb_logger = None
    if is_rank0:
        wandb_logger = WandbLogger(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            name=run_name,
            save_dir="../logs",
            offline=False,
        )

    hparams = {
        "model": "SegResNetDS",
        "input_size": MODEL_INPUT_SIZE,
        "batch_size": BATCH_SIZE,
        "accumulate": ACCUMULATE_GRAD_BATCHES,
        "effective_batch": BATCH_SIZE * ACCUMULATE_GRAD_BATCHES,
        "lr": LEARNING_RATE,
        "precision": PRECISION,
        "loss": f"DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA}, ls={LABEL_SMOOTHING})",
        "init_filters": INIT_FILTERS,
        "ds_depth": DS_DEPTH,
        "ds_weights": DS_WEIGHTS,
        "label_smoothing": LABEL_SMOOTHING,
    }
    if is_rank0 and wandb_logger is not None:
        wandb_logger.log_hyperparams(hparams)

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu",
        devices=NUM_DEVICES,
        num_nodes=NUM_NODES,
        strategy="auto"
        if NUM_DEVICES == 1
        else DDPStrategy(
            find_unused_parameters=False,  # SegResNetDS 所有参数都参与梯度
            static_graph=True,  # 静态计算图优化性能
            gradient_as_bucket_view=True,
        ),
        precision=PRECISION,
        accumulate_grad_batches=ACCUMULATE_GRAD_BATCHES,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        gradient_clip_algorithm="norm",
        callbacks=callbacks,
        logger=wandb_logger if is_rank0 else False,
        log_every_n_steps=10,
        val_check_interval=1.0,
        benchmark=True,
    )

    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("\n" + "=" * 60)
    print(f"Local Training - SegResNetDS {MODEL_INPUT_SIZE}³")
    print("=" * 60)
    print(f"Model:       {MODEL_NAME}")
    print(f"Filters:     {INIT_FILTERS}")
    print(f"DS Depth:    {DS_DEPTH}")
    print(f"Input:       {MODEL_INPUT_SIZE}³")
    print(f"Batch:       {BATCH_SIZE}")
    print(f"Accumulate:  {ACCUMULATE_GRAD_BATCHES}")
    print(f"Devices:     {NUM_DEVICES} (nodes={NUM_NODES})")
    print(f"Effective:   {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES}")
    print(
        f"Loss:        DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA}, ls={LABEL_SMOOTHING})"
    )
    print(f"Data:        {DATA_DIR}")
    print("=" * 60 + "\n")

    print(f"Train: {len(dm.train_dataset)}, Val: {len(dm.val_dataset)}")

    # 断点续训
    ckpt_path = RESUME_CKPT if (RESUME_CKPT and os.path.exists(RESUME_CKPT)) else None
    if ckpt_path:
        print(f"\nResuming from: {ckpt_path}")
    else:
        print("\nStarting fresh training")

    trainer.fit(model, dm, ckpt_path=ckpt_path)

    print("\nTraining completed!")
    print(f"Checkpoints: ../logs/{run_name}/checkpoints/")


if __name__ == "__main__":
    main()
