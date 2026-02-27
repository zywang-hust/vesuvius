#!/usr/bin/env python3
"""
Patch-based 训练脚本 - nnUNet 风格 (多卡 DDP 支持)

核心特点:
1. 原始分辨率 (320³/256³/384³) 上训练，不降采样
2. 有放回随机采样 patch (infinite mode)
3. 33% 前景过采样 (foreground oversampling)
4. 67% 从已标注区域采样 (避开 ignore=2)
5. 每 epoch 固定迭代次数
6. 损失函数和增强与现有配置一致
7. 支持多卡 DDP，也可退化到单卡
8. 支持 5-Fold 交叉验证（顺序训练所有 fold）
"""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["WANDB_API_KEY"] = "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"

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.models import build_model
from core.lightning_module import VesuviusSegmentationModule
from core.callbacks import StepProfiler
from data.augmentations import get_train_transforms, get_val_transforms
from losses.dice_focal import DiceFocalLoss
from data.patch_datamodule import PatchDataModule


# ==================== 硬编码配置 ====================
# 数据
DATA_DIR = "../../data/npy_fullres"
CLASS_LOCATIONS_FILE = "class_locations.pkl"

# Patch 采样
PATCH_SIZE = (160, 160, 160)
OVERSAMPLE_FOREGROUND_PERCENT = 0.33  # nnUNet 默认
IGNORE_LABEL = 2

# 训练 (对齐原版 train.py)
ITERATIONS_PER_EPOCH = 200 # 每 epoch 的迭代次数 (每个 GPU)
NUM_EPOCHS = 200
BATCH_SIZE = 6
ACCUMULATE_GRAD_BATCHES = 4  # effective batch = 6 * 4 * 4 = 96
LEARNING_RATE = 5e-4  # 160³ 训练，降低学习率
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 10
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"

# 吞吐优化
USE_CHANNELS_LAST_3D = True

# Early Stopping (对齐原版)
EARLY_STOP_PATIENCE = 40
EARLY_STOP_MIN_DELTA = 0.001

# 模型 (TransUNet + SEResNeXt101)
MODEL_NAME = "transunet_seresnext101"
DS_WEIGHTS = [1.0]

# TransUNet + SEResNeXt101 (无 deep supervision)
TRANSUNET_ENCODER_DEPTH = 5
TRANSUNET_NUM_VIT_LAYERS = 8
TRANSUNET_NUM_HEADS = 8
TRANSUNET_NUM_QUERIES = 100
TRANSUNET_EMBED_DIM = 384
TRANSUNET_MLP_DIM = 768
TRANSUNET_DROPOUT_RATE = 0.1
TRANSUNET_DECODER_FILTERS = (256, 128, 64, 32, 16)

# Loss (对齐原版)
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
LABEL_SMOOTHING = 0.0

# 验证
VAL_RATIO = 0.1
VAL_PATCHES = 200  # 验证时采样的 patch 数（固定种子）
VAL_BATCH_SIZE = 8  # 验证时的 batch size
VAL_SEED = 42  # 验证时的随机种子（固定以保证指标可比）

# K-Fold 交叉验证
# 列表: 顺序训练所有 fold, 如 [0,1,2,3,4]
# 设 None 则走 VAL_RATIO 模式
FOLDS = [0]
KFOLD_FILE = str(Path(__file__).parent.parent.parent / "data" / "kfold_splits.json")

# DataLoader
NUM_WORKERS = 10  # DDP 环境下增加并发
PREFETCH_FACTOR = 2

# Profiling (控制台输出)
ENABLE_PROFILING = True
PROFILE_LOG_EVERY = 20

# 多卡配置 (设为 1 则退化到单卡)
NUM_DEVICES = 4
NUM_NODES = 1

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
# ========================================================================


def train_fold(fold):
    """训练单个 fold"""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = local_rank == 0

    script_dir = Path(__file__).parent
    data_dir = script_dir / DATA_DIR

    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        print("Run preprocess_fullres.py first!")
        return

    # DataModule
    use_kfold = fold is not None
    dm = PatchDataModule(
        data_dir=str(data_dir),
        class_locations_file=CLASS_LOCATIONS_FILE,
        patch_size=PATCH_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
        kfold_file=KFOLD_FILE if use_kfold else None,
        fold=fold,
        num_patches_per_epoch=ITERATIONS_PER_EPOCH,
        val_patches=VAL_PATCHES,
        val_batch_size=VAL_BATCH_SIZE,
        val_seed=VAL_SEED,
        oversample_foreground_percent=OVERSAMPLE_FOREGROUND_PERCENT,
        prefetch_factor=PREFETCH_FACTOR,
        use_channels_last_3d=USE_CHANNELS_LAST_3D,
        train_transforms=get_train_transforms(mode='patch'),
        val_transforms=get_val_transforms(),
    )
    dm.setup()

    # Model
    model_net = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        transunet_input_shape=PATCH_SIZE,
        transunet_encoder_name="seresnext101",
        transunet_encoder_depth=TRANSUNET_ENCODER_DEPTH,
        transunet_num_vit_layers=TRANSUNET_NUM_VIT_LAYERS,
        transunet_num_heads=TRANSUNET_NUM_HEADS,
        transunet_num_queries=TRANSUNET_NUM_QUERIES,
        transunet_embed_dim=TRANSUNET_EMBED_DIM,
        transunet_mlp_dim=TRANSUNET_MLP_DIM,
        transunet_dropout_rate=TRANSUNET_DROPOUT_RATE,
        transunet_decoder_filters=TRANSUNET_DECODER_FILTERS,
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
        max_epochs=NUM_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        eta_min=5e-6,
        ignore_label=IGNORE_LABEL,
    )

    timestamp = datetime.now().strftime("%m%d_%H%M")
    fold_tag = f"_fold{fold}" if fold is not None else ""
    run_name = (
        f"{MODEL_NAME}_patch{PATCH_SIZE[0]}"
        f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}{fold_tag}_{timestamp}"
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"../../../logs/{run_name}/checkpoints",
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
    callbacks.append(
        StepProfiler(
            enabled=ENABLE_PROFILING and is_rank0,
            mode='console',
            log_every=PROFILE_LOG_EVERY,
        )
    )

    wandb_logger = None
    if is_rank0:
        wandb_logger = WandbLogger(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            name=run_name,
            save_dir="../../../logs",
            offline=False,
        )

    hparams = {
        "model": MODEL_NAME,
        "patch_size": PATCH_SIZE,
        "ds_weights": DS_WEIGHTS,
        "batch_size": BATCH_SIZE,
        "accumulate": ACCUMULATE_GRAD_BATCHES,
        "effective_batch": BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES,
        "lr": LEARNING_RATE,
        "precision": PRECISION,
        "loss": f"DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})",
        "iterations_per_epoch": ITERATIONS_PER_EPOCH,
        "oversample_foreground": OVERSAMPLE_FOREGROUND_PERCENT,
        "num_devices": NUM_DEVICES,
        "fold": fold,
        "transunet_encoder": "seresnext101",
        "transunet_encoder_depth": TRANSUNET_ENCODER_DEPTH,
        "transunet_num_vit_layers": TRANSUNET_NUM_VIT_LAYERS,
        "transunet_num_heads": TRANSUNET_NUM_HEADS,
        "transunet_num_queries": TRANSUNET_NUM_QUERIES,
        "transunet_embed_dim": TRANSUNET_EMBED_DIM,
        "transunet_mlp_dim": TRANSUNET_MLP_DIM,
        "transunet_dropout_rate": TRANSUNET_DROPOUT_RATE,
        "transunet_decoder_filters": TRANSUNET_DECODER_FILTERS,
        "deep_supervision": False,
    }
    if is_rank0 and wandb_logger is not None:
        wandb_logger.log_hyperparams(hparams)

    torch.set_float32_matmul_precision("medium")

    # 根据设备数选择策略
    if NUM_DEVICES > 1:
        strategy = DDPStrategy(
            find_unused_parameters=True,
            static_graph=False,
            gradient_as_bucket_view=True,
        )
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator="gpu",
        devices=NUM_DEVICES,
        num_nodes=NUM_NODES,
        strategy=strategy,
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



    print("\n" + "=" * 60)
    print(f"Patch-based Training - {MODEL_NAME} (DDP)")
    if fold is not None:
        print(f"  Fold {fold}")
    print("=" * 60)
    print(f"Patch Size:       {PATCH_SIZE}")
    print(f"Train Batch:      {BATCH_SIZE}")
    print(f"Accumulate:       {ACCUMULATE_GRAD_BATCHES}")
    print(f"Devices:          {NUM_DEVICES} (nodes={NUM_NODES})")
    print(f"Effective Batch:  {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES}")
    print(f"Patches/Epoch:    {ITERATIONS_PER_EPOCH * BATCH_SIZE} (per GPU)")
    print(f"Oversample FG:    {OVERSAMPLE_FOREGROUND_PERCENT * 100:.0f}%")
    print("-" * 60)
    print(f"Val Patches:      {VAL_PATCHES} (fixed seed={VAL_SEED})")
    print(f"Val Batch:        {VAL_BATCH_SIZE}")
    print("-" * 60)
    print("Model:            TransUNet + SEResNeXt101 (no deep supervision)")
    print(
        "TransUNet:        "
        f"depth={TRANSUNET_ENCODER_DEPTH}, vit={TRANSUNET_NUM_VIT_LAYERS}, "
        f"heads={TRANSUNET_NUM_HEADS}, embed={TRANSUNET_EMBED_DIM}, "
        f"mlp={TRANSUNET_MLP_DIM}, queries={TRANSUNET_NUM_QUERIES}, "
        f"dropout={TRANSUNET_DROPOUT_RATE}"
    )
    print(f"Loss:             DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})")
    print(f"Data:             {data_dir}")
    print("=" * 60 + "\n")

    trainer.fit(model, dm)

    print(f"\nFold {fold} training completed!")
    print(f"Checkpoints: ../../../logs/{run_name}/checkpoints/")


def main():
    # 子进程模式：训练指定 fold
    fold_env = os.environ.get("_VESUVIUS_FOLD")
    if fold_env is not None:
        train_fold(int(fold_env))
        return

    # 无 fold：走原来的 VAL_RATIO 模式
    if FOLDS is None:
        train_fold(None)
        return

    # 多 fold：顺序启动子进程
    n_folds = len(FOLDS)
    for i, fold in enumerate(FOLDS):
        print("\n" + "#" * 60)
        print(f"#  K-Fold Training: Fold {fold} ({i+1}/{n_folds})")
        print("#" * 60 + "\n")

        env = os.environ.copy()
        env["_VESUVIUS_FOLD"] = str(fold)
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            env=env,
        )
        if result.returncode != 0:
            print(f"\nFold {fold} failed (return code {result.returncode}), stopping.")
            sys.exit(result.returncode)

    print("\n" + "#" * 60)
    print(f"#  All {n_folds} folds completed!")
    print("#" * 60)


if __name__ == "__main__":
    main()
