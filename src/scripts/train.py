#!/usr/bin/env python3
"""
本地训练脚本 - Vesuvius Challenge Surface Detection

- Model: SegResNetDS (Deep Supervision)
- Loss: AsymmetricUnifiedFocalLossIgnore (Asymmetric Focal CE + Focal Tversky)
- Input: 160³
- Data: ../data/npy_160
"""

import os

# 显存优化 - 必须在 import torch 之前设置
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from datetime import datetime
import json
import time

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))  # Add src/ to path
from core.models import build_model
from losses.asymmetric_unified_focal import AsymmetricUnifiedFocalLossIgnore
from data.dataset import VesuviusDataModule


# ==================== 硬编码配置 ====================
MODEL_NAME = "segresnetds"
MODEL_INPUT_SIZE = 160  # 160³ 输入
MAX_EPOCHS = 12
LEARNING_RATE = 5e-4  # 8卡大batch适当降低
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"
WARMUP_EPOCHS = 2  # 12 epoch 对应
ACCUMULATE_GRAD_BATCHES = 1
BATCH_SIZE = 8

# Early Stopping 配置
EARLY_STOP_PATIENCE = 5  # 12 epoch 对应
EARLY_STOP_MIN_DELTA = 0.001

# SegResNetDS 参数
INIT_FILTERS = 32
DS_DEPTH = 3  # Deep Supervision 层数
DS_WEIGHTS = [1.0, 0.5, 0.25]  # 各层权重

# AsymmetricUnifiedFocalLossIgnore 参数
AUF_WEIGHT = 0.5  # weight * focal_ce + (1-weight) * focal_tversky
AUF_GAMMA = 2.0  # background focal exponent
AUF_GAMMA_TVERSKY = 0.75  # foreground Tversky focal exponent
AUF_DELTA = 0.7  # larger -> higher recall (penalize FN more)

# 数据划分
VAL_RATIO = 0.2

# 断点续训
RESUME_CKPT = None  # 从头训练

# 本地数据目录
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = str(
    SCRIPT_DIR.parent.parent / "data" / "npy_160_nearest"
)  # 160³ nearest 数据

# 吞吐优化 (对齐 patch/train_patch.py)
NUM_WORKERS = 10
PREFETCH_FACTOR = 2
USE_CHANNELS_LAST_3D = True

# 单机 8 卡
NUM_DEVICES = 8
NUM_NODES = 1

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"

# Profiling（关闭）
ENABLE_PROFILING = False
PROFILE_TO_FILE = False  # 默认不落盘，直接控制台输出
PROFILE_WARMUP_STEPS = 5
PROFILE_STEPS = 200
PROFILE_LOG_EVERY = 20
PROFILE_DIR = "../logs/profile"
PROFILE_SYNC_CUDA = True
# ========================================================================


# ==================== Model ====================
class VesuviusModule(pl.LightningModule):
    """Lightning Module - SegResNetDS with AsymmetricUnifiedFocalLossIgnore"""

    def __init__(
        self, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = build_model(
            name=MODEL_NAME,
            in_channels=1,
            out_channels=2,
            init_filters=INIT_FILTERS,
        )
        if USE_CHANNELS_LAST_3D:
            self.model = self.model.to(memory_format=torch.channels_last_3d)

        self.loss_fn = AsymmetricUnifiedFocalLossIgnore(
            ignore_index=2,
            weight=AUF_WEIGHT,
            gamma=AUF_GAMMA,
            gamma_tversky=AUF_GAMMA_TVERSKY,
            delta=AUF_DELTA,
        )
        self.ds_weights = DS_WEIGHTS

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        outputs = self(images)

        # Deep Supervision: 多尺度输出
        if isinstance(outputs, list):
            total_loss = 0.0
            total_tversky = 0.0
            total_focal = 0.0
            for i, logits in enumerate(outputs):
                # 下采样labels到对应尺度
                if i > 0:
                    scale = 2**i
                    labels_scaled = (
                        torch.nn.functional.interpolate(
                            labels.float().unsqueeze(1)
                            if labels.dim() == 4
                            else labels.float(),
                            scale_factor=1 / scale,
                            mode="nearest",
                        )
                        .long()
                        .squeeze(1)
                        if labels.dim() == 4
                        else torch.nn.functional.interpolate(
                            labels.float(), scale_factor=1 / scale, mode="nearest"
                        ).long()
                    )
                else:
                    labels_scaled = labels

                loss_dict = self.loss_fn(logits, labels_scaled, return_dict=True)
                total_loss += self.ds_weights[i] * loss_dict["loss"]
                total_tversky += self.ds_weights[i] * loss_dict["tversky"]
                total_focal += self.ds_weights[i] * loss_dict["focal"]

            # 归一化
            weight_sum = sum(self.ds_weights[: len(outputs)])
            loss_val = total_loss / weight_sum
            tversky_val = total_tversky / weight_sum
            focal_val = total_focal / weight_sum
        else:
            loss_dict = self.loss_fn(outputs, labels, return_dict=True)
            loss_val = loss_dict["loss"]
            tversky_val = loss_dict["tversky"]
            focal_val = loss_dict["focal"]

        self.log(
            "train/loss",
            loss_val,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
            batch_size=batch_size,
        )
        self.log(
            "train/tversky_loss",
            tversky_val,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            "train/asy_focal_loss",
            focal_val,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        return loss_val

    def validation_step(self, batch, batch_idx):
        images, labels, frag_ids = batch
        batch_size = images.shape[0]

        logits = self(images)
        # 验证时只用全分辨率输出
        if isinstance(logits, list):
            logits = logits[0]

        loss_dict = self.loss_fn(logits, labels, return_dict=True)
        loss_val = loss_dict["loss"]

        preds = torch.softmax(logits, dim=1)[:, 1:2]
        mask = labels != 2

        preds_bin = (preds > 0.5).float()
        labels_bin = (labels == 1).float()

        intersection = (preds_bin * labels_bin * mask.float()).sum()
        union = ((preds_bin + labels_bin) * mask.float()).sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        self.log(
            "val/loss",
            loss_val,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        self.log(
            "val/dice_score",
            dice,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        return {"val_loss": loss_val, "val_dice": dice}

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        warmup_scheduler = LambdaLR(
            optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / WARMUP_EPOCHS)
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.hparams.max_epochs - WARMUP_EPOCHS),
            eta_min=5e-6,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[WARMUP_EPOCHS],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


# ==================== Profiling ====================
class StepProfiler(pl.Callback):
    """逐步 profiling（含数据等待/前向/反向/优化）"""

    def __init__(
        self,
        enabled: bool,
        to_file: bool,
        warmup_steps: int,
        max_steps: int,
        log_every: int,
        out_dir: str,
        sync_cuda: bool = True,
    ):
        self.enabled = enabled
        self.to_file = to_file
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.log_every = log_every
        self.out_dir = Path(out_dir)
        self.sync_cuda = sync_cuda

        self._fh = None
        self._last_batch_end = None
        self._batch_start = None
        self._forward_end = None
        self._backward_end = None
        self._opt_start = None
        self._opt_end = None
        self._seen = 0
        self._profiled = 0

    def _sync(self):
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer, pl_module):
        if not self.enabled:
            return
        if self.to_file:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = (
                self.out_dir
                / f"profile_rank0_{datetime.now().strftime('%m%d_%H%M%S')}.jsonl"
            )
            self._fh = open(path, "w", encoding="utf-8")
        self._last_batch_end = time.perf_counter()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.enabled:
            return
        self._sync()
        now = time.perf_counter()
        self._data_time = now - self._last_batch_end if self._last_batch_end else None
        self._batch_start = now

    def on_before_backward(self, trainer, pl_module, loss):
        if not self.enabled:
            return
        self._sync()
        self._forward_end = time.perf_counter()

    def on_after_backward(self, trainer, pl_module):
        if not self.enabled:
            return
        self._sync()
        self._backward_end = time.perf_counter()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.enabled:
            return
        self._sync()
        self._opt_start = time.perf_counter()

    def on_after_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.enabled:
            return
        self._sync()
        self._opt_end = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled:
            return
        self._sync()
        end = time.perf_counter()
        self._seen += 1

        in_warmup = self._seen <= self.warmup_steps
        if (not in_warmup) and (self._profiled < self.max_steps):
            batch_time = end - self._batch_start if self._batch_start else None
            fwd_time = (
                (self._forward_end - self._batch_start)
                if (self._forward_end and self._batch_start)
                else None
            )
            bwd_time = (
                (self._backward_end - self._forward_end)
                if (self._backward_end and self._forward_end)
                else None
            )
            opt_time = (
                (self._opt_end - self._opt_start)
                if (self._opt_end and self._opt_start)
                else None
            )
            did_opt = opt_time is not None

            mem_alloc = (
                torch.cuda.memory_allocated() / (1024**2)
                if torch.cuda.is_available()
                else None
            )
            mem_reserved = (
                torch.cuda.memory_reserved() / (1024**2)
                if torch.cuda.is_available()
                else None
            )

            aug_time = None
            if trainer.datamodule is not None:
                aug_time = getattr(trainer.datamodule, "_last_aug_time", None)
            data_loading = None
            if self._data_time is not None:
                if aug_time is None:
                    data_loading = self._data_time
                else:
                    data_loading = max(0.0, self._data_time - aug_time)

            record = {
                "epoch": trainer.current_epoch,
                "batch_idx": batch_idx,
                "global_step": trainer.global_step,
                "data_time_s": self._data_time,
                "data_loading_s": data_loading,
                "aug_time_s": aug_time,
                "h2d_time_s": getattr(trainer.datamodule, "_last_h2d_time", None)
                if trainer.datamodule is not None
                else None,
                "fwd_time_s": fwd_time,
                "bwd_time_s": bwd_time,
                "opt_time_s": opt_time,
                "batch_time_s": batch_time,
                "optimizer_step": did_opt,
                "mem_alloc_mb": mem_alloc,
                "mem_reserved_mb": mem_reserved,
            }
            if self._fh is not None:
                self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._fh.flush()

            self._profiled += 1
            if (
                trainer.is_global_zero
                and self.log_every > 0
                and (self._profiled == 1 or batch_idx % self.log_every == 0)
            ):
                wait_s = self._data_time if self._data_time is not None else -1.0
                h2d_s = record["h2d_time_s"]
                batch_s = batch_time if batch_time is not None else -1.0

                fwd_s = record["fwd_time_s"] if record["fwd_time_s"] is not None else -1.0
                bwd_s = record["bwd_time_s"] if record["bwd_time_s"] is not None else -1.0
                opt_s = record["opt_time_s"] if record["opt_time_s"] is not None else -1.0

                other_s = -1.0
                if batch_time is not None and fwd_time is not None and bwd_time is not None:
                    other_s = batch_time - fwd_time - bwd_time - (opt_time or 0.0)

                total_s = 0.0
                if wait_s is not None and wait_s > 0:
                    total_s += wait_s
                if batch_s is not None and batch_s > 0:
                    total_s += batch_s
                step_per_s = (1.0 / total_s) if total_s > 0 else -1.0

                mem = ""
                if mem_alloc is not None and mem_reserved is not None:
                    mem = f" mem={mem_alloc:.0f}/{mem_reserved:.0f}MB"

                h2d_str = "-"
                if h2d_s is not None:
                    h2d_str = f"{h2d_s:.3f}s"

                opt_str = "-" if opt_time is None else f"{opt_time:.3f}s"
                other_str = "-" if other_s < 0 else f"{other_s:.3f}s"
                print(
                    f"[profile] step={batch_idx} wait={wait_s:.3f}s h2d={h2d_str} "
                    f"fwd={fwd_s:.3f}s bwd={bwd_s:.3f}s opt={opt_str} other={other_str} "
                    f"batch={batch_s:.3f}s step/s={step_per_s:.2f}{mem}"
                )

        if self._seen == self.warmup_steps:
            self._start_time = end

        self._last_batch_end = end
        self._forward_end = None
        self._backward_end = None
        self._opt_start = None
        self._opt_end = None

    def on_fit_end(self, trainer, pl_module):
        if self._fh:
            self._fh.close()
            self._fh = None


# ==================== Main ====================
def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = local_rank == 0

    if not Path(DATA_DIR).exists():
        print(f"Data directory not found: {DATA_DIR}")
        print(
            f"Run preprocessing first: python -m data.preprocess --size {MODEL_INPUT_SIZE}"
        )
        return

    dm = VesuviusDataModule(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        val_ratio=VAL_RATIO,
        profile_timing=ENABLE_PROFILING,
        profile_sync_cuda=PROFILE_SYNC_CUDA,
        use_channels_last_3d=USE_CHANNELS_LAST_3D,
    )
    dm.setup()

    model = VesuviusModule(
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS
    )

    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = (
        f"segresnetds_f{INIT_FILTERS}_{MODEL_INPUT_SIZE}"
        f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}_{timestamp}"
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
    profile_cb = StepProfiler(
        enabled=ENABLE_PROFILING and is_rank0,
        to_file=PROFILE_TO_FILE,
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
            "loss": f"AsyUFLIgnore(w={AUF_WEIGHT}, γ={AUF_GAMMA}, γ_t={AUF_GAMMA_TVERSKY}, δ={AUF_DELTA})",
            "init_filters": INIT_FILTERS,
            "ds_depth": DS_DEPTH,
            "ds_weights": DS_WEIGHTS,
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
            find_unused_parameters=False,
            static_graph=True,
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
        f"Loss:        AsyUFLIgnore(w={AUF_WEIGHT}, γ={AUF_GAMMA}, γ_t={AUF_GAMMA_TVERSKY}, δ={AUF_DELTA})"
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
