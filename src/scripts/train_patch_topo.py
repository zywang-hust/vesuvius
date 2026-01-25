#!/usr/bin/env python3
"""
Patch-based topology fine-tuning script (Betti-matching loss).

Goal:
  Start from an already-good patch checkpoint and add a topology-aware term
  (Betti matching loss) to reduce topological errors.

Why a separate script?
  Keep the original `train_patch.py` unchanged as a baseline, and make topo
  tuning explicitly opt-in with clearly hardcoded knobs.

Run:
  conda activate ven
  python src/scripts/train_patch_topo.py
"""

from __future__ import annotations

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Avoid CPU oversubscription in 8×DDP (BLAS/NumPy threads fighting matcher threads).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Betti-matching internal parallelism knobs (do not change math, only scheduling).
os.environ.setdefault("BETTI_MATCHING_PARALLEL_DIM1", "1")
os.environ.setdefault("BETTI_MATCHING_DIM1_FORCE_ASYNC", "1")

import sys
from datetime import datetime
import glob
from pathlib import Path
from typing import List

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from monai.networks.nets import SegResNetDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.lightning_module import VesuviusSegmentationModule
from core.callbacks import StepProfiler
from data.augmentations import get_train_transforms, get_val_transforms
from data.patch_datamodule import PatchDataModule
from losses.betti_matching_loss import BettiMatchingLoss
from losses.dice_focal import DiceFocalLoss


# ==================== Hardcoded config (topo fine-tune) ====================
# Data
DATA_DIR = "../../data/npy_fullres"
CLASS_LOCATIONS_FILE = "class_locations.pkl"

# Patch sampling
PATCH_SIZE = (160, 160, 160)
OVERSAMPLE_FOREGROUND_PERCENT = 0.33
IGNORE_LABEL = 2

# Training schedule (fine-tune)
# Full-res topo loss is extremely expensive. Keep iterations modest by default.
ITERATIONS_PER_EPOCH = 50  # per GPU
NUM_EPOCHS = 10  # 50 steps/epoch * 10 epochs = 500 steps per GPU
BATCH_SIZE = 12
ACCUMULATE_GRAD_BATCHES = 1
LEARNING_RATE = 1e-4  # full-topo fine-tune is sensitive; keep conservative
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 1
GRADIENT_CLIP_VAL = 1.0
PRECISION = "16-mixed"

# Throughput
USE_CHANNELS_LAST_3D = True

# Early stopping
ENABLE_EARLY_STOP = False  # keep 500-step schedule deterministic
EARLY_STOP_PATIENCE = 50
EARLY_STOP_MIN_DELTA = 0.001

# Model (SegResNetDS)
INIT_FILTERS = 32
DS_DEPTH = 3
DS_WEIGHTS = [1.0, 0.5, 0.25]

# Base loss (same as baseline)
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75
LABEL_SMOOTHING = 0.0

# Topological loss (Betti matching) - FULL RES ONLY (no downsample)
#
# User constraint (hard):
#   - 8×DDP, per-GPU bs=12
#   - topo computed EVERY step
#   - FULL batch coverage (max_samples == BATCH_SIZE)
#   - downsample=1 (no downsample)
#
# Therefore the only acceptable optimizations are scheduling/CPU ones
# (pinning/threads/async), not changing resolution or splitting.
#
# Weight note:
# Topo loss has *spiky* gradients (sparse but very large at birth/death coords).
# A real-batch gradient probe (160^3, bs=12, epoch_183 ckpt) suggests
# `TOPO_WEIGHT ≈ 1e-3` makes topo-grad L2 roughly comparable to DS seg-grad.
TOPO_WEIGHT = 1e-3  # set to 0.0 to disable topo term
TOPO_WEIGHT_WARMUP_STEPS = 100  # ramp topo weight to avoid shock updates
TOPO_DOWNSAMPLE = 1  # MUST remain 1 for full-res equivalence
TOPO_MAX_SAMPLES = BATCH_SIZE  # MUST cover the full per-rank batch
TOPO_RANDOMIZE_SAMPLES = False  # irrelevant when max_samples == batch_size
TOPO_EVERY_N_STEPS = 1  # MUST be 1 (compute every step)
TOPO_CROSS_BLOCK_SIZE = None  # set 80 to log cross-block ratios (extra CPU work)
TOPO_INCLUDE_UNMATCHED_INPUT1 = False  # faster; enable if you need stronger penalty

# Validation
VAL_RATIO = 0.1
VAL_PATCHES = 200
VAL_BATCH_SIZE = 8
VAL_SEED = 42

# DataLoader
NUM_WORKERS = 4  # topo loss consumes CPU; avoid extreme worker counts
PREFETCH_FACTOR = 2

# Profiling
ENABLE_PROFILING = True
PROFILE_LOG_EVERY = 20

# Multi-GPU
NUM_DEVICES = 8
NUM_NODES = 1

# Load weights
REPO_ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_CKPT = str(REPO_ROOT / "epoch_183_dice_0.5794.ckpt")
LOAD_WEIGHTS_ONLY = True  # True: load model weights only, restart optimizer/scheduler.

# WandB
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
# ============================================================================


def _expand_cpu_list(cpulist: str) -> List[int]:
    cpus: List[int] = []
    for part in cpulist.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(list(range(int(a), int(b) + 1)))
        else:
            cpus.append(int(part))
    # unique + sorted
    return sorted(set(cpus))


def _pin_process_to_numa_cpus(local_rank: int, world_size: int) -> None:
    """
    Optional (equivalent) performance optimization: pin each DDP rank to a disjoint CPU set.

    Enable with:
      BM_PIN_CPU=1
      BM_NUMA_MEM=1   (optional)

    Notes:
      - This does NOT change the topo loss math, only OS scheduling / memory locality.
      - In 8×DDP, it reduces cross-socket contention for betti-matching threads.
    """
    if os.environ.get("BM_PIN_CPU", "0") not in {"1", "true", "True"}:
        return
    if world_size <= 1:
        return

    node_paths = sorted(glob.glob("/sys/devices/system/node/node*/cpulist"))
    if not node_paths:
        return

    nodes: List[List[int]] = []
    for p in node_paths:
        try:
            with open(p, "r") as f:
                nodes.append(_expand_cpu_list(f.read()))
        except Exception:
            continue
    nodes = [n for n in nodes if n]
    if not nodes:
        return

    mode = os.environ.get("BM_PIN_CPU_MODE", "paired").strip().lower()
    if mode not in {"paired", "all", "physical"}:
        mode = "paired"

    # Split ranks across NUMA nodes (single-machine multi-GPU).
    num_nodes = len(nodes)
    ranks_per_node = (world_size + num_nodes - 1) // num_nodes
    node_id = min(num_nodes - 1, local_rank // ranks_per_node)
    idx_in_node = local_rank - node_id * ranks_per_node

    node_cpus = nodes[node_id]
    if mode == "physical" and len(node_cpus) >= 2:
        node_cpus = node_cpus[: len(node_cpus) // 2]

    cpus_per_rank_override = os.environ.get("BM_PIN_CPU_CPUS_PER_RANK", "").strip()
    cpus_per_rank_override_i = None
    if cpus_per_rank_override:
        try:
            cpus_per_rank_override_i = max(1, int(cpus_per_rank_override))
        except Exception:
            cpus_per_rank_override_i = None

    if mode == "paired":
        if len(node_cpus) % 2 == 0:
            half = len(node_cpus) // 2
            t0 = node_cpus[:half]
            t1 = node_cpus[half:]
            pairs = list(zip(t0, t1)) if len(t0) == len(t1) else [(c,) for c in node_cpus]
        else:
            pairs = [(c,) for c in node_cpus]

        pairs_per_rank = max(1, len(pairs) // ranks_per_node)
        if cpus_per_rank_override_i is not None:
            pairs_per_rank = min(len(pairs), max(1, cpus_per_rank_override_i // 2))
        start = idx_in_node * pairs_per_rank
        end = min(len(pairs), start + pairs_per_rank)
        chosen_pairs = pairs[start:end] if start < end else pairs
        cpu_set = sorted({c for pair in chosen_pairs for c in pair})
    else:
        cpus_per_rank = max(1, len(node_cpus) // ranks_per_node)
        if cpus_per_rank_override_i is not None:
            cpus_per_rank = min(len(node_cpus), cpus_per_rank_override_i)
        start = idx_in_node * cpus_per_rank
        end = min(len(node_cpus), start + cpus_per_rank)
        cpu_set = node_cpus[start:end] if start < end else node_cpus

    try:
        os.sched_setaffinity(0, set(cpu_set))
    except Exception:
        return

    if os.environ.get("BM_NUMA_MEM", "0") in {"1", "true", "True"}:
        try:
            import ctypes

            libnuma = ctypes.CDLL("libnuma.so.1")
            libnuma.numa_available.restype = ctypes.c_int
            if libnuma.numa_available() != -1:
                libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
                libnuma.numa_set_preferred(ctypes.c_int(node_id))
                libnuma.numa_run_on_node.argtypes = [ctypes.c_int]
                libnuma.numa_run_on_node(ctypes.c_int(node_id))
        except Exception:
            pass


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_rank0 = local_rank == 0

    # Prevent PyTorch CPU threading from interfering with betti-matching threads.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    # Pin CPU (optional; enable with BM_PIN_CPU=1).
    _pin_process_to_numa_cpus(local_rank=local_rank, world_size=NUM_DEVICES)

    # Matcher batch parallelism (per-rank). Keep it explicit.
    os.environ.setdefault("BETTI_MATCHING_BATCH_WORKERS", str(BATCH_SIZE))

    script_dir = Path(__file__).parent
    data_dir = script_dir / DATA_DIR

    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        print("Run preprocess_fullres.py first!")
        return

    dm = PatchDataModule(
        data_dir=str(data_dir),
        class_locations_file=CLASS_LOCATIONS_FILE,
        patch_size=PATCH_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        val_ratio=VAL_RATIO,
        num_patches_per_epoch=ITERATIONS_PER_EPOCH,
        val_patches=VAL_PATCHES,
        val_batch_size=VAL_BATCH_SIZE,
        val_seed=VAL_SEED,
        oversample_foreground_percent=OVERSAMPLE_FOREGROUND_PERCENT,
        prefetch_factor=PREFETCH_FACTOR,
        use_channels_last_3d=USE_CHANNELS_LAST_3D,
        train_transforms=get_train_transforms(mode="patch"),
        val_transforms=get_val_transforms(),
    )
    dm.setup()

    model_net = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=INIT_FILTERS,
        dsdepth=DS_DEPTH,
    )
    if USE_CHANNELS_LAST_3D:
        model_net = model_net.to(memory_format=torch.channels_last_3d)

    loss_fn = DiceFocalLoss(
        ignore_index=IGNORE_LABEL,
        gamma=FOCAL_GAMMA,
        alpha=FOCAL_ALPHA,
        label_smoothing=LABEL_SMOOTHING,
    )

    topo_loss_fn = None
    if TOPO_WEIGHT > 0:
        topo_loss_fn = BettiMatchingLoss(
            ignore_index=IGNORE_LABEL,
            foreground_label=1,
            use_background=True,
            include_input1_unmatched_pairs=TOPO_INCLUDE_UNMATCHED_INPUT1,
            include_input2_unmatched_pairs=False,
            lambda_matched=2.0,
            lambda_unmatched_input1=1.0,
            downsample=TOPO_DOWNSAMPLE,
            max_samples=TOPO_MAX_SAMPLES,
            randomize_samples=TOPO_RANDOMIZE_SAMPLES,
            reduction="mean",
        )

    model = VesuviusSegmentationModule(
        model=model_net,
        loss_fn=loss_fn,
        ds_weights=DS_WEIGHTS,
        topo_loss_fn=topo_loss_fn,
        topo_weight=TOPO_WEIGHT,
        topo_warmup_steps=TOPO_WEIGHT_WARMUP_STEPS,
        topo_every_n_steps=TOPO_EVERY_N_STEPS,
        topo_cross_block_size=TOPO_CROSS_BLOCK_SIZE if TOPO_WEIGHT > 0 else None,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_epochs=NUM_EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        eta_min=1e-5,
        ignore_label=IGNORE_LABEL,
    )

    # Load pretrained weights
    ckpt_path_for_trainer = None
    if PRETRAINED_CKPT and os.path.exists(PRETRAINED_CKPT):
        if LOAD_WEIGHTS_ONLY:
            ckpt = torch.load(PRETRAINED_CKPT, map_location="cpu")
            model.load_state_dict(ckpt["state_dict"], strict=True)
            if is_rank0:
                print(f"Loaded weights from: {PRETRAINED_CKPT}")
        else:
            ckpt_path_for_trainer = PRETRAINED_CKPT
            if is_rank0:
                print(f"Resuming full state from: {PRETRAINED_CKPT}")
    else:
        if is_rank0:
            print(f"Pretrained checkpoint not found: {PRETRAINED_CKPT}")
            print("Training from scratch (topo loss will still apply).")

    timestamp = datetime.now().strftime("%m%d_%H%M")
    eff_bs = BATCH_SIZE * ACCUMULATE_GRAD_BATCHES * NUM_DEVICES * NUM_NODES
    topo_tag = (
        f"topo_fullres_ds{TOPO_DOWNSAMPLE}"
        f"_b{BATCH_SIZE}x{ACCUMULATE_GRAD_BATCHES}x{NUM_DEVICES}"
        f"_w{TOPO_WEIGHT:g}_wu{TOPO_WEIGHT_WARMUP_STEPS}"
        f"_unm{int(TOPO_INCLUDE_UNMATCHED_INPUT1)}"
    )
    run_name = (
        f"segresnetds_patch{PATCH_SIZE[0]}_finetune_{topo_tag}"
        f"_lr{LEARNING_RATE:g}_steps{ITERATIONS_PER_EPOCH*NUM_EPOCHS}_{timestamp}"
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

    callbacks = [checkpoint_callback]
    if ENABLE_EARLY_STOP:
        callbacks.append(
            EarlyStopping(
                monitor="val/dice_score",
                mode="max",
                patience=EARLY_STOP_PATIENCE,
                min_delta=EARLY_STOP_MIN_DELTA,
                verbose=True,
            )
        )
    if is_rank0:
        callbacks.append(lr_monitor)
    callbacks.append(
        StepProfiler(
            enabled=ENABLE_PROFILING and is_rank0,
            mode="console",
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
        wandb_logger.log_hyperparams(
            {
                "script": "train_patch_topo.py",
                "ckpt": str(PRETRAINED_CKPT),
                "load_weights_only": LOAD_WEIGHTS_ONLY,
                "data_dir": str(data_dir),
                "patch_size": PATCH_SIZE,
                "batch_size_per_gpu": BATCH_SIZE,
                "devices": NUM_DEVICES,
                "nodes": NUM_NODES,
                "effective_batch": eff_bs,
                "accumulate_grad_batches": ACCUMULATE_GRAD_BATCHES,
                "iterations_per_epoch": ITERATIONS_PER_EPOCH,
                "epochs": NUM_EPOCHS,
                "total_steps_per_gpu": ITERATIONS_PER_EPOCH * NUM_EPOCHS,
                "precision": PRECISION,
                "lr": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "warmup_epochs": WARMUP_EPOCHS,
                "grad_clip": GRADIENT_CLIP_VAL,
                "loss_base": f"DiceFocalLoss(gamma={FOCAL_GAMMA}, alpha={FOCAL_ALPHA})",
                "topo_enabled": float(TOPO_WEIGHT) > 0,
                "topo_weight": TOPO_WEIGHT,
                "topo_weight_warmup_steps": TOPO_WEIGHT_WARMUP_STEPS,
                "topo_use_background": True,
                "topo_include_unmatched_input1": TOPO_INCLUDE_UNMATCHED_INPUT1,
                "topo_downsample": TOPO_DOWNSAMPLE,
                "topo_max_samples": TOPO_MAX_SAMPLES,
                "topo_every_n_steps": TOPO_EVERY_N_STEPS,
                "topo_cross_block_size": TOPO_CROSS_BLOCK_SIZE,
                "env_omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "env_mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                "env_openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                "env_numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
                "env_bm_pin_cpu": os.environ.get("BM_PIN_CPU", "0"),
                "env_bm_numa_mem": os.environ.get("BM_NUMA_MEM", "0"),
                "env_bm_pin_mode": os.environ.get("BM_PIN_CPU_MODE", ""),
                "env_bm_batch_workers": os.environ.get("BETTI_MATCHING_BATCH_WORKERS", ""),
                "env_bm_parallel_dim1": os.environ.get("BETTI_MATCHING_PARALLEL_DIM1", ""),
                "env_bm_dim1_force_async": os.environ.get("BETTI_MATCHING_DIM1_FORCE_ASYNC", ""),
                "enable_early_stop": ENABLE_EARLY_STOP,
            }
        )

    # Strategy selection
    if NUM_DEVICES > 1:
        strategy = DDPStrategy(
            find_unused_parameters=False,
            static_graph=True,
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
        log_every_n_steps=5,
        val_check_interval=1.0,
        benchmark=True,
    )

    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_rank0:
        print("\n" + "=" * 80)
        print("Patch Topology Fine-tune - SegResNetDS (DDP)")
        print("=" * 80)
        print(f"Patch Size:            {PATCH_SIZE}")
        print(f"Train Batch (per GPU): {BATCH_SIZE}")
        print(f"Devices:               {NUM_DEVICES} (nodes={NUM_NODES})")
        print(f"Steps/Epoch (per GPU): {ITERATIONS_PER_EPOCH}")
        print(f"Total Steps (per GPU): {ITERATIONS_PER_EPOCH * NUM_EPOCHS}  (target=500)")
        print(f"Effective Batch:       {eff_bs}")
        print("-" * 80)
        print(f"Base Loss:             DiceFocalLoss(γ={FOCAL_GAMMA}, α={FOCAL_ALPHA})")
        print(
            f"Topo Loss:             BettiMatchingLoss(weight={TOPO_WEIGHT}, "
            f"downsample={TOPO_DOWNSAMPLE}, max_samples={TOPO_MAX_SAMPLES}, every={TOPO_EVERY_N_STEPS} steps)"
        )
        print(f"Topo Weight Warmup:    {TOPO_WEIGHT_WARMUP_STEPS} steps")
        print(f"Topo Unmatched(i1):    {TOPO_INCLUDE_UNMATCHED_INPUT1}")
        print(f"BM Pin CPU:            {os.environ.get('BM_PIN_CPU','0')}  mode={os.environ.get('BM_PIN_CPU_MODE','')}")
        print(f"BM NUMA mem:           {os.environ.get('BM_NUMA_MEM','0')}")
        print(f"BM Batch workers:      {os.environ.get('BETTI_MATCHING_BATCH_WORKERS','')}")
        print(f"BM Parallel dim1:      {os.environ.get('BETTI_MATCHING_PARALLEL_DIM1','')}")
        print(f"BM Force async dim1:   {os.environ.get('BETTI_MATCHING_DIM1_FORCE_ASYNC','')}")
        print(f"Data:                  {data_dir}")
        print("=" * 80 + "\n")

    trainer.fit(model, dm, ckpt_path=ckpt_path_for_trainer)

    if is_rank0:
        print("\nTraining completed!")
        print(f"Checkpoints: ../../../logs/{run_name}/checkpoints/")


if __name__ == "__main__":
    main()
