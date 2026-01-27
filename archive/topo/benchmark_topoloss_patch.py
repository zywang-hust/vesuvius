#!/usr/bin/env python3
"""
Benchmark Betti-matching topological loss runtime on *real* patch inference outputs.

Run in the intended env:
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate ven
  python src/scripts/benchmark_topoloss_patch.py

What it does:
  1) Loads one real batch of patches from data/npy_fullres (same sampler as train_patch.py).
  2) Runs forward pass with the patch model checkpoint (epoch_183_dice_0.5794.ckpt).
  3) Times BettiMatchingLoss under different downsample/max_samples settings.
  4) Compares bm.compute_matching(list) vs sequential per-sample calls (multi-core benefit).
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from monai.networks.nets import SegResNetDS

# Ensure we import from repo's src/
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
os.sys.path.insert(0, str(SRC_DIR))

from core.lightning_module import VesuviusSegmentationModule
from data.patch_dataset import PatchDataset
from losses.betti_matching_loss import BettiMatchingLoss
from losses.dice_focal import DiceFocalLoss
from topometrics._bm_loader import load_betti_matching


# ---------------- Hardcoded config (keep simple & reproducible) ----------------
CKPT_PATH = REPO_ROOT / "epoch_183_dice_0.5794.ckpt"
DATA_DIR = REPO_ROOT / "data" / "npy_fullres"
CLASS_LOCATIONS_FILE = DATA_DIR / "class_locations.pkl"

PATCH_SIZE = (160, 160, 160)
BATCH_SIZE = 12

VAL_RATIO = 0.10
SEED = 42

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
USE_CHANNELS_LAST_3D = True

DEFAULT_WARMUP_RUNS = 1
DEFAULT_MEASURE_RUNS = 3

# Downsample factors to test. downsample=1 can be *very* expensive on 160^3.
LOSS_CASES = [
    {
        "name": "ds=4, max_samples=12, unmatched=True",
        "downsample": 4,
        "max_samples": 12,
        "include_unmatched": True,
    },
    {
        "name": "ds=2, max_samples=4, unmatched=True",
        "downsample": 2,
        "max_samples": 4,
        "include_unmatched": True,
    },
    {
        "name": "ds=2, max_samples=4, unmatched=False",
        "downsample": 2,
        "max_samples": 4,
        "include_unmatched": False,
    },
    {
        "name": "ds=1, max_samples=1, unmatched=True",
        "downsample": 1,
        "max_samples": 1,
        "include_unmatched": True,
        # Full 160^3 matching can be very expensive. Keep repeats minimal.
        "warmup_runs": 0,
        "measure_runs": 1,
    },
]
# ------------------------------------------------------------------------------


def _load_class_locations() -> dict:
    import pickle

    if not CLASS_LOCATIONS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {CLASS_LOCATIONS_FILE}. Run preprocess_fullres.py first."
        )
    with open(CLASS_LOCATIONS_FILE, "rb") as f:
        return pickle.load(f)


def _get_train_vol_ids(class_locations: dict) -> List[str]:
    all_vol_ids = sorted(class_locations.keys())
    train_size = int(len(all_vol_ids) * (1 - VAL_RATIO))
    return all_vol_ids[:train_size]


def _get_one_real_batch() -> Tuple[torch.Tensor, torch.Tensor]:
    class_locations = _load_class_locations()
    vol_ids = _get_train_vol_ids(class_locations)

    ds = PatchDataset(
        data_dir=str(DATA_DIR),
        vol_ids=vol_ids,
        class_locations=class_locations,
        patch_size=PATCH_SIZE,
        oversample_foreground_percent=0.33,
        num_patches=BATCH_SIZE,
        batch_size=BATCH_SIZE,
        is_train=False,  # deterministic (seeded)
        transforms=None,
        seed=SEED,
        rank=0,
        world_size=1,
    )

    images, labels = next(iter(ds))
    # images: (B,1,D,H,W) float, labels: (B,1,D,H,W) uint8
    return images, labels


def _build_module() -> VesuviusSegmentationModule:
    model_net = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=32,
        dsdepth=3,
    )
    if USE_CHANNELS_LAST_3D and DEVICE.startswith("cuda"):
        model_net = model_net.to(memory_format=torch.channels_last_3d)

    loss_fn = DiceFocalLoss(ignore_index=2)

    module = VesuviusSegmentationModule(
        model=model_net,
        loss_fn=loss_fn,
        ds_weights=[1.0, 0.5, 0.25],
        lr=5e-4,
        weight_decay=1e-4,
        max_epochs=200,
        warmup_epochs=10,
        eta_min=1e-5,
        ignore_label=2,
    )
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    module.load_state_dict(ckpt["state_dict"], strict=True)
    module.eval()
    module.to(DEVICE)
    return module


@torch.no_grad()
def _infer_logits(
    module: VesuviusSegmentationModule, images: torch.Tensor
) -> Tuple[torch.Tensor, float]:
    if USE_CHANNELS_LAST_3D and DEVICE.startswith("cuda"):
        images = images.to(memory_format=torch.channels_last_3d)
    images = images.to(DEVICE, non_blocking=False, dtype=torch.float32)
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = module(images)
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    logits = outputs[0] if isinstance(outputs, list) else outputs
    return logits, (t1 - t0)


def _format_seconds(s: float) -> str:
    if s < 1e-3:
        return f"{s * 1e6:.1f}us"
    if s < 1:
        return f"{s * 1e3:.1f}ms"
    return f"{s:.3f}s"


def _bench_topoloss(logits: torch.Tensor, labels: torch.Tensor) -> None:
    print("\n" + "=" * 100)
    print("BettiMatchingLoss benchmark (real inference outputs)")
    print("=" * 100)
    print(f"Device:          {DEVICE}")
    print(f"Patch size:      {PATCH_SIZE}")
    print(f"Batch size:      {BATCH_SIZE}")
    print(f"Checkpoint:      {CKPT_PATH}")
    print(f"Data dir:        {DATA_DIR}")
    print(f"CPU cores:       {os.cpu_count()}")
    print("-" * 100)

    labels = labels.to(device=DEVICE, non_blocking=False, dtype=torch.long)

    for case in LOSS_CASES:
        topo = BettiMatchingLoss(
            ignore_index=2,
            foreground_label=1,
            use_background=True,
            include_input1_unmatched_pairs=bool(case["include_unmatched"]),
            include_input2_unmatched_pairs=False,
            lambda_matched=2.0,
            lambda_unmatched_input1=1.0,
            downsample=int(case["downsample"]),
            max_samples=int(case["max_samples"]),
            reduction="mean",
        )

        warmup_runs = int(case.get("warmup_runs", DEFAULT_WARMUP_RUNS))
        measure_runs = int(case.get("measure_runs", DEFAULT_MEASURE_RUNS))

        # Warmup (imports, caches, etc.)
        for _ in range(warmup_runs):
            _ = topo(logits, labels, return_dict=True)

        times: List[float] = []
        last_stats: Dict[str, float] = {}
        for _ in range(measure_runs):
            if DEVICE.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = topo(logits, labels, return_dict=True)
            if DEVICE.startswith("cuda"):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)
            stats = out.get("stats")
            if stats is not None:
                last_stats = asdict(stats)

        avg = float(np.mean(times))
        p50 = float(np.percentile(times, 50))
        p90 = float(np.percentile(times, 90))

        print(f"\n[{case['name']}]")
        print(f"  total:      avg={_format_seconds(avg)}  p50={_format_seconds(p50)}  p90={_format_seconds(p90)}")
        if last_stats:
            print(
                "  breakdown:  "
                f"prepare_numpy={_format_seconds(last_stats.get('seconds_prepare_numpy', 0.0))}  "
                f"compute_matching={_format_seconds(last_stats.get('seconds_compute_matching', 0.0))}  "
                f"gather_reduce={_format_seconds(last_stats.get('seconds_gather_and_reduce', 0.0))}"
            )
            print(
                "  terms:      "
                f"matched_terms={int(last_stats.get('matched_pairs', 0))}  "
                f"unmatched_terms={int(last_stats.get('unmatched_pairs_input1', 0))}"
            )


def _bench_bm_scaling(logits: torch.Tensor, labels: torch.Tensor, downsample: int = 4) -> None:
    """
    Compare bm.compute_matching(list) (C++ std::async parallelism) vs sequential calls.
    This isolates the matcher side (still includes device->CPU conversion cost).
    """
    bm = load_betti_matching()

    # Reuse the same conversion pathway as in training (prob map from logits)
    labels = labels.to(device=logits.device, dtype=torch.long)
    probs = torch.softmax(logits, dim=1)
    pred_bg = probs[:, 0]
    targets = labels[:, 0]
    ignore_mask = targets == 2
    target_bg = (targets != 1).to(pred_bg.dtype)

    if ignore_mask.any():
        pred_bg = pred_bg.masked_fill(ignore_mask, 1.0)
        target_bg = target_bg.masked_fill(ignore_mask, 1.0)

    if downsample > 1:
        pred_bg = pred_bg[:, ::downsample, ::downsample, ::downsample]
        target_bg = target_bg[:, ::downsample, ::downsample, ::downsample]

    pred_np = [
        pred_bg[i].detach().to("cpu", dtype=torch.float64).contiguous().numpy()
        for i in range(pred_bg.size(0))
    ]
    tgt_np = [
        target_bg[i].detach().to("cpu", dtype=torch.float64).contiguous().numpy()
        for i in range(target_bg.size(0))
    ]

    print("\n" + "=" * 100)
    print("bm.compute_matching scaling (real inference outputs)")
    print("=" * 100)
    print(f"Downsample: {downsample}  -> volume={(PATCH_SIZE[0] // downsample)}^3")
    print("Note: list-call is parallelized via C++ std::async per sample.")
    print("-" * 100)

    for n in [1, 2, 4, 8, 12]:
        if n > len(pred_np):
            continue

        # list / parallel
        t0 = time.perf_counter()
        _ = bm.compute_matching(
            pred_np[:n],
            tgt_np[:n],
            include_input1_unmatched_pairs=True,
            include_input2_unmatched_pairs=False,
        )
        t1 = time.perf_counter()

        # sequential
        t2 = time.perf_counter()
        for i in range(n):
            _ = bm.compute_matching(
                pred_np[i],
                tgt_np[i],
                include_input1_unmatched_pairs=True,
                include_input2_unmatched_pairs=False,
            )
        t3 = time.perf_counter()

        par_s = t1 - t0
        seq_s = t3 - t2
        speedup = (seq_s / par_s) if par_s > 0 else float("nan")
        print(
            f"n={n:2d}: parallel(list)={_format_seconds(par_s)}  sequential(loop)={_format_seconds(seq_s)}  speedup={speedup:.2f}x"
        )


def main():
    torch.set_float32_matmul_precision("medium")
    if DEVICE.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    print(f"Loading real batch from: {DATA_DIR}")
    images, labels = _get_one_real_batch()
    print(f"Batch loaded: images={tuple(images.shape)} labels={tuple(labels.shape)}")

    print(f"\nLoading model checkpoint: {CKPT_PATH}")
    module = _build_module()

    print(f"\nRunning forward on {DEVICE} ...")
    logits, t_forward = _infer_logits(module, images)
    print(f"Forward time: {_format_seconds(t_forward)}  logits={tuple(logits.shape)}")

    _bench_topoloss(logits, labels)
    _bench_bm_scaling(logits, labels, downsample=4)


if __name__ == "__main__":
    main()
