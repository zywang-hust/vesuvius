#!/usr/bin/env python3
"""
Evaluate Frangi-like surfaceness postprocess on a single fold validation set.

Workflow:
1) Load fold val ids from data/kfold_splits.json
2) Build probability cache via sliding-window inference (patch=160)
3) Evaluate baseline simple threshold vs Frangi-surf postprocess
4) Report official metrics: TopoScore, Surface Dice, VOI, Dice, Score
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.ndimage import generate_binary_structure
from tqdm import tqdm

# Avoid oversubscribing threads (we control parallelism explicitly).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ==================== Config ====================
FOLD = 0
CHECKPOINT = (
    REPO_ROOT
    / "logs/segresnetds_patch160_f32_b12x1x8_fold0_0126_1105/checkpoints/epoch_162_dice_0.5797.ckpt"
)

DATA_DIR = REPO_ROOT / "data/npy_fullres"
KFOLD_FILE = REPO_ROOT / "data/kfold_splits.json"

OUTPUT_DIR = REPO_ROOT / "outputs/frangi_surf_fold"

# Inference
PATCH_SIZE = 160
STRIDE = 80
INFER_BATCH_SIZE = 1
MAX_GPUS = 8

# Metrics
NUM_WORKERS = 16
EDT_THREADS = 4

# Baseline
SIMPLE_THRESH = 0.5

# Frangi-surf postprocess (main config)
FRANGI_PRE_THRESH = 0.75
FRANGI_FINAL_THRESH = 0.5
FRANGI_SIGMAS = [1.0, 1.5, 2.0]
FRANGI_ALPHA = 0.5
FRANGI_BETA = 0.5
FRANGI_ENHANCE_MODE = "gate"  # gate/replace/weighted
FRANGI_ENHANCE_WEIGHT = 0.5
FRANGI_USE_PROB_VALUES = True
FRANGI_REQUIRE_L2_NEG = False
# ===============================================


def get_gaussian_weight(patch_size: int, sigma_scale: float = 0.125) -> np.ndarray:
    center = patch_size // 2
    sigma = patch_size * sigma_scale
    coords = np.arange(patch_size, dtype=np.float32) - center
    g1d = np.exp(-(coords * coords) / (2.0 * sigma * sigma)).astype(np.float32)
    return np.einsum("i,j,k->ijk", g1d, g1d, g1d).astype(np.float32)


def make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts


def sliding_window_inference(model, image: np.ndarray, *, device: str, gaussian: np.ndarray) -> np.ndarray:
    import torch

    d, h, w = image.shape
    ps = PATCH_SIZE

    weighted_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)

    z_starts = make_starts(d, ps, STRIDE)
    y_starts = make_starts(h, ps, STRIDE)
    x_starts = make_starts(w, ps, STRIDE)
    positions = [(z, y, x) for z in z_starts for y in y_starts for x in x_starts]

    with torch.no_grad():
        for i in range(0, len(positions), INFER_BATCH_SIZE):
            batch_pos = positions[i : i + INFER_BATCH_SIZE]
            batch = [image[z : z + ps, y : y + ps, x : x + ps] for (z, y, x) in batch_pos]

            x_t = torch.from_numpy(np.stack(batch)[:, None]).float().to(device)
            with torch.amp.autocast("cuda"):
                logits = model(x_t)
                if isinstance(logits, list):
                    logits = logits[0]
                probs = torch.softmax(logits, dim=1)[:, 1]
            probs_np = probs.float().cpu().numpy()

            for prob, (z, y, x) in zip(probs_np, batch_pos):
                weighted_sum[z : z + ps, y : y + ps, x : x + ps] += prob * gaussian
                weight_sum[z : z + ps, y : y + ps, x : x + ps] += gaussian

    return weighted_sum / np.maximum(weight_sum, 1e-8)


def _infer_worker(args) -> None:
    ckpt_path, vol_ids, out_dir, gpu_id = args

    import torch
    from monai.networks.nets import SegResNetDS

    device = f"cuda:{gpu_id}"

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}

    init_filters = ckpt.get("hyper_parameters", {}).get("init_filters")
    if init_filters is None:
        w = state_dict.get("encoder.conv_init.weight")
        init_filters = int(w.shape[0]) if w is not None else 32

    model = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=int(init_filters),
        dsdepth=3,
    )
    model.load_state_dict(state_dict)
    model.eval().to(device)

    gaussian = get_gaussian_weight(PATCH_SIZE)

    for vol_id in vol_ids:
        out_path = out_dir / f"{vol_id}.npy"
        if out_path.exists():
            continue

        image = np.load(DATA_DIR / "images" / f"{vol_id}.npy").astype(np.float32)
        if image.ndim == 4:
            image = image[0]
        if image.max() > 1.0:
            image = image / 255.0

        prob = sliding_window_inference(model, image, device=device, gaussian=gaussian)
        np.save(out_path, prob.astype(np.float16))

    torch.cuda.empty_cache()


def build_prob_cache(ckpt_path: Path, vol_ids: Sequence[str], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)

    missing = [vid for vid in vol_ids if not (cache_dir / f"{vid}.npy").exists()]
    if not missing:
        return

    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No CUDA devices found for inference.")

    n_use = min(n_gpus, MAX_GPUS)
    gpu_ids = list(range(n_use))

    chunks: List[List[str]] = [[] for _ in gpu_ids]
    for i, vid in enumerate(missing):
        chunks[i % len(gpu_ids)].append(vid)

    tasks = [(ckpt_path, chunk, cache_dir, gpu_id) for gpu_id, chunk in zip(gpu_ids, chunks) if chunk]

    ctx = get_context("spawn")
    procs = []
    for t in tasks:
        p = ctx.Process(target=_infer_worker, args=(t,))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Inference worker failed with exit code {p.exitcode}")


def apply_hysteresis(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    struct = generate_binary_structure(3, 3)
    strong = prob > t_high
    weak = prob > t_low
    labeled, _ = ndimage.label(weak, structure=struct)
    strong_labels = set(np.unique(labeled[strong])) - {0}
    return np.isin(labeled, list(strong_labels)).astype(np.uint8)


def compute_metrics(pred_bin: np.ndarray, label: np.ndarray, *, vol_id: str, config: str) -> Dict[str, float]:
    from core.metrics import compute_dice, compute_surface_dice_fast
    from topometrics import TopoScore, compute_voi_metrics

    valid = label != 2
    label_bin = label == 1
    pred_masked = pred_bin.astype(bool) & valid

    results: Dict[str, float] = {
        "vol_id": vol_id,
        "config": config,
    }

    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except Exception:
        results["surface"] = 0.0

    try:
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8),
            label_bin.astype(np.uint8),
            connectivity=26,
            use_union_mask=True,
            score_transform="one_over_one_plus",
            alpha=0.3,
        )
        results["voi"] = float(voi_report.voi_score)
        results["voi_merge"] = float(voi_report.voi_merge)
        results["voi_split"] = float(voi_report.voi_split)
    except Exception:
        results["voi"] = 0.0
        results["voi_merge"] = np.nan
        results["voi_split"] = np.nan

    try:
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = float(topo_report.toposcore)
    except Exception:
        results["topo"] = 0.0

    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]
    return results


def load_val_ids() -> List[str]:
    import pickle
    from data.kfold import load_fold_split

    with open(DATA_DIR / "class_locations.pkl", "rb") as f:
        class_locations = pickle.load(f)
    existing = set(str(k) for k in class_locations.keys())

    _, val_ids = load_fold_split(str(KFOLD_FILE), FOLD)
    val_ids = [vid for vid in val_ids if str(vid) in existing]

    if not val_ids:
        raise RuntimeError("No validation ids found for the selected fold.")

    return val_ids


def eval_simple(val_ids: Sequence[str], cache_dir: Path) -> List[Dict[str, float]]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    def _worker(vol_id: str) -> Dict[str, float]:
        prob = np.load(cache_dir / f"{vol_id}.npy").astype(np.float32)
        label = np.load(DATA_DIR / "labels" / f"{vol_id}.npy").astype(np.uint8)
        if label.ndim == 4:
            label = label[0]
        pred = (prob > SIMPLE_THRESH).astype(np.uint8)
        return compute_metrics(pred, label, vol_id=vol_id, config="A_simple")

    rows: List[Dict[str, float]] = []
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as ex:
        futures = [ex.submit(_worker, vid) for vid in val_ids]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Eval simple", ncols=80):
            rows.append(fut.result())

    return rows


def eval_frangi(val_ids: Sequence[str], cache_dir: Path) -> List[Dict[str, float]]:
    from postprocess.frangi_surf import frangi_surf_postprocess

    rows: List[Dict[str, float]] = []
    for vol_id in tqdm(val_ids, desc="Eval frangi", ncols=80):
        prob = np.load(cache_dir / f"{vol_id}.npy").astype(np.float32)
        label = np.load(DATA_DIR / "labels" / f"{vol_id}.npy").astype(np.uint8)
        if label.ndim == 4:
            label = label[0]

        pred, _ = frangi_surf_postprocess(
            prob,
            pre_threshold=FRANGI_PRE_THRESH,
            final_threshold=FRANGI_FINAL_THRESH,
            sigmas=FRANGI_SIGMAS,
            alpha=FRANGI_ALPHA,
            beta=FRANGI_BETA,
            c=None,
            bright_on_dark=True,
            enhance_mode=FRANGI_ENHANCE_MODE,
            enhance_weight=FRANGI_ENHANCE_WEIGHT,
            use_prob_values=FRANGI_USE_PROB_VALUES,
            require_lambda2_negative=FRANGI_REQUIRE_L2_NEG,
        )

        rows.append(compute_metrics(pred, label, vol_id=vol_id, config="B_frangi_surf"))

    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("config")
        .agg({
            "dice": "mean",
            "topo": "mean",
            "surface": "mean",
            "voi": "mean",
            "score": "mean",
            "voi_merge": "mean",
            "voi_split": "mean",
        })
        .round(6)
        .reset_index()
    )
    return summary


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    val_ids = load_val_ids()

    ckpt_stem = CHECKPOINT.stem.replace("=", "_")
    cache_dir = OUTPUT_DIR / f"prob_cache_{ckpt_stem}_p{PATCH_SIZE}_s{STRIDE}_fold{FOLD}"

    print("\n" + "=" * 80)
    print("Frangi-surf Fold Evaluation")
    print("=" * 80)
    print(f"Fold: {FOLD}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Val volumes: {len(val_ids)}")
    print(f"Data: {DATA_DIR}")
    print(f"Patch/Stride: {PATCH_SIZE}/{STRIDE}")
    print(f"Cache: {cache_dir}")
    print("-" * 80)
    print("Frangi config:")
    print(f"  pre_thresh={FRANGI_PRE_THRESH}, final_thresh={FRANGI_FINAL_THRESH}")
    print(f"  sigmas={FRANGI_SIGMAS}, alpha={FRANGI_ALPHA}, beta={FRANGI_BETA}")
    print(f"  enhance={FRANGI_ENHANCE_MODE}, use_prob={FRANGI_USE_PROB_VALUES}, l2_neg={FRANGI_REQUIRE_L2_NEG}")
    print("=" * 80)

    print("\n[Phase 1] Build probability cache")
    build_prob_cache(CHECKPOINT, val_ids, cache_dir)

    print("\n[Phase 2] Evaluate baseline simple threshold")
    rows_simple = eval_simple(val_ids, cache_dir)

    print("\n[Phase 3] Evaluate frangi-surf postprocess")
    rows_frangi = eval_frangi(val_ids, cache_dir)

    df = pd.DataFrame(rows_simple + rows_frangi)
    summary = summarize(df)

    ts = datetime.now().strftime("%m%d_%H%M%S")
    out_csv = OUTPUT_DIR / f"frangi_surf_fold{FOLD}_{ts}.csv"
    out_summary = OUTPUT_DIR / f"frangi_surf_fold{FOLD}_{ts}_summary.csv"
    df.to_csv(out_csv, index=False)
    summary.to_csv(out_summary, index=False)

    print("\n" + "=" * 100)
    print("Summary (mean over fold validation)")
    print("=" * 100)
    print(summary.to_string(index=False))
    print("=" * 100)
    print(f"Per-volume CSV: {out_csv}")
    print(f"Summary CSV:    {out_summary}")


if __name__ == "__main__":
    main()
