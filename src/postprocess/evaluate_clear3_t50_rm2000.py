#!/usr/bin/env python3
"""
评估: clear3 + t50 + rm2000

流程: clear3(prob) → t50 → rm2000
      ↑ 对概率图先清零边界
"""

import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.ndimage import generate_binary_structure, label
from tqdm import tqdm

os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FOLD = 0
DATA_DIR = REPO_ROOT / "data/npy_fullres"
KFOLD_FILE = REPO_ROOT / "data/kfold_splits.json"
PROB_CACHE_DIR = REPO_ROOT / "outputs/frangi_parallel/prob_cache_p160_s80_fold0"

NUM_WORKERS_SURFACE = 20
EDT_THREADS = 4
NUM_WORKERS_VOI = 80
NUM_WORKERS_TOPO = 40


def clear_boundary(arr: np.ndarray, width: int) -> np.ndarray:
    """清零边界 width 像素"""
    result = arr.copy()
    result[:width, :, :] = 0
    result[-width:, :, :] = 0
    result[:, :width, :] = 0
    result[:, -width:, :] = 0
    result[:, :, :width] = 0
    result[:, :, -width:] = 0
    return result


def remove_small_objects(binary: np.ndarray, min_size: int) -> np.ndarray:
    """移除小于 min_size 的连通组件"""
    struct = generate_binary_structure(3, 3)
    labeled, _ = label(binary, structure=struct)
    sizes = np.bincount(labeled.ravel())
    large = sizes >= min_size
    large[0] = False
    return large[labeled].astype(np.uint8)


def postprocess_clear3_t50_rm2000(prob: np.ndarray) -> np.ndarray:
    """clear3(prob) → t50 → rm2000"""
    prob_cleared = clear_boundary(prob, 3)
    binary = (prob_cleared > 0.5).astype(np.uint8)
    return remove_small_objects(binary, 2000)


CONFIGS = [
    ("clear3_t50_rm2000", postprocess_clear3_t50_rm2000),
]


def eval_worker_surface(args) -> Dict:
    vol_id, prob_path, label_path, config_name, postprocess_fn = args
    from core.metrics import compute_dice, compute_surface_dice_fast

    prob = np.load(prob_path).astype(np.float32)
    lbl = np.load(label_path).astype(np.uint8)
    if lbl.ndim == 4:
        lbl = lbl[0]

    pred = postprocess_fn(prob)
    valid = lbl != 2
    label_bin = lbl == 1
    pred_masked = pred.astype(bool) & valid

    results = {"vol_id": vol_id, "config": config_name}
    results["dice"] = compute_dice(pred_masked, lbl, ignore_label=2)
    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool), label_bin.astype(bool),
            tolerance=2.0, edt_threads=EDT_THREADS)
    except:
        results["surface"] = 0.0
    return results


def eval_worker_voi(args) -> Dict:
    vol_id, prob_path, label_path, config_name, postprocess_fn = args
    from topometrics import compute_voi_metrics

    prob = np.load(prob_path).astype(np.float32)
    lbl = np.load(label_path).astype(np.uint8)
    if lbl.ndim == 4:
        lbl = lbl[0]

    pred = postprocess_fn(prob)
    valid = lbl != 2
    label_bin = lbl == 1
    pred_masked = pred.astype(bool) & valid

    results = {"vol_id": vol_id, "config": config_name}
    try:
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8), label_bin.astype(np.uint8),
            connectivity=26, use_union_mask=True,
            score_transform="one_over_one_plus", alpha=0.3)
        results["voi"] = float(voi_report.voi_score)
    except:
        results["voi"] = 0.0
    return results


def eval_worker_topo(args) -> Dict:
    vol_id, prob_path, label_path, config_name, postprocess_fn = args
    from topometrics import TopoScore

    prob = np.load(prob_path).astype(np.float32)
    lbl = np.load(label_path).astype(np.uint8)
    if lbl.ndim == 4:
        lbl = lbl[0]

    pred = postprocess_fn(prob)
    valid = lbl != 2
    label_bin = lbl == 1
    pred_masked = pred.astype(bool) & valid

    results = {"vol_id": vol_id, "config": config_name}
    try:
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = float(topo_report.toposcore)
    except:
        results["topo"] = 0.0
    return results


def load_val_ids() -> List[str]:
    import json, pickle
    with open(DATA_DIR / "class_locations.pkl", "rb") as f:
        existing = set(str(k) for k in pickle.load(f).keys())
    with open(KFOLD_FILE, "r") as f:
        val_ids = [str(v) for v in json.load(f)["folds"][str(FOLD)]["val"]]
    return [vid for vid in val_ids if vid in existing]


def main():
    val_ids = load_val_ids()
    print(f"评估 clear3(prob) → t50 → rm2000: {len(val_ids)} volumes\n")

    tasks = []
    for vol_id in val_ids:
        prob_path = PROB_CACHE_DIR / f"{vol_id}.npy"
        if not prob_path.exists():
            continue
        label_path = DATA_DIR / "labels" / f"{vol_id}.npy"
        for config_name, postprocess_fn in CONFIGS:
            tasks.append((vol_id, prob_path, label_path, config_name, postprocess_fn))

    ctx = get_context("fork")

    # Surface
    print(f"[Phase 1] Surface: {NUM_WORKERS_SURFACE} workers")
    results_surface = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS_SURFACE, mp_context=ctx) as ex:
        futures = {ex.submit(eval_worker_surface, t): t for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Surface", ncols=80):
            try:
                results_surface.append(fut.result())
            except Exception as e:
                print(f"Error: {e}")

    # VOI
    print(f"\n[Phase 2] VOI: {NUM_WORKERS_VOI} workers")
    results_voi = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS_VOI, mp_context=ctx) as ex:
        futures = {ex.submit(eval_worker_voi, t): t for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="VOI", ncols=80):
            try:
                results_voi.append(fut.result())
            except Exception as e:
                print(f"Error: {e}")

    # Topo
    print(f"\n[Phase 3] Topo: {NUM_WORKERS_TOPO} workers")
    results_topo = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS_TOPO, mp_context=ctx) as ex:
        futures = {ex.submit(eval_worker_topo, t): t for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Topo", ncols=80):
            try:
                results_topo.append(fut.result())
            except Exception as e:
                print(f"Error: {e}")

    # 合并
    df = pd.DataFrame(results_surface).merge(
        pd.DataFrame(results_voi), on=["vol_id", "config"]
    ).merge(
        pd.DataFrame(results_topo), on=["vol_id", "config"]
    )
    df["score"] = 0.30 * df["topo"] + 0.35 * df["surface"] + 0.35 * df["voi"]

    summary = df.groupby("config").agg({
        "dice": "mean", "topo": "mean", "surface": "mean", "voi": "mean", "score": "mean"
    }).round(4)

    print("\n" + "=" * 80)
    print(f"{'Config':<25} {'Dice':>8} {'Topo':>8} {'Surface':>8} {'VOI':>8} {'Score':>8}")
    print("=" * 80)
    for cfg in summary.index:
        r = summary.loc[cfg]
        print(f"{cfg:<25} {r['dice']:8.4f} {r['topo']:8.4f} {r['surface']:8.4f} {r['voi']:8.4f} {r['score']:8.4f}")
    print("=" * 80)

    # 对比历史结果
    print(f"\n对比历史结果:")
    baselines = {
        "baseline (t50)": 0.5426,
        "t50_rm2000 (clear后)": 0.5525,
        "clear3_hyst90_zclose1_rm100": 0.5607,
    }
    for cfg in summary.index:
        score = summary.loc[cfg, 'score']
        for name, base in baselines.items():
            delta = score - base
            print(f"  vs {name}: {delta:+.4f} ({delta/base*100:+.2f}%)")


if __name__ == "__main__":
    main()
