#!/usr/bin/env python3
"""
对齐 Kaggle 提交脚本的后处理流程

topo_postprocess(probs, T_low=0.50, T_high=0.90, z_radius=1, xy_radius=0, dust_min_size=100)
"""

import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from skimage.morphology import remove_small_objects as skimage_remove_small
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


def build_anisotropic_struct(z_radius: int, xy_radius: int):
    """构建各向异性结构元素用于形态学操作 (完全对齐 Kaggle 脚本)"""
    z, r = z_radius, xy_radius
    if z == 0 and r == 0:
        return None

    # 仅平面
    if z == 0 and r > 0:
        size = 2 * r + 1
        struct = np.zeros((1, size, size), dtype=bool)
        cy, cx = r, r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[0, cy + dy, cx + dx] = True
        return struct

    # 仅深度
    if z > 0 and r == 0:
        struct = np.zeros((2 * z + 1, 1, 1), dtype=bool)
        struct[:, 0, 0] = True
        return struct

    # 3D 结构
    depth, size = 2 * z + 1, 2 * r + 1
    struct = np.zeros((depth, size, size), dtype=bool)
    cz, cy, cx = z, r, r
    for dz in range(-z, z + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[cz + dz, cy + dy, cx + dx] = True
    return struct


def topo_postprocess(probs, T_low=0.50, T_high=0.90, z_radius=1, xy_radius=0, dust_min_size=100):
    """拓扑后处理：滞后阈值 + 形态学闭运算 + 去除小物体 (完全对齐 Kaggle 脚本)"""
    strong = probs >= T_high
    weak = probs >= T_low
    if not strong.any():
        return np.zeros_like(probs, dtype=np.uint8)

    struct_hyst = ndi.generate_binary_structure(3, 3)
    mask = ndi.binary_propagation(strong, mask=weak, structure=struct_hyst)

    if z_radius > 0 or xy_radius > 0:
        struct_close = build_anisotropic_struct(z_radius, xy_radius)
        if struct_close is not None:
            mask = ndi.binary_closing(mask, structure=struct_close)

    if dust_min_size > 0:
        mask = skimage_remove_small(mask.astype(bool), min_size=dust_min_size)

    return mask.astype(np.uint8)


def clear_boundary(binary: np.ndarray, width: int) -> np.ndarray:
    """清零边界 width 像素"""
    result = binary.copy()
    result[:width, :, :] = 0
    result[-width:, :, :] = 0
    result[:, :width, :] = 0
    result[:, -width:, :] = 0
    result[:, :, :width] = 0
    result[:, :, -width:] = 0
    return result


def kaggle_postprocess_with_clear3(prob: np.ndarray) -> np.ndarray:
    """边界清理 + Kaggle topo_postprocess"""
    prob_cleared = clear_boundary(prob, 3)  # 先清边界概率
    return topo_postprocess(prob_cleared, T_low=0.50, T_high=0.90, z_radius=1, xy_radius=0, dust_min_size=100)


CONFIGS = [
    ("clear3_kaggle_topo", kaggle_postprocess_with_clear3),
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
    print(f"测试 clear3 + Kaggle topo_postprocess (clear3 → T_high=0.90, T_low=0.50, z_close=1, rm100): {len(val_ids)} volumes\n")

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
    print(f"{'Config':<20} {'Dice':>8} {'Topo':>8} {'Surface':>8} {'VOI':>8} {'Score':>8}")
    print("=" * 80)
    for cfg in summary.index:
        r = summary.loc[cfg]
        print(f"{cfg:<20} {r['dice']:8.4f} {r['topo']:8.4f} {r['surface']:8.4f} {r['voi']:8.4f} {r['score']:8.4f}")
    print("=" * 80)

    # 对比历史最佳结果
    print(f"\n对比历史结果:")
    baselines = {
        "baseline (t50)": 0.5426,
        "t50_rm200": 0.5510,
        "clear3_rm5000": 0.5526,
        "hyst_70_50": 0.5502,
    }
    for cfg in summary.index:
        score = summary.loc[cfg, 'score']
        print(f"  {cfg}: {score:.4f}")
        for name, base in baselines.items():
            delta = score - base
            print(f"    vs {name}: {delta:+.4f} ({delta/base*100:+.2f}%)")


if __name__ == "__main__":
    main()
