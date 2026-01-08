"""
并行 Metrics 计算 - Surface Dice
使用 edt 多线程 + 多进程并行

优化策略:
1. edt 包替换 scipy EDT（单样本内多线程）
2. 多进程并行处理多个样本
3. 8 进程 × 8 线程 = 64 核
"""

import numpy as np
import multiprocessing as mp
from typing import Dict, Optional
from tqdm import tqdm
from scipy import ndimage

# 导入 edt 和 lookup_tables
import edt
from surface_distance import lookup_tables

# ============ Surface Dice 常量缓存 ============
_SPACING_MM = (1.0, 1.0, 1.0)
_NEIGHBOUR_CODE_KERNEL_3D = lookup_tables.ENCODE_NEIGHBOURHOOD_3D_KERNEL
_NEIGHBOUR_CODE_TO_SURFACE_AREA_3D = lookup_tables.create_table_neighbour_code_to_surface_area(_SPACING_MM)
_FULL_TRUE_NEIGHBOUR_CODE_3D = 0b11111111

# ============ 全局变量（fork 模式下子进程继承） ============
_g_preds = None
_g_labels = None
_g_threshold = None
_g_edt_threads = None


def compute_dice(pred_bin: np.ndarray, label: np.ndarray, ignore_label: int = 2) -> float:
    """快速计算 Dice（单样本）"""
    valid = (label != ignore_label)
    gt_bin = (label == 1)

    pred_v = pred_bin[valid]
    gt_v = gt_bin[valid]

    intersection = (pred_v & gt_v).sum()
    union = pred_v.sum() + gt_v.sum()

    if union < 1e-8:
        return 1.0 if gt_v.sum() < 1e-8 else 0.0

    return float((2 * intersection + 1e-5) / (union + 1e-5))


def compute_surface_dice_fast(pred_bool, label_bool, tolerance=2.0, edt_threads=8):
    """
    快速 Surface Dice - 用 edt 多线程替换 scipy
    """
    if not pred_bool.any() or not label_bool.any():
        return 0.0

    # 计算 bounding box（避免 np.argwhere 的巨大内存/时间开销）
    mask_union = pred_bool | label_bool
    sls = []
    for ax in range(3):
        proj = mask_union.any(axis=tuple(i for i in range(3) if i != ax))
        idx = np.flatnonzero(proj)
        if idx.size == 0:
            return 0.0
        sls.append(slice(int(idx[0]), int(idx[-1]) + 1))

    # Crop + pad
    # 原实现: [bbox_min-1, bbox_max+1]（stop 是 bbox_max+2，因为 slice stop 排除）
    slices = tuple(
        slice(max(0, sl.start - 1), min(dim, sl.stop + 1))
        for sl, dim in zip(sls, pred_bool.shape)
    )
    crop_pred = pred_bool[slices].astype(np.uint8)
    crop_label = label_bool[slices].astype(np.uint8)

    # Neighbour code kernel (2x2x2)
    kernel = _NEIGHBOUR_CODE_KERNEL_3D
    neighbour_code_to_surface_area = _NEIGHBOUR_CODE_TO_SURFACE_AREA_3D
    full_true = _FULL_TRUE_NEIGHBOUR_CODE_3D

    # Compute neighbour codes
    nc_pred = ndimage.correlate(crop_pred, kernel, mode="constant", cval=0)
    nc_label = ndimage.correlate(crop_label, kernel, mode="constant", cval=0)

    # Surface voxels
    borders_pred = (nc_pred != 0) & (nc_pred != full_true)
    borders_label = (nc_label != 0) & (nc_label != full_true)

    if not borders_pred.any() or not borders_label.any():
        return 0.0

    # EDT using edt package (multi-threaded!)
    distmap_pred = edt.edt(~borders_pred, anisotropy=_SPACING_MM, parallel=edt_threads)
    distmap_label = edt.edt(~borders_label, anisotropy=_SPACING_MM, parallel=edt_threads)

    # Surface areas
    area_pred = neighbour_code_to_surface_area[nc_pred]
    area_label = neighbour_code_to_surface_area[nc_label]

    # Distances
    dist_label_to_pred = distmap_pred[borders_label]
    dist_pred_to_label = distmap_label[borders_pred]
    surfel_area_label = area_label[borders_label]
    surfel_area_pred = area_pred[borders_pred]

    # Surface Dice
    overlap_label = np.sum(surfel_area_label[dist_label_to_pred <= tolerance])
    overlap_pred = np.sum(surfel_area_pred[dist_pred_to_label <= tolerance])

    return (overlap_label + overlap_pred) / (np.sum(surfel_area_label) + np.sum(surfel_area_pred))


def _compute_surface_single(idx: int) -> tuple:
    """
    计算单个样本的 Surface Dice
    使用全局变量访问数据（fork 模式下共享内存）
    """
    global _g_preds, _g_labels, _g_threshold, _g_edt_threads

    pred_prob = _g_preds[idx, 0]
    label = _g_labels[idx, 0]

    # 二值化 + ignore mask
    pred_bin = (pred_prob > _g_threshold).astype(bool)
    valid = (label != 2)
    pred_bin = pred_bin & valid
    label_bin = (label == 1).astype(bool)

    sd = compute_surface_dice_fast(pred_bin, label_bin, tolerance=2.0, edt_threads=_g_edt_threads)
    return idx, sd


def compute_dice_batch(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """快速计算所有样本的平均 Dice（单线程）"""
    n_samples = len(all_preds)
    dices = []

    for i in range(n_samples):
        pred_bin = (all_preds[i, 0] > threshold)
        label = all_labels[i, 0]
        dices.append(compute_dice(pred_bin, label))

    return float(np.mean(dices))


def compute_surface_dice_parallel(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    threshold: float = 0.5,
    num_workers: Optional[int] = None,
    edt_threads: int = 8,
    max_samples: int = 40,
    show_progress: bool = True,
) -> float:
    """
    并行计算 Surface Dice

    优化:
    - 多进程并行处理多个样本
    - 每个样本内 edt 多线程
    - 默认 8 进程 × 8 线程 = 64 核
    """
    global _g_preds, _g_labels, _g_threshold, _g_edt_threads

    if num_workers is None:
        num_workers = 8

    n_total = len(all_preds)

    # 均匀采样
    if n_total > max_samples:
        step = n_total / max_samples
        indices = [int(i * step) for i in range(max_samples)]
    else:
        indices = list(range(n_total))

    # 设置全局变量（fork 模式下子进程会继承）
    _g_preds = all_preds
    _g_labels = all_labels
    _g_threshold = threshold
    _g_edt_threads = edt_threads

    # 使用 fork 上下文（Linux 默认，利用 COW）
    try:
        ctx = mp.get_context('fork')
    except ValueError:
        ctx = mp.get_context('spawn')

    results = []

    with ctx.Pool(processes=num_workers) as pool:
        iterator = pool.imap_unordered(_compute_surface_single, indices, chunksize=1)

        if show_progress:
            iterator = tqdm(iterator, total=len(indices), desc="SurfaceDice", leave=False)

        for idx, surface_dice in iterator:
            results.append(surface_dice)

    # 清理全局变量
    _g_preds = None
    _g_labels = None
    _g_threshold = None
    _g_edt_threads = None

    return float(np.mean(results))


def compute_all_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    threshold: float = 0.5,
    num_workers: Optional[int] = None,
    edt_threads: int = 8,
    surface_samples: int = 40,
    show_progress: bool = True,
) -> Dict[str, float]:
    """
    计算 Dice（全量）+ Surface Dice（采样并行）

    Args:
        num_workers: 进程数（默认 8）
        edt_threads: 每个进程的 EDT 线程数（默认 8）
        surface_samples: Surface Dice 采样数
    """
    # 1. 全量 Dice（快速）
    dice = compute_dice_batch(all_preds, all_labels, threshold)

    # 2. 采样 Surface Dice（多进程 + edt 多线程）
    surface_dice = compute_surface_dice_parallel(
        all_preds, all_labels, threshold,
        num_workers=num_workers,
        edt_threads=edt_threads,
        max_samples=surface_samples,
        show_progress=show_progress,
    )

    return {
        "dice": dice,
        "surface_dice": surface_dice,
    }
