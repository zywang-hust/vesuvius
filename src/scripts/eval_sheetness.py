#!/usr/bin/env python3
"""
Sheetness 后处理评估脚本 (Hysteresis + Sheetness引导)

官方说明: "thresholded the softmax output at 0.75, and run on it a modified Frangi filter"
- 0.75阈值 → 高置信度种子
- Frangi滤波器 → 在概率图上计算sheetness，引导扩展

核心策略: Hysteresis Thresholding + Sheetness引导扩展
1. seeds = prob > t_high (高置信度种子)
2. sheetness = Frangi(prob) (sheet-like结构检测)
3. candidates = (prob > t_low) & (sheetness > sheet_thresh)
4. final = 与seeds连通的candidates

流程:
1. 随机抽取验证集样本 (npy_fullres, 原始分辨率)
2. 滑窗推理 → 保存 prob_map 到本地
3. 计算各种后处理策略的分数（多进程并行）
4. 输出对比结果
"""

import sys
import random
from pathlib import Path
from datetime import datetime
from typing import List
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure

sys.path.insert(0, str(Path(__file__).parent.parent))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from core.models import build_model
from data.dataset import split_sequential
from postprocess.sheetness import compute_sheetness_multiscale

# ============================================================
# 配置
# ============================================================
CHECKPOINT = "../../epoch_183_dice_0.5794.ckpt"
DATA_DIR = "../../data/npy_fullres"
OUTPUT_DIR = Path("../../outputs/sheetness_eval")
PROB_CACHE_DIR = OUTPUT_DIR / "prob_cache"

# 滑窗推理配置
PATCH_SIZE = 160
STRIDE = 80
BATCH_SIZE = 8

# 评估配置
NUM_SAMPLES = 50
RANDOM_SEED = 42

# 并行配置 (208 cores = 52 workers × 4 EDT threads)
NUM_WORKERS = 52
EDT_THREADS = 4

# ============================================================
# 后处理配置
# ============================================================
CONFIGS = [
    # === Baseline: 单阈值 ===
    {"name": "baseline_t0.5", "method": "threshold", "threshold": 0.5},
    {"name": "baseline_t0.6", "method": "threshold", "threshold": 0.6},

    # === Hysteresis基线 (无sheetness) ===
    # 官方用0.75作为高阈值
    {"name": "hyst_0.75_0.5", "method": "hysteresis", "t_high": 0.75, "t_low": 0.5},
    {"name": "hyst_0.75_0.4", "method": "hysteresis", "t_high": 0.75, "t_low": 0.4},
    {"name": "hyst_0.70_0.5", "method": "hysteresis", "t_high": 0.70, "t_low": 0.5},
    {"name": "hyst_0.70_0.4", "method": "hysteresis", "t_high": 0.70, "t_low": 0.4},

    # === Sheetness引导的Hysteresis ===
    # 策略: seeds = prob > t_high
    #       candidates = (prob > t_low) & (sheetness > sheet_thresh)
    #       result = 与seeds连通的candidates
    {"name": "sheet_hyst_0.75_0.5_s0.1", "method": "sheetness_hysteresis",
     "t_high": 0.75, "t_low": 0.5, "sheet_thresh": 0.1,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
    {"name": "sheet_hyst_0.75_0.4_s0.1", "method": "sheetness_hysteresis",
     "t_high": 0.75, "t_low": 0.4, "sheet_thresh": 0.1,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
    {"name": "sheet_hyst_0.75_0.5_s0.2", "method": "sheetness_hysteresis",
     "t_high": 0.75, "t_low": 0.5, "sheet_thresh": 0.2,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
    {"name": "sheet_hyst_0.70_0.5_s0.1", "method": "sheetness_hysteresis",
     "t_high": 0.70, "t_low": 0.5, "sheet_thresh": 0.1,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},

    # === Sheetness加权概率后Hysteresis ===
    # 策略: enhanced = prob * (1 + weight * sheetness_norm)
    #       然后在enhanced上做Hysteresis
    {"name": "sheet_weight_hyst_0.6_0.4_w0.5", "method": "sheetness_weighted_hysteresis",
     "t_high": 0.6, "t_low": 0.4, "weight": 0.5,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
    {"name": "sheet_weight_hyst_0.6_0.4_w1.0", "method": "sheetness_weighted_hysteresis",
     "t_high": 0.6, "t_low": 0.4, "weight": 1.0,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
    {"name": "sheet_weight_hyst_0.7_0.5_w0.5", "method": "sheetness_weighted_hysteresis",
     "t_high": 0.7, "t_low": 0.5, "weight": 0.5,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5},
]


# ============================================================
# 滑窗推理
# ============================================================
def get_gaussian_weight(patch_size: int, sigma_scale: float = 1.0 / 8) -> np.ndarray:
    ps = patch_size
    center = ps // 2
    sigma = ps * sigma_scale
    zz, yy, xx = np.meshgrid(
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        indexing='ij'
    )
    gaussian = np.exp(-((zz - center)**2 + (yy - center)**2 + (xx - center)**2) / (2 * sigma**2))
    return gaussian.astype(np.float32)


def _make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts


def sliding_window_inference(model, image, patch_size, stride, batch_size, device, gaussian_weight):
    d, h, w = image.shape
    ps = patch_size
    weighted_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)

    z_starts = _make_starts(d, ps, stride)
    y_starts = _make_starts(h, ps, stride)
    x_starts = _make_starts(w, ps, stride)

    patches, positions = [], []
    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patches.append(image[z:z+ps, y:y+ps, x:x+ps])
                positions.append((z, y, x))

    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i:i+batch_size]
            batch_positions = positions[i:i+batch_size]
            batch_tensor = torch.from_numpy(np.stack(batch_patches)[:, None]).float().to(device)

            with torch.amp.autocast('cuda'):
                logits = model(batch_tensor)
                if isinstance(logits, list):
                    logits = logits[0]

            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            for prob, (z, y, x) in zip(probs, batch_positions):
                weighted_sum[z:z+ps, y:y+ps, x:x+ps] += prob * gaussian_weight
                weight_sum[z:z+ps, y:y+ps, x:x+ps] += gaussian_weight

    return weighted_sum / np.maximum(weight_sum, 1e-8)


# ============================================================
# 后处理方法
# ============================================================
def apply_hysteresis_3d(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """双阈值连通筛选"""
    struct = generate_binary_structure(3, 3)  # 26-connectivity

    strong = prob > t_high
    weak = prob > t_low

    labeled, _ = ndimage.label(weak, structure=struct)
    strong_labels = set(np.unique(labeled[strong])) - {0}

    if not strong_labels:
        return np.zeros_like(prob, dtype=np.uint8)

    result = np.isin(labeled, list(strong_labels))
    return result.astype(np.uint8)


def apply_sheetness_hysteresis(
    prob: np.ndarray,
    t_high: float,
    t_low: float,
    sheet_thresh: float,
    sigmas: List[float],
    alpha: float,
    gamma: float,
) -> np.ndarray:
    """
    Sheetness引导的Hysteresis

    1. seeds = prob > t_high (高置信度种子)
    2. sheetness = Frangi(prob)
    3. candidates = (prob > t_low) & (sheetness_norm > sheet_thresh)
    4. result = 与seeds连通的candidates
    """
    struct = generate_binary_structure(3, 3)

    # 计算sheetness
    sheetness = compute_sheetness_multiscale(
        prob, sigmas=sigmas, alpha=alpha, gamma=gamma, bright_on_dark=True
    )
    if sheetness.max() > 0:
        sheetness_norm = sheetness / sheetness.max()
    else:
        sheetness_norm = sheetness

    # 种子: 高概率区域
    seeds = prob > t_high

    # 候选: 低概率 AND 高sheetness
    candidates = (prob > t_low) & (sheetness_norm > sheet_thresh)

    # 连通筛选: 只保留与seeds连通的candidates
    labeled, _ = ndimage.label(candidates, structure=struct)
    seed_labels = set(np.unique(labeled[seeds])) - {0}

    if not seed_labels:
        return np.zeros_like(prob, dtype=np.uint8)

    result = np.isin(labeled, list(seed_labels))
    return result.astype(np.uint8)


def apply_sheetness_weighted_hysteresis(
    prob: np.ndarray,
    t_high: float,
    t_low: float,
    weight: float,
    sigmas: List[float],
    alpha: float,
    gamma: float,
) -> np.ndarray:
    """
    Sheetness加权概率后做Hysteresis

    1. sheetness = Frangi(prob)
    2. enhanced = prob * (1 + weight * sheetness_norm)  # 增强sheet-like区域
    3. 在enhanced上做Hysteresis
    """
    # 计算sheetness
    sheetness = compute_sheetness_multiscale(
        prob, sigmas=sigmas, alpha=alpha, gamma=gamma, bright_on_dark=True
    )
    if sheetness.max() > 0:
        sheetness_norm = sheetness / sheetness.max()
    else:
        sheetness_norm = sheetness

    # 增强: 高sheetness区域的概率被放大
    enhanced = prob * (1 + weight * sheetness_norm)
    # clip到[0,1]以便阈值有意义
    enhanced = np.clip(enhanced, 0, 1)

    return apply_hysteresis_3d(enhanced, t_high, t_low)


# ============================================================
# 评分函数
# ============================================================
def compute_metrics_worker(args) -> dict:
    vol_id, prob, label, config = args

    method = config.get("method", "threshold")

    if method == "threshold":
        pred_bin = (prob > config["threshold"]).astype(np.uint8)

    elif method == "hysteresis":
        pred_bin = apply_hysteresis_3d(prob, config["t_high"], config["t_low"])

    elif method == "sheetness_hysteresis":
        pred_bin = apply_sheetness_hysteresis(
            prob,
            t_high=config["t_high"],
            t_low=config["t_low"],
            sheet_thresh=config["sheet_thresh"],
            sigmas=config["sigmas"],
            alpha=config["alpha"],
            gamma=config["gamma"],
        )

    elif method == "sheetness_weighted_hysteresis":
        pred_bin = apply_sheetness_weighted_hysteresis(
            prob,
            t_high=config["t_high"],
            t_low=config["t_low"],
            weight=config["weight"],
            sigmas=config["sigmas"],
            alpha=config["alpha"],
            gamma=config["gamma"],
        )

    else:
        pred_bin = (prob > 0.5).astype(np.uint8)

    metrics = compute_all_metrics(pred_bin, label)
    metrics["vol_id"] = vol_id
    metrics["config"] = config["name"]
    return metrics


def compute_all_metrics(pred_bin: np.ndarray, label: np.ndarray) -> dict:
    valid = (label != 2)
    label_bin = (label == 1)
    pred_masked = pred_bin.astype(bool) & valid

    results = {}
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool), label_bin.astype(bool),
            tolerance=2.0, edt_threads=EDT_THREADS,
        )
    except Exception:
        results["surface"] = 0.0

    try:
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8), label_bin.astype(np.uint8),
            connectivity=26, use_union_mask=True,
            score_transform="one_over_one_plus", alpha=0.3,
        )
        results["voi"] = voi_report.voi_score
        results["voi_merge"] = voi_report.voi_merge
        results["voi_split"] = voi_report.voi_split
    except Exception:
        results["voi"] = 0.0
        results["voi_merge"] = np.nan
        results["voi_split"] = np.nan

    try:
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except Exception:
        results["topo"] = 0.0

    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]
    return results


def main():
    timestamp = datetime.now().strftime("%m%d_%H%M")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("Sheetness + Hysteresis Evaluation")
    print(f"{'='*70}")
    print(f"Checkpoint: {Path(CHECKPOINT).name}")
    print(f"Data: {DATA_DIR}")
    print(f"Parallel: {NUM_WORKERS} workers x {EDT_THREADS} EDT threads = {NUM_WORKERS*EDT_THREADS} threads")

    # 加载模型
    print("\nLoading model...")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', 32),
        dropout_prob=hparams.get('dropout_prob', 0.0),
    )

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval().cuda()

    gaussian_weight = get_gaussian_weight(PATCH_SIZE)

    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Validation samples: {len(val_images)}")

    random.seed(RANDOM_SEED)
    indices = random.sample(range(len(val_images)), min(NUM_SAMPLES, len(val_images)))
    selected_images = [val_images[i] for i in indices]
    selected_labels = [val_labels[i] for i in indices]

    # Phase 1: 滑窗推理
    print(f"\n{'='*70}")
    print("Phase 1: Sliding Window Inference")
    print(f"{'='*70}")

    sample_data = []
    for idx, (img_path, lbl_path) in enumerate(zip(selected_images, selected_labels)):
        vol_id = Path(img_path).stem
        prob_cache_path = PROB_CACHE_DIR / f"{vol_id}_prob.npy"

        if prob_cache_path.exists():
            print(f"[{idx+1}/{len(selected_images)}] {vol_id}: cached")
            prob = np.load(prob_cache_path).astype(np.float32)
        else:
            print(f"[{idx+1}/{len(selected_images)}] {vol_id}: inference...")
            image = np.load(img_path).astype(np.float32)
            if image.ndim == 4:
                image = image[0]
            if image.max() > 1.0:
                image = image / 255.0

            prob = sliding_window_inference(model, image, PATCH_SIZE, STRIDE, BATCH_SIZE, "cuda", gaussian_weight)
            np.save(prob_cache_path, prob.astype(np.float16))

        label = np.load(lbl_path).astype(np.uint8)
        if label.ndim == 4:
            label = label[0]

        sample_data.append((vol_id, prob, label))

    torch.cuda.empty_cache()

    # Phase 2: 并行评分
    print(f"\n{'='*70}")
    print("Phase 2: Parallel Scoring")
    print(f"{'='*70}")

    tasks = [(vol_id, prob, label, config) for vol_id, prob, label in sample_data for config in CONFIGS]
    print(f"Total tasks: {len(tasks)} ({len(sample_data)} samples x {len(CONFIGS)} configs)")

    all_results = []
    ctx = get_context('fork')
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:
        futures = {executor.submit(compute_metrics_worker, t): t for t in tasks}
        with tqdm(total=len(futures), desc="Scoring", ncols=80) as pbar:
            for future in as_completed(futures):
                all_results.append(future.result())
                pbar.update(1)

    # Phase 3: 结果
    print(f"\n{'='*70}")
    print("Results")
    print(f"{'='*70}")

    df = pd.DataFrame(all_results)

    # Summary
    print(f"\n{'='*70}")
    print("Summary (sorted by score)")
    print(f"{'='*70}")

    summary = df.groupby('config').agg({
        'score': ['mean', 'std'],
        'topo': 'mean',
        'surface': 'mean',
        'voi': 'mean',
        'voi_merge': 'mean',
        'voi_split': 'mean',
        'dice': 'mean',
    }).round(4)
    summary.columns = ['_'.join(col).strip('_') for col in summary.columns]
    summary = summary.sort_values('score_mean', ascending=False)
    print(summary.to_string())

    csv_path = OUTPUT_DIR / f"sheetness_hyst_eval_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    summary.to_csv(OUTPUT_DIR / f"sheetness_hyst_summary_{timestamp}.csv")
    print(f"\nSaved to: {csv_path}")

    # Best config
    best = summary.index[0]
    baseline_score = summary.loc['baseline_t0.5', 'score_mean'] if 'baseline_t0.5' in summary.index else 0
    print(f"\n{'='*70}")
    print(f"Best: {best}")
    print(f"  Score: {summary.loc[best, 'score_mean']:.4f} (delta={summary.loc[best, 'score_mean']-baseline_score:+.4f} vs baseline_t0.5)")
    print(f"  Topo:  {summary.loc[best, 'topo_mean']:.4f}")
    print(f"  Surf:  {summary.loc[best, 'surface_mean']:.4f}")
    print(f"  VOI:   {summary.loc[best, 'voi_mean']:.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
