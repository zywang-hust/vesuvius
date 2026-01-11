#!/usr/bin/env python3
"""
Sheetness 后处理评估脚本 (使用原版 sheetness.py)
"""

import sys
import gc
import random
from pathlib import Path
from datetime import datetime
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
NUM_SAMPLES = 100
RANDOM_SEED = 42

# 并行配置
NUM_WORKERS = 52
EDT_THREADS = 4

# Sheetness 参数
SHEETNESS_T_HIGH = 0.75
SHEETNESS_T_LOW = 0.45
SHEETNESS_THRESH = 0.2
SHEETNESS_SIGMAS = [1.0, 1.5, 2.0]
SHEETNESS_ALPHA = 0.5
SHEETNESS_GAMMA = 0.5


def apply_sheetness_hysteresis(prob, t_high, t_low, sheet_thresh, sigmas, alpha, gamma):
    """Sheetness引导的Hysteresis (使用原版 float64 sheetness)"""
    struct = generate_binary_structure(3, 3)
    sheetness = compute_sheetness_multiscale(prob, sigmas, alpha, gamma, bright_on_dark=True)
    sheetness_norm = sheetness / sheetness.max() if sheetness.max() > 0 else sheetness
    del sheetness

    seeds = prob > t_high
    candidates = (prob > t_low) & (sheetness_norm > sheet_thresh)
    del sheetness_norm

    labeled, _ = ndimage.label(candidates, structure=struct)
    del candidates
    seed_labels = set(np.unique(labeled[seeds])) - {0}
    del seeds

    if not seed_labels:
        return np.zeros_like(prob, dtype=np.uint8)
    result = np.isin(labeled, list(seed_labels)).astype(np.uint8)
    del labeled
    gc.collect()
    return result


# ============================================================
# 滑窗推理
# ============================================================
def get_gaussian_weight(patch_size, sigma_scale=1.0 / 8):
    ps = patch_size
    center = ps // 2
    sigma = ps * sigma_scale
    zz, yy, xx = np.meshgrid(
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        indexing='ij'
    )
    return np.exp(-((zz - center)**2 + (yy - center)**2 + (xx - center)**2) / (2 * sigma**2))


def _make_starts(dim, patch_size, stride):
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
# 评分函数
# ============================================================
def compute_metrics_worker(args):
    vol_id, prob, label = args

    pred_bin = apply_sheetness_hysteresis(
        prob, SHEETNESS_T_HIGH, SHEETNESS_T_LOW, SHEETNESS_THRESH,
        SHEETNESS_SIGMAS, SHEETNESS_ALPHA, SHEETNESS_GAMMA
    )

    valid = (label != 2)
    label_bin = (label == 1)
    pred_masked = pred_bin.astype(bool) & valid

    results = {"vol_id": vol_id}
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
    print("Sheetness Evaluation (Cardano optimized)")
    print(f"{'='*70}")
    print(f"Checkpoint: {Path(CHECKPOINT).name}")
    print(f"Data: {DATA_DIR}")
    print(f"Params: t_high={SHEETNESS_T_HIGH}, t_low={SHEETNESS_T_LOW}, sheet_thresh={SHEETNESS_THRESH}")
    print(f"Parallel: {NUM_WORKERS} workers x {EDT_THREADS} EDT threads")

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

    print(f"Total tasks: {len(sample_data)}")

    all_results = []
    ctx = get_context('fork')
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:
        futures = {executor.submit(compute_metrics_worker, t): t for t in sample_data}
        with tqdm(total=len(futures), desc="Scoring", ncols=80) as pbar:
            for future in as_completed(futures):
                all_results.append(future.result())
                pbar.update(1)

    # Phase 3: 结果
    print(f"\n{'='*70}")
    print("Results")
    print(f"{'='*70}")

    df = pd.DataFrame(all_results)

    print(f"\nMean metrics over {len(df)} samples:")
    print(f"  Score:   {df['score'].mean():.4f} ± {df['score'].std():.4f}")
    print(f"  Topo:    {df['topo'].mean():.4f}")
    print(f"  Surface: {df['surface'].mean():.4f}")
    print(f"  VOI:     {df['voi'].mean():.4f}")
    print(f"  Dice:    {df['dice'].mean():.4f}")

    csv_path = OUTPUT_DIR / f"sheetness_eval_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved to: {csv_path}")


if __name__ == "__main__":
    main()
