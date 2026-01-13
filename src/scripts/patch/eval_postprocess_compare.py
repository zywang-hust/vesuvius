#!/usr/bin/env python3
"""
后处理方法对比评估脚本

对比三种后处理方案:
- A: 简单阈值 (prob > 0.5)
- B: Hysteresis (t_high=0.7, t_low=0.5)
- C: Meijering (中心 Meijering + 边缘简单阈值)

使用全部数据后 10% 作为测试样本
"""

import sys
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy import ndimage
from scipy.ndimage import generate_binary_structure
from skimage.filters import meijering

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from monai.networks.nets import SegResNetDS


# ==================== 配置 ====================
CHECKPOINT = "epoch_180_dice_0.5895.ckpt"

DATA_DIR = Path(__file__).parent / "../../../data/npy_fullres"
OUTPUT_DIR = Path(__file__).parent / "../../../outputs/postprocess_compare"
PROB_CACHE_DIR = OUTPUT_DIR / "prob_cache"

# 滑窗推理配置 (对齐 inference_patch.py)
PATCH_SIZE = 192
STRIDE = 96
BATCH_SIZE = 4

# 样本选择: 全部数据后 10%
TEST_RATIO = 0.10

# 并行配置 (对齐 eval_sheetness.py)
NUM_WORKERS = 52
EDT_THREADS = 4

# 后处理参数
# A: 简单阈值
SIMPLE_THRESH = 0.5

# B: Hysteresis
HYST_HIGH = 0.70
HYST_LOW = 0.50

# C: Meijering (对齐参考 notebook)
MEIJ_SIGMAS = range(1, 4)  # [1, 2, 3]
MEIJ_PADDING = 20
MEIJ_MARGIN = 50  # 中心区域边距
MEIJ_TUBE_THRESH = 0.1  # Meijering 输出阈值
MEIJ_EDGE_THRESH = 0.8  # 边缘简单阈值
# =============================================


def get_gaussian_weight(patch_size: int, sigma_scale: float = 0.125) -> np.ndarray:
    """生成 3D 高斯权重"""
    center = patch_size // 2
    sigma = patch_size * sigma_scale
    coords = np.arange(patch_size, dtype=np.float32) - center
    g1d = np.exp(-coords**2 / (2 * sigma**2))
    return np.einsum('i,j,k->ijk', g1d, g1d, g1d).astype(np.float32)


def make_starts(dim: int, patch_size: int, stride: int) -> list:
    """计算滑窗起始位置"""
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts


def sliding_window_inference(model, image: np.ndarray, device: str, gaussian: np.ndarray) -> np.ndarray:
    """滑窗推理，返回概率图"""
    d, h, w = image.shape
    ps = PATCH_SIZE

    weighted_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)

    z_starts = make_starts(d, ps, STRIDE)
    y_starts = make_starts(h, ps, STRIDE)
    x_starts = make_starts(w, ps, STRIDE)

    patches, positions = [], []
    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patches.append(image[z:z+ps, y:y+ps, x:x+ps])
                positions.append((z, y, x))

    with torch.no_grad():
        for i in range(0, len(patches), BATCH_SIZE):
            batch_patches = patches[i:i+BATCH_SIZE]
            batch_positions = positions[i:i+BATCH_SIZE]

            batch_tensor = torch.from_numpy(
                np.stack(batch_patches)[:, None]
            ).float().to(device)

            with torch.amp.autocast('cuda'):
                logits = model(batch_tensor)
                if isinstance(logits, list):
                    logits = logits[0]

            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            for prob, (z, y, x) in zip(probs, batch_positions):
                weighted_sum[z:z+ps, y:y+ps, x:x+ps] += prob * gaussian
                weight_sum[z:z+ps, y:y+ps, x:x+ps] += gaussian

    return weighted_sum / np.maximum(weight_sum, 1e-8)


# ==================== 后处理方法 ====================

def postprocess_simple(prob: np.ndarray) -> np.ndarray:
    """A: 简单阈值"""
    return (prob > SIMPLE_THRESH).astype(np.uint8)


def postprocess_hysteresis(prob: np.ndarray) -> np.ndarray:
    """B: Hysteresis 双阈值"""
    struct = generate_binary_structure(3, 3)
    strong = prob > HYST_HIGH
    weak = prob > HYST_LOW

    labeled, _ = ndimage.label(weak, structure=struct)
    strong_labels = set(np.unique(labeled[strong])) - {0}

    return np.isin(labeled, list(strong_labels)).astype(np.uint8)


def apply_meijering_slice_safe(img_slice: np.ndarray) -> np.ndarray:
    """对单个 2D 切片应用 Meijering 滤波 (对齐参考 notebook)"""
    padded = np.pad(img_slice, MEIJ_PADDING, mode='reflect')
    filtered = meijering(padded, sigmas=MEIJ_SIGMAS, black_ridges=False)
    filtered = filtered[MEIJ_PADDING:-MEIJ_PADDING, MEIJ_PADDING:-MEIJ_PADDING]
    return filtered


def postprocess_meijering(prob: np.ndarray) -> np.ndarray:
    """
    C: Meijering (对齐参考 notebook)

    - 中心区域: Meijering 归一化后阈值
    - 边缘区域: 简单阈值
    """
    d, h, w = prob.shape
    margin = MEIJ_MARGIN
    mask3d = np.zeros((d, h, w), dtype=bool)

    # 判断是否有有效的中心区域
    has_center = (margin > 0) and (margin < h // 2) and (margin < w // 2)

    for z in range(d):
        prob_slice = prob[z]

        # 默认: 边缘用简单阈值
        slice_mask = prob_slice > MEIJ_EDGE_THRESH

        # 中心区域用 Meijering
        if has_center:
            tubeness = apply_meijering_slice_safe(prob_slice)
            if tubeness.max() > 0:
                tubeness = tubeness / tubeness.max()

            # 只替换中心区域
            slice_mask[margin:-margin, margin:-margin] = (
                tubeness[margin:-margin, margin:-margin] > MEIJ_TUBE_THRESH
            )

        mask3d[z] = slice_mask

    return mask3d.astype(np.uint8)


# ==================== 指标计算 ====================

def compute_metrics(pred_bin: np.ndarray, label: np.ndarray, vol_id: str, config_name: str) -> dict:
    """计算单个样本的所有指标"""
    valid = (label != 2)
    label_bin = (label == 1)
    pred_masked = pred_bin.astype(bool) & valid

    results = {
        "vol_id": vol_id,
        "config": config_name,
    }

    # Dice
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    # Surface Dice
    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except Exception:
        results["surface"] = 0.0

    # VOI
    try:
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8),
            label_bin.astype(np.uint8),
            connectivity=26,
            use_union_mask=True,
            score_transform="one_over_one_plus",
            alpha=0.3,
        )
        results["voi"] = voi_report.voi_score
        results["voi_merge"] = voi_report.voi_merge
        results["voi_split"] = voi_report.voi_split
    except Exception:
        results["voi"] = 0.0
        results["voi_merge"] = np.nan
        results["voi_split"] = np.nan

    # TopoScore
    try:
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except Exception:
        results["topo"] = 0.0

    # Final Score
    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]

    return results


def compute_single_config_worker(args):
    """并行 worker: 对一个 (样本, 配置) 组合计算指标"""
    vol_id, prob, label, config_name = args

    if config_name == "A_simple":
        pred = postprocess_simple(prob)
    elif config_name == "B_hysteresis":
        pred = postprocess_hysteresis(prob)
    elif config_name == "C_meijering":
        pred = postprocess_meijering(prob)
    else:
        raise ValueError(f"Unknown config: {config_name}")

    return compute_metrics(pred, label, vol_id, config_name)


def get_test_samples(data_dir: Path, test_ratio: float = 0.1):
    """获取后 10% 的样本"""
    import pickle

    class_loc_path = data_dir / "class_locations.pkl"
    if not class_loc_path.exists():
        raise FileNotFoundError(f"class_locations.pkl not found: {class_loc_path}")

    with open(class_loc_path, "rb") as f:
        class_locations = pickle.load(f)

    all_vol_ids = sorted(class_locations.keys())
    n_total = len(all_vol_ids)
    n_test = max(1, int(n_total * test_ratio))

    # 后 10%
    test_vol_ids = all_vol_ids[-n_test:]

    print(f"Total samples: {n_total}")
    print(f"Test samples (last {test_ratio*100:.0f}%): {n_test}")

    return test_vol_ids


def main():
    if not CHECKPOINT:
        print("ERROR: CHECKPOINT 未设置，请填入模型路径")
        return

    timestamp = datetime.now().strftime("%m%d_%H%M")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("后处理方法对比评估")
    print(f"{'='*70}")
    print(f"Checkpoint: {Path(CHECKPOINT).name}")
    print(f"Data: {DATA_DIR}")
    print(f"Patch: {PATCH_SIZE}³, Stride: {STRIDE}")
    print(f"Test Ratio: {TEST_RATIO*100:.0f}% (后 {TEST_RATIO*100:.0f}%)")
    print(f"\n后处理配置:")
    print(f"  A: Simple threshold > {SIMPLE_THRESH}")
    print(f"  B: Hysteresis (high={HYST_HIGH}, low={HYST_LOW})")
    print(f"  C: Meijering (margin={MEIJ_MARGIN}, tube_thresh={MEIJ_TUBE_THRESH}, edge_thresh={MEIJ_EDGE_THRESH})")
    print(f"{'='*70}")

    # 加载模型
    print("\nLoading model...")
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}

    hparams = ckpt.get('hyper_parameters', {})
    init_filters = hparams.get('init_filters', 32)

    model = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=init_filters,
        dsdepth=3,
    )
    model.load_state_dict(state_dict)
    model.eval().cuda()

    gaussian = get_gaussian_weight(PATCH_SIZE)

    # 获取测试样本
    data_dir = Path(DATA_DIR)
    test_vol_ids = get_test_samples(data_dir, TEST_RATIO)

    # Phase 1: 滑窗推理
    print(f"\n{'='*70}")
    print("Phase 1: 滑窗推理")
    print(f"{'='*70}")

    sample_data = []
    for idx, vol_id in enumerate(test_vol_ids):
        prob_cache_path = PROB_CACHE_DIR / f"{vol_id}_prob.npy"

        if prob_cache_path.exists():
            print(f"[{idx+1}/{len(test_vol_ids)}] {vol_id}: cached")
            prob = np.load(prob_cache_path).astype(np.float32)
        else:
            print(f"[{idx+1}/{len(test_vol_ids)}] {vol_id}: inference...")

            image = np.load(data_dir / "images" / f"{vol_id}.npy").astype(np.float32)
            if image.ndim == 4:
                image = image[0]
            if image.max() > 1.0:
                image = image / 255.0

            prob = sliding_window_inference(model, image, "cuda", gaussian)
            np.save(prob_cache_path, prob.astype(np.float16))

        label = np.load(data_dir / "labels" / f"{vol_id}.npy").astype(np.uint8)
        if label.ndim == 4:
            label = label[0]

        sample_data.append((vol_id, prob, label))

    torch.cuda.empty_cache()

    # Phase 2: 并行评估
    print(f"\n{'='*70}")
    print("Phase 2: 并行评估 (3 configs × {} samples = {} tasks)".format(
        len(sample_data), len(sample_data) * 3))
    print(f"Parallel: {NUM_WORKERS} workers × {EDT_THREADS} EDT threads")
    print(f"{'='*70}")

    # 拆分任务: 每个 (样本, 配置) 组合是一个独立任务
    tasks = []
    for vol_id, prob, label in sample_data:
        for config_name in ["A_simple", "B_hysteresis", "C_meijering"]:
            tasks.append((vol_id, prob, label, config_name))

    all_results = []
    ctx = get_context('fork')
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:
        futures = {executor.submit(compute_single_config_worker, t): t for t in tasks}
        with tqdm(total=len(futures), desc="Evaluating", ncols=80) as pbar:
            for future in as_completed(futures):
                all_results.append(future.result())
                pbar.update(1)

    # Phase 3: 结果汇总
    print(f"\n{'='*70}")
    print("Results")
    print(f"{'='*70}")

    df = pd.DataFrame(all_results)

    # 按 config 分组汇总
    summary = df.groupby('config').agg({
        'dice': 'mean',
        'topo': 'mean',
        'surface': 'mean',
        'voi': 'mean',
        'score': 'mean',
        'voi_merge': 'mean',
        'voi_split': 'mean',
    }).round(4)

    summary = summary.sort_values('score', ascending=False)

    print("\n" + "=" * 90)
    print(f"{'Config':<15} {'Dice':>8} {'Topo':>8} {'Surface':>8} {'VOI':>8} {'Score':>8} | {'Merge':>8} {'Split':>8}")
    print("=" * 90)
    for config in summary.index:
        row = summary.loc[config]
        print(f"{config:<15} {row['dice']:8.4f} {row['topo']:8.4f} {row['surface']:8.4f} {row['voi']:8.4f} {row['score']:8.4f} | {row['voi_merge']:8.4f} {row['voi_split']:8.4f}")
    print("=" * 90)

    # 保存详细结果
    csv_path = OUTPUT_DIR / f"postprocess_compare_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed results: {csv_path}")

    # 保存汇总
    summary_path = OUTPUT_DIR / f"postprocess_summary_{timestamp}.csv"
    summary.to_csv(summary_path)
    print(f"Summary: {summary_path}")

    # 最佳配置
    best_config = summary.index[0]
    best_score = summary.loc[best_config, 'score']
    baseline_score = summary.loc['A_simple', 'score'] if 'A_simple' in summary.index else 0

    print(f"\n{'='*70}")
    print(f"Best: {best_config} (Score={best_score:.4f})")
    print(f"vs Baseline: {(best_score - baseline_score)*100:+.2f}%")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
