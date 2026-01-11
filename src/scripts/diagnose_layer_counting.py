#!/usr/bin/env python3
"""
Layer Counting 准确性验证

对比:
1. Layer Counting 估计的层数 (从上采样后的概率图)
2. GT 的真实连通组件数

推理方式: 同 inference.py (全图方法)
- 读取原始 TIF → 下采样到 160³ → 推理 → 上采样概率图到原始分辨率
- 单 checkpoint, 无 TTA
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, signal
from scipy.ndimage import label, generate_binary_structure
from skimage.feature import structure_tensor
import tifffile

sys.path.insert(0, str(Path(__file__).parent.parent))
from core.models import build_model
from data.dataset import split_sequential

# ==================== 配置 ====================
# 全图训练的模型
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_263_dice_0.5398.ckpt"

# 数据路径
RAW_IMAGE_DIR = "/root/lanyun-tmp/kaggle/data/raw/train_images"
RAW_LABEL_DIR = "/root/lanyun-tmp/kaggle/data/raw/train_labels"
DATA_DIR_160 = "/root/lanyun-tmp/kaggle/data/npy_160"  # 用于获取 val split

# 推理配置 (同 inference.py)
MODEL_INPUT_SIZE = (160, 160, 160)
DEVICE = "cuda"

# Layer Counting 参数
LC_THRESH = 0.3         # 峰值高度阈值 (概率图上)
N_SLICES = 30           # 采样多少个 z slice
N_RAYS_PER_SLICE = 100  # 每个 slice 发射多少条射线
RAY_STEP = 1.0          # 射线采样步长 (原始分辨率)
MIN_PROMINENCE = 0.05   # 峰值检测最小突出度

NUM_SAMPLES = 20
# ==============================================


def dominant_sheet_normal_2d(slice2d, sigma=2.0, thresh=0.3):
    """计算 2D slice 上 sheet 的主法向量 (基于 structure tensor)"""
    mask = slice2d > thresh
    if mask.sum() < 100:
        return None

    Axx, Axy, Ayy = structure_tensor(slice2d.astype(np.float32), sigma=sigma)

    # 聚合所有前景点的 tensor
    Jxx = Axx[mask].sum()
    Jxy = Axy[mask].sum()
    Jyy = Ayy[mask].sum()

    J = np.array([[Jxx, Jxy], [Jxy, Jyy]], dtype=np.float64)

    # 最大特征值对应的特征向量 = 法向量
    vals, vecs = np.linalg.eigh(J)
    normal = vecs[:, np.argmax(vals)]
    normal /= np.linalg.norm(normal)
    return normal


def get_ray_bounds(y0, x0, dy, dx, Y, X):
    """计算射线与图像边界的交点"""
    t_min = -np.inf
    t_max = np.inf

    if abs(dy) < 1e-9:
        if not (0 <= y0 < Y):
            return None
    else:
        t1 = (0 - y0) / dy
        t2 = (Y - 1 - y0) / dy
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))

    if abs(dx) < 1e-9:
        if not (0 <= x0 < X):
            return None
    else:
        t1 = (0 - x0) / dx
        t2 = (X - 1 - x0) / dx
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))

    if t_min > t_max:
        return None
    return t_min, t_max


def count_layers_single_slice(prob_volume, z0, n_rays=50, step=1.0, thresh=0.3, 
                               min_prominence=0.05, seed=None):
    """
    单个 slice 上用多条射线估计层数
    
    在概率图上直接做峰值检测 (不二值化)
    """
    rng = np.random.default_rng(seed)
    Z, Y, X = prob_volume.shape
    slice2d = prob_volume[z0]

    # 计算该 slice 的 sheet 法向量
    normal = dominant_sheet_normal_2d(slice2d, sigma=2.0, thresh=thresh)
    if normal is None:
        return []

    dy, dx = normal
    
    # 从前景区域采样起点
    mask = slice2d > thresh
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return []

    counts = []
    n_rays = min(n_rays, len(coords))
    random_indices = rng.choice(len(coords), size=n_rays, replace=False)

    for idx in random_indices:
        y0, x0 = coords[idx]
        bounds = get_ray_bounds(y0, x0, dy, dx, Y, X)
        if bounds is None:
            continue

        t_start, t_end = bounds
        t_vals = np.arange(t_start, t_end, step)
        if len(t_vals) < 5:
            continue

        # 沿射线采样概率值
        ys = y0 + t_vals * dy
        xs = x0 + t_vals * dx
        zs = np.full_like(t_vals, z0)

        sample_coords = np.stack([zs, ys, xs])
        profile = ndimage.map_coordinates(prob_volume, sample_coords, order=1, 
                                          mode="constant", cval=0.0)

        # 在概率 profile 上找峰值
        peaks, properties = signal.find_peaks(profile, height=thresh, 
                                               prominence=min_prominence)
        if len(peaks) > 0:
            counts.append(len(peaks))

    return counts


def count_layers_multislice(prob_volume, n_slices=30, n_rays_per_slice=100, 
                            step=1.0, thresh=0.3, min_prominence=0.05, seed=42):
    """多 slice 层数估计"""
    rng = np.random.default_rng(seed)
    Z, _, _ = prob_volume.shape

    # 避开边缘
    margin = max(10, Z // 20)
    z_range = np.arange(margin, Z - margin)
    n_slices = min(n_slices, len(z_range))
    z_choices = rng.choice(z_range, size=n_slices, replace=False)

    all_counts = []
    for z0 in z_choices:
        counts = count_layers_single_slice(
            prob_volume, z0, 
            n_rays=n_rays_per_slice, 
            step=step,
            thresh=thresh, 
            min_prominence=min_prominence,
            seed=int(rng.integers(1e9))
        )
        all_counts.extend(counts)

    return all_counts


def estimate_layers_from_prob(prob_volume):
    """Layer Counting 估计层数 (从概率图)"""
    counts = count_layers_multislice(
        prob_volume,
        n_slices=N_SLICES,
        n_rays_per_slice=N_RAYS_PER_SLICE,
        step=RAY_STEP,
        thresh=LC_THRESH,
        min_prominence=MIN_PROMINENCE,
    )
    
    if len(counts) == 0:
        return 0, [], 0, 0
    
    hist = np.bincount(counts)
    mode = hist.argmax()
    median = int(np.median(counts))
    mean = np.mean(counts)
    
    return mode, counts, median, mean


def count_gt_components(label_vol):
    """计算 GT 的连通组件数 (排除 ignore=2)"""
    fg_mask = (label_vol == 1)
    struct = generate_binary_structure(3, 3)  # 26-连通
    labeled, n_cc = label(fg_mask, structure=struct)
    return n_cc


def count_pred_components(prob_volume, threshold=0.5):
    """计算 pred 的连通组件数"""
    pred_bin = (prob_volume > threshold)
    struct = generate_binary_structure(3, 3)
    labeled, n_cc = label(pred_bin, structure=struct)
    return n_cc


def load_model():
    """加载模型"""
    print(f"Loading checkpoint: {Path(CHECKPOINT).name}")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    
    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=32,
        dropout_prob=0.0,
    )
    
    state_dict = {k.replace('model.', ''): v 
                  for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval().to(DEVICE)
    return model


def inference_fullres(model, raw_image_path):
    """
    全图推理 (同 inference.py 方式)
    
    1. 读取原始 TIF
    2. 下采样到 160³
    3. 推理
    4. 上采样概率图到原始分辨率
    
    返回: prob_fullres (原始分辨率的概率图)
    """
    # 读取原始 TIF
    image = tifffile.imread(raw_image_path)  # (D, H, W), uint8
    original_shape = image.shape
    
    # 归一化 + 下采样到 160³
    image_t = torch.from_numpy(image).float().div(255.0).unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
    image_160 = F.interpolate(image_t, size=MODEL_INPUT_SIZE, mode='trilinear', align_corners=False)
    image_160 = image_160.to(DEVICE)
    
    # 推理
    with torch.no_grad():
        logits = model(image_160)
        if isinstance(logits, list):
            logits = logits[0]
        prob_160 = torch.softmax(logits, dim=1)[0, 1]  # (160, 160, 160)
    
    # 上采样到原始分辨率
    prob_160 = prob_160.unsqueeze(0).unsqueeze(0)  # (1,1,160,160,160)
    prob_full = F.interpolate(prob_160, size=original_shape, mode='trilinear', align_corners=False)
    prob_full = prob_full[0, 0].cpu().numpy()  # (D, H, W)
    
    return prob_full, original_shape


def main():
    print(f"\n{'='*80}")
    print("Layer Counting 准确性验证")
    print(f"{'='*80}")
    print(f"Checkpoint:       {Path(CHECKPOINT).name}")
    print(f"推理方式:         全图 (160³ 下采样 → 推理 → 上采样)")
    print(f"Layer Counting:   {N_SLICES} slices × {N_RAYS_PER_SLICE} rays, thresh={LC_THRESH}")
    print(f"{'='*80}\n")

    # 加载模型
    model = load_model()

    # 获取验证集 ID (用 160 数据集的 split)
    _, _, val_images, _ = split_sequential(DATA_DIR_160, val_ratio=0.2)
    val_ids = [Path(p).stem for p in val_images]
    print(f"Validation samples: {len(val_ids)}")
    print(f"Testing first {NUM_SAMPLES} samples...\n")

    # 打印表头
    print(f"{'Vol ID':<15} {'Shape':>10} {'GT CC':>7} {'Pred CC':>8} {'LC Mode':>8} {'LC Med':>7} {'LC-GT':>7} {'Status':<12}")
    print("-" * 95)

    results = []

    for i in range(min(NUM_SAMPLES, len(val_ids))):
        vol_id = val_ids[i]
        
        # 检查文件存在
        raw_img_path = Path(RAW_IMAGE_DIR) / f"{vol_id}.tif"
        raw_lbl_path = Path(RAW_LABEL_DIR) / f"{vol_id}.tif"
        
        if not raw_img_path.exists() or not raw_lbl_path.exists():
            print(f"{vol_id:<15} Files not found, skipping...")
            continue

        # 全图推理 → 上采样概率图
        prob_full, orig_shape = inference_fullres(model, raw_img_path)
        
        # 加载 GT
        gt = tifffile.imread(raw_lbl_path).astype(np.uint8)
        
        # 排除 ignore 区域 (label=2)
        valid_mask = (gt != 2)
        prob_masked = prob_full * valid_mask
        
        # Layer Counting (在概率图上)
        lc_mode, lc_counts, lc_median, lc_mean = estimate_layers_from_prob(prob_masked)
        
        # GT 连通组件数
        gt_cc = count_gt_components(gt)
        
        # Pred 连通组件数 (作为参考)
        pred_cc = count_pred_components(prob_masked, threshold=0.5)
        
        # 对比 Layer Counting vs GT
        diff = lc_mode - gt_cc
        if abs(diff) <= 1:
            status = "✓ CLOSE"
        elif diff < 0:
            status = f"↓ UNDER"
        else:
            status = f"↑ OVER"

        shape_str = f"{orig_shape[0]}³" if orig_shape[0] == orig_shape[1] == orig_shape[2] else str(orig_shape)
        print(f"{vol_id:<15} {shape_str:>10} {gt_cc:>7} {pred_cc:>8} {lc_mode:>8} {lc_median:>7} {diff:>+7} {status:<12}")

        results.append({
            'vol_id': vol_id,
            'shape': orig_shape,
            'gt_cc': gt_cc,
            'pred_cc': pred_cc,
            'lc_mode': lc_mode,
            'lc_median': lc_median,
            'lc_mean': lc_mean,
            'diff': diff,
            'counts': lc_counts,
        })

        torch.cuda.empty_cache()

    # 汇总
    print("-" * 95)
    
    if len(results) == 0:
        print("No samples processed!")
        return
        
    print(f"\n{'='*80}")
    print(f"汇总 ({len(results)} samples)")
    print(f"{'='*80}")
    
    diffs = [r['diff'] for r in results]
    gt_ccs = [r['gt_cc'] for r in results]
    pred_ccs = [r['pred_cc'] for r in results]
    lc_modes = [r['lc_mode'] for r in results]
    
    close_match = sum(1 for d in diffs if abs(d) <= 1)
    under = sum(1 for d in diffs if d < -1)
    over = sum(1 for d in diffs if d > 1)
    
    print(f"\nLayer Counting vs GT CC:")
    print(f"  接近 (|diff|≤1): {close_match}/{len(results)} ({100*close_match/len(results):.1f}%)")
    print(f"  低估 (diff<-1):  {under}")
    print(f"  高估 (diff>1):   {over}")
    print(f"  MAE:             {np.mean(np.abs(diffs)):.2f}")
    print(f"  误差范围:        [{min(diffs)}, {max(diffs)}]")
    
    print(f"\nPred CC vs GT CC:")
    pred_diffs = [p - g for p, g in zip(pred_ccs, gt_ccs)]
    print(f"  MAE:             {np.mean(np.abs(pred_diffs)):.2f}")
    print(f"  误差范围:        [{min(pred_diffs)}, {max(pred_diffs)}]")
    
    print(f"\n统计:")
    print(f"  GT CC:    mean={np.mean(gt_ccs):.1f}, range=[{min(gt_ccs)}, {max(gt_ccs)}]")
    print(f"  Pred CC:  mean={np.mean(pred_ccs):.1f}, range=[{min(pred_ccs)}, {max(pred_ccs)}]")
    print(f"  LC Mode:  mean={np.mean(lc_modes):.1f}, range=[{min(lc_modes)}, {max(lc_modes)}]")


if __name__ == "__main__":
    main()
