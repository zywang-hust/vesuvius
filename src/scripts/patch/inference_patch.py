#!/usr/bin/env python3
"""
Kaggle Inference - Full-resolution Sliding Window

特点:
- 原始分辨率推理（320³/256³/384³自适应）
- Sliding window (160³ patches, stride=80, 50% overlap)
- Gaussian weighting (nnU-Net风格)
- 双GPU并行
- Sheetness-guided Hysteresis 后处理 (Cardano优化)
"""

import os
import sys
import zipfile
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure, gaussian_filter
from tqdm import tqdm

# ==================== 配置 ====================
USE_KAGGLE = True
USE_TRAIN_FOR_TEST = False
USE_DUAL_GPU = True

# Sheetness-guided Hysteresis (最佳配置)
SHEETNESS_T_HIGH = 0.75
SHEETNESS_T_LOW = 0.45
SHEETNESS_THRESH = 0.2
SHEETNESS_SIGMAS = [1.0, 1.5, 2.0]
SHEETNESS_ALPHA = 0.5
SHEETNESS_GAMMA = 0.5

# Checkpoint路径
KAGGLE_CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/2/epoch_183_dice_0.5794.ckpt"
LOCAL_CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/patch160_fullres_f32_0106_1240/checkpoints/epoch_183_dice_0.5794.ckpt"

# 模型配置
INIT_FILTERS = 32

# 推理配置
PATCH_SIZE = 160
STRIDE = 80
BATCH_SIZE = 8
# ================================================

# 路径配置
if USE_KAGGLE:
    DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
    CHECKPOINT = KAGGLE_CHECKPOINT
    OUTPUT_DIR = Path("/kaggle/working")
    TEST_DIR = DATA_DIR / ("train_images" if USE_TRAIN_FOR_TEST else "test_images")
    os.system("pip install -q monai tifffile")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    DATA_DIR = Path("../data")
    CHECKPOINT = LOCAL_CHECKPOINT
    TEST_DIR = DATA_DIR / "npy_fullres" / "images"
    OUTPUT_DIR = Path("../outputs/inference_fullres")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import tifffile
from monai.networks.nets import SegResNetDS


# ============================================================
# Cardano 优化的 Sheetness 计算
# ============================================================
def _compute_eigenvalues_cardano(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz):
    """使用 Cardano 公式计算 3x3 对称矩阵特征值（纯向量化，无循环）"""
    # 矩阵不变量
    I1 = Hxx + Hyy + Hzz  # trace
    I2 = (Hxx * Hyy + Hyy * Hzz + Hxx * Hzz
          - Hxy * Hxy - Hyz * Hyz - Hxz * Hxz)
    I3 = (Hxx * (Hyy * Hzz - Hyz * Hyz)
          - Hxy * (Hxy * Hzz - Hyz * Hxz)
          + Hxz * (Hxy * Hyz - Hyy * Hxz))  # det

    # 转换为 depressed cubic: t³ + pt + q = 0
    # λ = t + I1/3
    I1_3 = I1 / 3.0
    p = I2 - I1 * I1_3
    q = 2.0 * I1_3 ** 3 - I1_3 * I2 + I3

    # 对称矩阵保证三个实根，使用三角函数解法
    eps = 1e-30
    p = np.minimum(p, -eps)  # p <= 0 for real symmetric matrix

    sqrt_neg_p_3 = np.sqrt(-p / 3.0)
    cos_arg = q / (2.0 * sqrt_neg_p_3 ** 3 + eps)
    cos_arg = np.clip(cos_arg, -1.0, 1.0)
    theta = np.arccos(cos_arg) / 3.0

    two_sqrt = 2.0 * sqrt_neg_p_3
    lambda1 = two_sqrt * np.cos(theta) + I1_3
    lambda2 = two_sqrt * np.cos(theta - 2.0 * np.pi / 3.0) + I1_3
    lambda3 = two_sqrt * np.cos(theta - 4.0 * np.pi / 3.0) + I1_3

    # 按绝对值排序: |λ₁| ≤ |λ₂| ≤ |λ₃|
    shape = Hxx.shape
    lambdas = np.stack([lambda1.ravel(), lambda2.ravel(), lambda3.ravel()], axis=-1)  # (N, 3)
    abs_lambdas = np.abs(lambdas)
    sort_idx = np.argsort(abs_lambdas, axis=-1)
    row_idx = np.arange(lambdas.shape[0])[:, None]
    sorted_lambdas = lambdas[row_idx, sort_idx]

    return (sorted_lambdas[:, 0].reshape(shape),
            sorted_lambdas[:, 1].reshape(shape),
            sorted_lambdas[:, 2].reshape(shape))


def compute_sheetness_multiscale(volume, sigmas, alpha=0.5, gamma=0.5):
    """多尺度 Sheetness (Cardano 优化)"""
    sheetness = np.zeros_like(volume, dtype=np.float64)

    for sigma in sigmas:
        # Hessian
        smoothed = gaussian_filter(volume.astype(np.float64), sigma, mode='nearest')
        gx = np.gradient(smoothed, axis=2)
        gy = np.gradient(smoothed, axis=1)
        gz = np.gradient(smoothed, axis=0)

        scale = sigma ** 2
        Hxx = np.gradient(gx, axis=2) * scale
        Hxy = np.gradient(gx, axis=1) * scale
        Hxz = np.gradient(gx, axis=0) * scale
        Hyy = np.gradient(gy, axis=1) * scale
        Hyz = np.gradient(gy, axis=0) * scale
        Hzz = np.gradient(gz, axis=0) * scale

        # Cardano 特征值
        lambda1, lambda2, lambda3 = _compute_eigenvalues_cardano(
            Hxx, Hxy, Hxz, Hyy, Hyz, Hzz
        )

        # Sheetness
        eps = 1e-10
        abs_lambda3 = np.abs(lambda3) + eps
        Ra = np.abs(lambda2) / abs_lambda3
        Rc = np.abs(2 * lambda3 - lambda2 - lambda1) / abs_lambda3
        S = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)

        c = np.percentile(S[S > 0], 50) if np.any(S > 0) else 1.0
        c = max(c, eps)

        sheet_sigma = (np.exp(-(Ra ** 2) / (2 * alpha ** 2)) *
                       (1.0 - np.exp(-(Rc ** 2) / (2 * gamma ** 2))) *
                       (1.0 - np.exp(-(S ** 2) / (2 * c ** 2))))
        sheet_sigma[lambda3 > 0] = 0

        sheetness = np.maximum(sheetness, sheet_sigma)

    return sheetness


def apply_sheetness_hysteresis(prob, t_high, t_low, sheet_thresh, sigmas, alpha, gamma):
    """Sheetness引导的Hysteresis"""
    struct = generate_binary_structure(3, 3)

    sheetness = compute_sheetness_multiscale(prob, sigmas, alpha, gamma)
    sheetness_norm = sheetness / sheetness.max() if sheetness.max() > 0 else sheetness

    seeds = prob > t_high
    candidates = (prob > t_low) & (sheetness_norm > sheet_thresh)

    labeled, _ = ndimage.label(candidates, structure=struct)
    seed_labels = set(np.unique(labeled[seeds])) - {0}

    if not seed_labels:
        return np.zeros_like(prob, dtype=np.uint8)

    return np.isin(labeled, list(seed_labels)).astype(np.uint8)


# ============================================================
# 推理核心
# ============================================================
def get_gaussian_weight(patch_size, sigma_scale=1.0 / 8):
    """生成3D高斯权重图"""
    ps = patch_size
    center = ps // 2
    sigma = ps * sigma_scale
    zz, yy, xx = np.meshgrid(
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        np.arange(ps, dtype=np.float32),
        indexing='ij'
    )
    gaussian = np.exp(
        -((zz - center) ** 2 + (yy - center) ** 2 + (xx - center) ** 2) / (2 * sigma ** 2)
    )
    return gaussian


def _make_starts(dim, patch_size, stride):
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts


def sliding_window_inference(model, image, patch_size, stride, batch_size, device, gaussian_weight):
    """Sliding window inference with Gaussian weighting"""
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
                patches.append(image[z:z + ps, y:y + ps, x:x + ps])
                positions.append((z, y, x))

    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i:i + batch_size]
            batch_positions = positions[i:i + batch_size]

            batch_tensor = torch.from_numpy(
                np.stack(batch_patches)[:, None, :, :, :]
            ).float().to(device)

            with torch.amp.autocast('cuda'):
                logits = model(batch_tensor)
                if isinstance(logits, list):
                    logits = logits[0]

            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            for prob, (z, y, x) in zip(probs, batch_positions):
                weighted_sum[z:z + ps, y:y + ps, x:x + ps] += prob * gaussian_weight
                weight_sum[z:z + ps, y:y + ps, x:x + ps] += gaussian_weight

    return weighted_sum / np.maximum(weight_sum, 1e-8)


def load_volume(path):
    if path.suffix == '.npy':
        return np.load(path)
    elif path.suffix == '.npz':
        data = np.load(path)
        return data[list(data.files)[0]]
    elif path.suffix == '.tif':
        return tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def inference_single(model, image_path, device, gaussian_weight):
    """单样本推理"""
    image = load_volume(image_path)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]

    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)

    prob_map = sliding_window_inference(
        model, image, PATCH_SIZE, STRIDE, BATCH_SIZE, device, gaussian_weight
    )

    pred = apply_sheetness_hysteresis(
        prob_map,
        t_high=SHEETNESS_T_HIGH,
        t_low=SHEETNESS_T_LOW,
        sheet_thresh=SHEETNESS_THRESH,
        sigmas=SHEETNESS_SIGMAS,
        alpha=SHEETNESS_ALPHA,
        gamma=SHEETNESS_GAMMA,
    )

    return pred


def main():
    print("=" * 60)
    print("Full-Resolution Sliding Window Inference (Cardano optimized)")
    print("=" * 60)
    print(f"Sheetness Hysteresis: t_high={SHEETNESS_T_HIGH}, t_low={SHEETNESS_T_LOW}, sheet_thresh={SHEETNESS_THRESH}")

    gaussian_weight = get_gaussian_weight(PATCH_SIZE)

    # 加载模型
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}

    w = state_dict.get("encoder.conv_init.weight")
    init_filters = int(w.shape[0]) if w is not None else INIT_FILTERS

    model = SegResNetDS(
        spatial_dims=3, in_channels=1, out_channels=2,
        init_filters=init_filters, dsdepth=3,
    )
    model.load_state_dict(state_dict)
    model.eval()

    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print("Using 2 GPUs")
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = SegResNetDS(
            spatial_dims=3, in_channels=1, out_channels=2,
            init_filters=init_filters, dsdepth=3,
        )
        model_gpu1.load_state_dict(state_dict)
        model_gpu1 = model_gpu1.to("cuda:1")
        model_gpu1.eval()
    else:
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = None

    # 扫描文件
    test_files = sorted(list(TEST_DIR.glob("*.tif")) +
                       list(TEST_DIR.glob("*.npy")) +
                       list(TEST_DIR.glob("*.npz")))

    if not test_files:
        print("No test files found!")
        return

    print(f"Found {len(test_files)} files")

    if not USE_KAGGLE and len(test_files) > 6:
        test_files = test_files[:6]

    # 推理
    all_results = []
    if model_gpu1 is not None:
        from concurrent.futures import ThreadPoolExecutor
        import gc

        def process_on_gpu(gpu_id, files):
            torch.cuda.set_device(gpu_id)
            m = model_gpu0 if gpu_id == 0 else model_gpu1
            device = f"cuda:{gpu_id}"
            results = []
            for img_path in tqdm(files, desc=f"GPU{gpu_id}", position=gpu_id):
                pred = inference_single(m, img_path, device, gaussian_weight)
                results.append((img_path.stem, pred))
                gc.collect()
            return results

        mid = len(test_files) // 2
        with ThreadPoolExecutor(max_workers=2) as executor:
            future0 = executor.submit(process_on_gpu, 0, test_files[:mid])
            future1 = executor.submit(process_on_gpu, 1, test_files[mid:])
            all_results = future0.result() + future1.result()
    else:
        for img_path in tqdm(test_files, desc="Inference"):
            pred = inference_single(model_gpu0, img_path, "cuda:0", gaussian_weight)
            all_results.append((img_path.stem, pred))

    # 保存
    print("Saving predictions...")
    predictions = []
    for frag_id, pred in all_results:
        output_path = OUTPUT_DIR / f"{frag_id}.tif"
        tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

    # 打包
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename in predictions:
            file_path = OUTPUT_DIR / filename
            zipf.write(file_path, filename)
            if USE_KAGGLE:
                file_path.unlink()

    print(f"Submission saved: {zip_path}")
    print(f"Size: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
