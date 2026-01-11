#!/usr/bin/env python3
"""
Kaggle Inference - Full-resolution Sliding Window
批量推理 + 多进程后处理
"""

import os
import sys
import zipfile
import gc
import queue
from pathlib import Path
from threading import Thread, Lock
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure, gaussian_filter
from tqdm import tqdm

# ==================== 配置 ====================
USE_KAGGLE = True
USE_TRAIN_FOR_TEST = False

# Sheetness-guided Hysteresis
SHEETNESS_T_HIGH = 0.75
SHEETNESS_T_LOW = 0.45
SHEETNESS_THRESH = 0.2
SHEETNESS_SIGMAS = [1.0, 1.5, 2.0]
SHEETNESS_ALPHA = 0.5
SHEETNESS_GAMMA = 0.5

# Checkpoint
KAGGLE_CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/2/epoch_183_dice_0.5794.ckpt"
LOCAL_CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/patch160_fullres_f32_0106_1240/checkpoints/epoch_183_dice_0.5794.ckpt"

# 推理配置
INIT_FILTERS = 32
PATCH_SIZE = 160
STRIDE = 80
BATCH_SIZE = 8
NUM_POSTPROCESS_WORKERS = 4
USE_DUAL_GPU = True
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
# Sheetness (内存优化版)
# ============================================================
def _compute_eigenvalues_cardano(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz):
    """Cardano 公式计算特征值 (float32)"""
    I1 = (Hxx + Hyy + Hzz).astype(np.float32)
    I2 = (Hxx * Hyy + Hyy * Hzz + Hxx * Hzz
          - Hxy * Hxy - Hyz * Hyz - Hxz * Hxz).astype(np.float32)
    I3 = (Hxx * (Hyy * Hzz - Hyz * Hyz)
          - Hxy * (Hxy * Hzz - Hyz * Hxz)
          + Hxz * (Hxy * Hyz - Hyy * Hxz)).astype(np.float32)

    I1_3 = I1 / 3.0
    p = I2 - I1 * I1_3
    del I2
    q = 2.0 * I1_3 ** 3 - I1_3 * (I1 * I1_3 * 2 - p) + I3
    del I3

    eps = np.float32(1e-20)
    p = np.minimum(p, -eps)
    sqrt_neg_p_3 = np.sqrt(-p / 3.0)
    del p
    cos_arg = np.clip(q / (2.0 * sqrt_neg_p_3 ** 3 + eps), -1.0, 1.0)
    del q
    theta = np.arccos(cos_arg) / 3.0
    del cos_arg

    two_sqrt = 2.0 * sqrt_neg_p_3
    del sqrt_neg_p_3

    l1 = two_sqrt * np.cos(theta) + I1_3
    l2 = two_sqrt * np.cos(theta - np.float32(2.0943951)) + I1_3
    l3 = two_sqrt * np.cos(theta - np.float32(4.1887902)) + I1_3
    del two_sqrt, theta, I1_3

    abs1, abs2, abs3 = np.abs(l1), np.abs(l2), np.abs(l3)
    lambda1 = np.where(abs1 <= abs2, np.where(abs1 <= abs3, l1, l3), np.where(abs2 <= abs3, l2, l3))
    lambda3 = np.where(abs1 >= abs2, np.where(abs1 >= abs3, l1, l3), np.where(abs2 >= abs3, l2, l3))
    lambda2 = l1 + l2 + l3 - lambda1 - lambda3
    del l1, l2, l3, abs1, abs2, abs3
    return lambda1, lambda2, lambda3


def compute_sheetness_multiscale(volume, sigmas, alpha=0.5, gamma=0.5):
    """多尺度 Sheetness"""
    sheetness = np.zeros_like(volume, dtype=np.float32)
    for sigma in sigmas:
        smoothed = gaussian_filter(volume.astype(np.float32), sigma, mode='nearest')
        gx = np.gradient(smoothed, axis=2)
        gy = np.gradient(smoothed, axis=1)
        gz = np.gradient(smoothed, axis=0)
        del smoothed

        scale = np.float32(sigma ** 2)
        Hxx = np.gradient(gx, axis=2) * scale
        Hxy = np.gradient(gx, axis=1) * scale
        Hxz = np.gradient(gx, axis=0) * scale
        del gx
        Hyy = np.gradient(gy, axis=1) * scale
        Hyz = np.gradient(gy, axis=0) * scale
        del gy
        Hzz = np.gradient(gz, axis=0) * scale
        del gz

        lambda1, lambda2, lambda3 = _compute_eigenvalues_cardano(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz)
        del Hxx, Hxy, Hxz, Hyy, Hyz, Hzz

        eps = np.float32(1e-10)
        abs_lambda3 = np.abs(lambda3) + eps
        Ra = np.abs(lambda2) / abs_lambda3
        Rc = np.abs(2 * lambda3 - lambda2 - lambda1) / abs_lambda3
        del abs_lambda3
        S = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)

        c = np.percentile(S[S > 0], 50) if np.any(S > 0) else 1.0
        c = max(c, eps)

        sheet_sigma = (np.exp(-(Ra ** 2) / (2 * alpha ** 2)) *
                       (1.0 - np.exp(-(Rc ** 2) / (2 * gamma ** 2))) *
                       (1.0 - np.exp(-(S ** 2) / (2 * c ** 2))))
        del Ra, Rc, S
        sheet_sigma[lambda3 > 0] = 0
        del lambda1, lambda2, lambda3

        sheetness = np.maximum(sheetness, sheet_sigma.astype(np.float32))
        del sheet_sigma
        gc.collect()
    return sheetness


def apply_sheetness_hysteresis(prob, t_high, t_low, sheet_thresh, sigmas, alpha, gamma):
    """Sheetness引导的Hysteresis"""
    struct = generate_binary_structure(3, 3)
    sheetness = compute_sheetness_multiscale(prob, sigmas, alpha, gamma)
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
# 推理核心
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
                patches.append(image[z:z + ps, y:y + ps, x:x + ps])
                positions.append((z, y, x))

    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch_patches = patches[i:i + batch_size]
            batch_positions = positions[i:i + batch_size]
            batch_tensor = torch.from_numpy(np.stack(batch_patches)[:, None]).float().to(device)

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
        vol = np.load(path)
    elif path.suffix == '.npz':
        data = np.load(path)
        vol = data[list(data.files)[0]]
    elif path.suffix == '.tif':
        vol = tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported: {path.suffix}")
    if vol.ndim == 4 and vol.shape[0] == 1:
        vol = vol[0]
    if vol.dtype == np.uint8:
        vol = vol.astype(np.float32) / 255.0
    else:
        vol = vol.astype(np.float32)
    return vol


# ============================================================
# 多进程后处理 worker
# ============================================================
def postprocess_worker(args):
    """单个样本的后处理 (在子进程中运行)"""
    frag_id, prob_path, output_path = args
    prob = np.load(prob_path)
    pred = apply_sheetness_hysteresis(
        prob, SHEETNESS_T_HIGH, SHEETNESS_T_LOW, SHEETNESS_THRESH,
        SHEETNESS_SIGMAS, SHEETNESS_ALPHA, SHEETNESS_GAMMA
    )
    tifffile.imwrite(str(output_path), pred)
    os.remove(prob_path)  # 删除临时文件
    return frag_id


def main():
    print("=" * 60)
    print("Inference: Dual GPU + Parallel CPU Postprocess")
    print("=" * 60)

    gaussian_weight = get_gaussian_weight(PATCH_SIZE)

    # 加载模型
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    w = state_dict.get("encoder.conv_init.weight")
    init_filters = int(w.shape[0]) if w is not None else INIT_FILTERS

    model = SegResNetDS(spatial_dims=3, in_channels=1, out_channels=2, init_filters=init_filters, dsdepth=3)
    model.load_state_dict(state_dict)
    model.eval()

    # 双卡设置
    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print("Using 2 GPUs")
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = SegResNetDS(spatial_dims=3, in_channels=1, out_channels=2, init_filters=init_filters, dsdepth=3)
        model_gpu1.load_state_dict(state_dict)
        model_gpu1.to("cuda:1").eval()
    else:
        print("Using 1 GPU")
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = None

    # 扫描文件
    test_files = sorted(list(TEST_DIR.glob("*.tif")) + list(TEST_DIR.glob("*.npy")) + list(TEST_DIR.glob("*.npz")))
    if not test_files:
        print("No test files!")
        return

    if USE_TRAIN_FOR_TEST and len(test_files) > 50:
        test_files = test_files[:50]
    if not USE_KAGGLE and len(test_files) > 6:
        test_files = test_files[:6]

    print(f"Files: {len(test_files)}, Workers: {NUM_POSTPROCESS_WORKERS}")

    prob_cache_dir = OUTPUT_DIR / "prob_cache"
    prob_cache_dir.mkdir(exist_ok=True)

    # ========== 阶段1: 双GPU动态负载均衡推理 ==========
    print("\n[Phase 1] GPU Inference (dynamic load balancing)...")

    postprocess_tasks = []
    task_lock = Lock()
    pbar = None

    def gpu_worker(gpu_id, model_ref, task_queue):
        """GPU worker: 从队列取任务，动态负载均衡"""
        nonlocal pbar
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"

        while True:
            try:
                img_path = task_queue.get(timeout=0.5)
            except queue.Empty:
                break

            frag_id = img_path.stem
            image = load_volume(img_path)
            prob_map = sliding_window_inference(model_ref, image, PATCH_SIZE, STRIDE, BATCH_SIZE, device, gaussian_weight)
            del image

            prob_path = prob_cache_dir / f"{frag_id}_prob.npy"
            np.save(prob_path, prob_map.astype(np.float16))
            del prob_map

            output_path = OUTPUT_DIR / f"{frag_id}.tif"
            with task_lock:
                postprocess_tasks.append((frag_id, str(prob_path), str(output_path)))
                if pbar:
                    pbar.update(1)

            gc.collect()
            torch.cuda.empty_cache()
            task_queue.task_done()

    task_queue = queue.Queue()
    for f in test_files:
        task_queue.put(f)

    pbar = tqdm(total=len(test_files), desc="GPU Inference")

    if model_gpu1 is not None:
        threads = [
            Thread(target=gpu_worker, args=(0, model_gpu0, task_queue), daemon=True),
            Thread(target=gpu_worker, args=(1, model_gpu1, task_queue), daemon=True),
        ]
    else:
        threads = [Thread(target=gpu_worker, args=(0, model_gpu0, task_queue), daemon=True)]

    for t in threads:
        t.start()
    task_queue.join()
    pbar.close()

    # ========== 阶段2: CPU多进程后处理 ==========
    print(f"\n[Phase 2] CPU Postprocess ({NUM_POSTPROCESS_WORKERS} workers)...")

    predictions = []
    with Pool(NUM_POSTPROCESS_WORKERS) as pool:
        for frag_id in tqdm(pool.imap_unordered(postprocess_worker, postprocess_tasks),
                           total=len(postprocess_tasks), desc="Postprocess"):
            predictions.append(f"{frag_id}.tif")

    import shutil
    shutil.rmtree(prob_cache_dir, ignore_errors=True)

    # ========== 打包 ==========
    print("\n[Phase 3] Creating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename in predictions:
            file_path = OUTPUT_DIR / filename
            zipf.write(file_path, filename)
            if USE_KAGGLE:
                file_path.unlink()

    print(f"Done! {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
