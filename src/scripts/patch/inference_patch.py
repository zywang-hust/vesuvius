#!/usr/bin/env python3
"""
Kaggle Inference - Full-resolution Sliding Window (完全对齐训练方式)

特点:
- 原始分辨率推理（320³/256³/384³自适应）
- Sliding window (160³ patches, stride=80, 50% overlap)
- Gaussian weighting (nnU-Net风格)
- 双GPU并行
- 无TTA（速度优化）
- 后处理：Sheetness-guided Hysteresis (与eval_sheetness.py完全等价)
"""

import os
import sys
import zipfile
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
from tqdm import tqdm

# Optional dependency for postprocessing
try:
    from scipy import ndimage
    from scipy.ndimage import generate_binary_structure
except Exception as e:
    ndimage = None
    generate_binary_structure = None
    _SCIPY_IMPORT_ERROR = e

# ==================== 手动配置 ====================
USE_KAGGLE = True              # True=Kaggle环境, False=本地测试
USE_TRAIN_FOR_TEST = False    # True=用train测试, False=用test提交
USE_DUAL_GPU = True            # True=双GPU并行, False=单GPU

# 后处理配置（默认关闭）
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# Sheetness-guided Hysteresis (最佳配置，与eval_sheetness.py完全一致)
SHEETNESS_HYSTERESIS_ENABLED = True
SHEETNESS_T_HIGH = 0.75
SHEETNESS_T_LOW = 0.45
SHEETNESS_THRESH = 0.2
SHEETNESS_SIGMAS = [1.0, 1.5, 2.0]
SHEETNESS_ALPHA = 0.5
SHEETNESS_GAMMA = 0.5

# 备用: 纯Hysteresis (无sheetness)
HYSTERESIS_ENABLED = False  # 关闭，使用sheetness版本
HYSTERESIS_HIGH = 0.75
HYSTERESIS_LOW = 0.45

# Checkpoint路径（按需修改）
KAGGLE_CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/2/epoch_183_dice_0.5794.ckpt"
LOCAL_CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/patch160_fullres_f32_0106_1240/checkpoints/epoch_183_dice_0.5794.ckpt"

# 模型配置
MODEL_NAME = "segresnetds"
INIT_FILTERS = 32

# 推理配置
PATCH_SIZE = 160
STRIDE = 80  # 50% overlap
BATCH_SIZE = 8  # 每个GPU并行推理的patch数量
THRESHOLD = 0.5
# ================================================

# ==================== 自动路径配置 ====================
if USE_KAGGLE:
    print("🎯 Kaggle Environment")
    DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
    CHECKPOINT = KAGGLE_CHECKPOINT
    OUTPUT_DIR = Path("/kaggle/working")

    if USE_TRAIN_FOR_TEST:
        print("   Mode: TEST (using train_images)")
        TEST_DIR = DATA_DIR / "train_images"
    else:
        print("   Mode: SUBMISSION (using test_images)")
        TEST_DIR = DATA_DIR / "test_images"

    # 安装依赖
    os.system("pip install -q monai tifffile")
else:
    print("💻 Local Environment")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    DATA_DIR = Path("../data")
    CHECKPOINT = LOCAL_CHECKPOINT
    TEST_DIR = DATA_DIR / "npy_fullres" / "images"
    OUTPUT_DIR = Path("../outputs/inference_fullres")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Import dependencies
try:
    import tifffile
except ImportError:
    os.system("pip install -q tifffile")
    import tifffile

if not USE_KAGGLE:
    from core.models import build_model
    from postprocess.sheetness import compute_sheetness_multiscale
else:
    from monai.networks.nets import SegResNetDS

    def build_model(name, in_channels, out_channels, init_filters, dropout_prob):
        if name == 'segresnetds':
            return SegResNetDS(
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=out_channels,
                init_filters=init_filters,
                dsdepth=3,
            )
        else:
            raise ValueError(f"Unknown model: {name}")

    # Kaggle环境: 内联 postprocess/sheetness.py 的完整实现 (与源文件完全一致)
    from scipy.ndimage import gaussian_filter
    import warnings

    def _compute_hessian_3d(volume, sigma, gamma_normalize=True):
        """计算3D体积的 Hessian 矩阵元素"""
        smoothed = gaussian_filter(volume.astype(np.float64), sigma, mode='nearest')
        gx = np.gradient(smoothed, axis=2)
        gy = np.gradient(smoothed, axis=1)
        gz = np.gradient(smoothed, axis=0)
        Hxx = np.gradient(gx, axis=2)
        Hxy = np.gradient(gx, axis=1)
        Hxz = np.gradient(gx, axis=0)
        Hyy = np.gradient(gy, axis=1)
        Hyz = np.gradient(gy, axis=0)
        Hzz = np.gradient(gz, axis=0)
        if gamma_normalize:
            scale_factor = sigma ** 2
            Hxx *= scale_factor
            Hxy *= scale_factor
            Hxz *= scale_factor
            Hyy *= scale_factor
            Hyz *= scale_factor
            Hzz *= scale_factor
        return Hxx, Hxy, Hxz, Hyy, Hyz, Hzz

    def _compute_eigenvalues_3d(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz):
        """计算3x3对称矩阵的特征值，按绝对值排序"""
        shape = Hxx.shape
        N = int(np.prod(shape))
        H = np.zeros((N, 3, 3), dtype=np.float64)
        H[:, 0, 0] = Hxx.ravel()
        H[:, 0, 1] = Hxy.ravel()
        H[:, 0, 2] = Hxz.ravel()
        H[:, 1, 0] = Hxy.ravel()
        H[:, 1, 1] = Hyy.ravel()
        H[:, 1, 2] = Hyz.ravel()
        H[:, 2, 0] = Hxz.ravel()
        H[:, 2, 1] = Hyz.ravel()
        H[:, 2, 2] = Hzz.ravel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eigenvalues = np.linalg.eigvalsh(H)
        abs_eigenvalues = np.abs(eigenvalues)
        sort_idx = np.argsort(abs_eigenvalues, axis=1)
        row_idx = np.arange(N)[:, None]
        sorted_eigenvalues = eigenvalues[row_idx, sort_idx]
        lambda1 = sorted_eigenvalues[:, 0].reshape(shape)
        lambda2 = sorted_eigenvalues[:, 1].reshape(shape)
        lambda3 = sorted_eigenvalues[:, 2].reshape(shape)
        return lambda1, lambda2, lambda3

    def _compute_sheetness_single_scale(volume, sigma, alpha=0.5, gamma=0.5, c=None, bright_on_dark=True):
        """计算单尺度 Sheetness measure"""
        Hxx, Hxy, Hxz, Hyy, Hyz, Hzz = _compute_hessian_3d(volume, sigma)
        lambda1, lambda2, lambda3 = _compute_eigenvalues_3d(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz)
        eps = 1e-10
        abs_lambda3 = np.abs(lambda3) + eps
        Ra = np.abs(lambda2) / abs_lambda3
        Rc = np.abs(2 * lambda3 - lambda2 - lambda1) / abs_lambda3
        S = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)
        if c is None:
            c = np.percentile(S[S > 0], 50) if np.any(S > 0) else 1.0
            c = max(c, eps)
        term1 = np.exp(-(Ra ** 2) / (2 * alpha ** 2))
        term2 = 1.0 - np.exp(-(Rc ** 2) / (2 * gamma ** 2))
        term3 = 1.0 - np.exp(-(S ** 2) / (2 * c ** 2))
        sheetness = term1 * term2 * term3
        if bright_on_dark:
            sheetness[lambda3 > 0] = 0
        else:
            sheetness[lambda3 < 0] = 0
        return sheetness

    def compute_sheetness_multiscale(volume, sigmas=[1.0, 2.0, 3.0], alpha=0.5, gamma=0.5,
                                      c=None, bright_on_dark=True, return_scale=False):
        """计算多尺度 Sheetness measure"""
        sheetness = np.zeros_like(volume, dtype=np.float64)
        if return_scale:
            best_scale = np.zeros_like(volume, dtype=np.float32)
        for sigma in sigmas:
            sheet_sigma = _compute_sheetness_single_scale(volume, sigma, alpha, gamma, c, bright_on_dark)
            if return_scale:
                update_mask = sheet_sigma > sheetness
                best_scale[update_mask] = sigma
            sheetness = np.maximum(sheetness, sheet_sigma)
        if return_scale:
            return sheetness, best_scale
        return sheetness


def get_gaussian_weight(patch_size: Tuple[int, int, int], sigma_scale: float = 1.0 / 8) -> np.ndarray:
    """生成3D高斯权重图（nnU-Net风格）"""
    d, h, w = patch_size
    center_d, center_h, center_w = d // 2, h // 2, w // 2
    sigma_d = d * sigma_scale
    sigma_h = h * sigma_scale
    sigma_w = w * sigma_scale

    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing='ij'
    )

    gaussian = np.exp(
        -((zz - center_d) ** 2) / (2 * sigma_d ** 2) -
        ((yy - center_h) ** 2) / (2 * sigma_h ** 2) -
        ((xx - center_w) ** 2) / (2 * sigma_w ** 2)
    )

    return gaussian.astype(np.float32)


def _make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    last = dim - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: int,
    stride: int,
    batch_size: int,
    device: str,
    gaussian_weight: np.ndarray
) -> np.ndarray:
    """Sliding window inference with Gaussian weighting"""
    d, h, w = image.shape
    ps = patch_size

    weighted_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)

    z_starts = _make_starts(d, ps, stride)
    y_starts = _make_starts(h, ps, stride)
    x_starts = _make_starts(w, ps, stride)

    patches = []
    positions = []

    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patch = image[z:z + ps, y:y + ps, x:x + ps]
                patches.append(patch)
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
                if isinstance(logits, list):  # SegResNetDS
                    logits = logits[0]

            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            for prob, (z, y, x) in zip(probs, batch_positions):
                weighted_sum[z:z + ps, y:y + ps, x:x + ps] += prob * gaussian_weight
                weight_sum[z:z + ps, y:y + ps, x:x + ps] += gaussian_weight

    prob_map = weighted_sum / np.maximum(weight_sum, 1e-8)
    return prob_map


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """移除小于min_size的3D 26-连通分量"""
    if min_size <= 0:
        return mask

    if ndimage is None or generate_binary_structure is None:
        raise ImportError(
            f"SciPy required for postprocessing. Error: {_SCIPY_IMPORT_ERROR!r}"
        )

    struct = generate_binary_structure(3, 3)  # 26-connectivity
    labeled, n_components = ndimage.label(mask.astype(bool), structure=struct)
    if n_components == 0:
        return mask

    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False  # background
    return keep[labeled].astype(mask.dtype)


def apply_hysteresis_3d(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """双阈值连通筛选 (D,H,W)"""
    if ndimage is None or generate_binary_structure is None:
        raise ImportError(f"SciPy required for Hysteresis: {_SCIPY_IMPORT_ERROR!r}")

    strong = prob > t_high
    weak = prob > t_low

    struct = generate_binary_structure(3, 3)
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
    Sheetness引导的Hysteresis (与eval_sheetness.py完全一致)

    1. seeds = prob > t_high (高置信度种子)
    2. sheetness = Frangi(prob)
    3. candidates = (prob > t_low) & (sheetness_norm > sheet_thresh)
    4. result = 与seeds连通的candidates
    """
    if ndimage is None or generate_binary_structure is None:
        raise ImportError(f"SciPy required: {_SCIPY_IMPORT_ERROR!r}")

    struct = generate_binary_structure(3, 3)

    # 计算sheetness (使用与eval_sheetness.py相同的函数)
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


def load_volume(path: Path) -> np.ndarray:
    """加载体积数据"""
    if path.suffix == '.npy':
        return np.load(path)
    elif path.suffix == '.npz':
        data = np.load(path)
        return data[list(data.files)[0]]
    elif path.suffix == '.tif':
        return tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def inference_single(
    model: torch.nn.Module,
    image_path: Path,
    device: str,
    gaussian_weight: np.ndarray
) -> np.ndarray:
    """单样本推理（完整分辨率sliding window）"""
    image = load_volume(image_path)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]

    # 归一化到 [0, 1]
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)

    prob_map = sliding_window_inference(
        model=model,
        image=image,
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        batch_size=BATCH_SIZE,
        device=device,
        gaussian_weight=gaussian_weight
    )

    # 后处理: 优先使用sheetness引导的hysteresis
    if SHEETNESS_HYSTERESIS_ENABLED:
        pred = apply_sheetness_hysteresis(
            prob_map,
            t_high=SHEETNESS_T_HIGH,
            t_low=SHEETNESS_T_LOW,
            sheet_thresh=SHEETNESS_THRESH,
            sigmas=SHEETNESS_SIGMAS,
            alpha=SHEETNESS_ALPHA,
            gamma=SHEETNESS_GAMMA,
        )
    elif HYSTERESIS_ENABLED:
        pred = apply_hysteresis_3d(prob_map, t_high=HYSTERESIS_HIGH, t_low=HYSTERESIS_LOW)
    else:
        pred = (prob_map > THRESHOLD).astype(np.uint8)

    if POSTPROCESS_RM_SMALL and POSTPROCESS_MIN_SIZE > 0:
        pred = remove_small_components(pred, POSTPROCESS_MIN_SIZE)

    return pred


def _infer_init_filters(state_dict, default_filters: int) -> int:
    w = state_dict.get("encoder.conv_init.weight")
    if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
        return int(w.shape[0])
    return default_filters


def main():
    print("=" * 60)
    print("🔮 Full-Resolution Sliding Window Inference")
    print("=" * 60)
    print(f"Environment: {'Kaggle' if USE_KAGGLE else 'Local'}")
    print(f"Mode: {'Train Test' if USE_TRAIN_FOR_TEST else 'Submission'}")
    print(f"GPU Mode: {'Dual GPU' if USE_DUAL_GPU else 'Single GPU'}")
    print(f"Patch: {PATCH_SIZE}³, Stride: {STRIDE} (overlap=50%)")
    if SHEETNESS_HYSTERESIS_ENABLED:
        print(f"Sheetness Hysteresis: t_high={SHEETNESS_T_HIGH}, t_low={SHEETNESS_T_LOW}, sheet_thresh={SHEETNESS_THRESH}")
    elif HYSTERESIS_ENABLED:
        print(f"Hysteresis:  t_high={HYSTERESIS_HIGH}, t_low={HYSTERESIS_LOW}")
    else:
        print(f"Threshold: {THRESHOLD}")
    print(f"Postprocess: rm_small={POSTPROCESS_RM_SMALL} (min_size={POSTPROCESS_MIN_SIZE})")
    print("=" * 60)

    print("\n📊 Generating Gaussian weights...")
    gaussian_weight = get_gaussian_weight((PATCH_SIZE, PATCH_SIZE, PATCH_SIZE), sigma_scale=1.0 / 8)
    center_val = gaussian_weight[PATCH_SIZE // 2, PATCH_SIZE // 2, PATCH_SIZE // 2]
    edge_val = gaussian_weight[0, PATCH_SIZE // 2, PATCH_SIZE // 2]
    print(f"  ✓ Gaussian weight (center={center_val:.4f}, edge={edge_val:.4f})")

    print("\n📥 Loading model...")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    init_filters = hparams.get('init_filters', None)
    if init_filters is None:
        init_filters = _infer_init_filters(state_dict, INIT_FILTERS)

    model = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        init_filters=int(init_filters),
        dropout_prob=hparams.get('dropout_prob', 0.0),
    )

    model.load_state_dict(state_dict)
    model.eval()

    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print("✅ Using 2 GPUs: cuda:0 and cuda:1")

        model_gpu0 = model.to("cuda:0")

        model_gpu1 = build_model(
            name=MODEL_NAME,
            in_channels=1,
            out_channels=2,
            init_filters=int(init_filters),
            dropout_prob=hparams.get('dropout_prob', 0.0),
        )
        model_gpu1.load_state_dict(state_dict)
        model_gpu1 = model_gpu1.to("cuda:1")
        model_gpu1.eval()
    else:
        if USE_DUAL_GPU:
            print(f"⚠️  Only {torch.cuda.device_count()} GPU available, using single GPU")
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = None

    print("\n📂 Scanning test files...")
    test_files = sorted(list(TEST_DIR.glob("*.tif")) +
                       list(TEST_DIR.glob("*.npy")) +
                       list(TEST_DIR.glob("*.npz")))

    if not test_files:
        print("❌ No test files found!")
        return

    print(f"✅ Found {len(test_files)} files")

    if USE_TRAIN_FOR_TEST and len(test_files) > 50:
        print("⚠️  Test mode: processing first 50 samples only")
        test_files = test_files[:50]

    if not USE_KAGGLE and len(test_files) > 6:
        print("⚠️  Local mode: processing first 6 files only")
        test_files = test_files[:6]

    print(f"\n🚀 Processing {len(test_files)} volumes...")
    all_results = []

    if model_gpu1 is not None:
        from concurrent.futures import ThreadPoolExecutor

        def process_on_gpu(gpu_id, files):
            torch.cuda.set_device(gpu_id)
            model = model_gpu0 if gpu_id == 0 else model_gpu1
            device = f"cuda:{gpu_id}"
            results = []

            pbar = tqdm(files, desc=f"GPU{gpu_id}", position=gpu_id, leave=True)
            for img_path in pbar:
                frag_id = img_path.stem
                pbar.set_postfix({"file": frag_id[:12]})

                pred = inference_single(model, img_path, device, gaussian_weight)
                results.append((frag_id, pred))

                import gc
                gc.collect()

            return results

        mid = len(test_files) // 2
        files_gpu0 = test_files[:mid]
        files_gpu1 = test_files[mid:]

        print(f"   GPU0: {len(files_gpu0)} samples")
        print(f"   GPU1: {len(files_gpu1)} samples")
        print()

        with ThreadPoolExecutor(max_workers=2) as executor:
            future0 = executor.submit(process_on_gpu, 0, files_gpu0)
            future1 = executor.submit(process_on_gpu, 1, files_gpu1)

            results0 = future0.result()
            results1 = future1.result()

        all_results = results0 + results1
    else:
        torch.cuda.set_device(0)
        for img_path in tqdm(test_files, desc="Inference"):
            frag_id = img_path.stem
            pred = inference_single(model_gpu0, img_path, "cuda:0", gaussian_weight)
            all_results.append((frag_id, pred))

    print("\n💾 Saving predictions...")
    predictions = []
    for frag_id, pred in tqdm(all_results, desc="Saving"):
        output_path = OUTPUT_DIR / f"{frag_id}.tif"
        tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

        if not USE_KAGGLE:
            print(f"  {frag_id}: {pred.shape}, fg_ratio={pred.mean():.3f}")

    print("\n📦 Creating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename in predictions:
            file_path = OUTPUT_DIR / filename
            zipf.write(file_path, filename)
            if USE_KAGGLE:
                file_path.unlink()

    print(f"✅ Submission saved: {zip_path}")
    print(f"   Files: {len(predictions)}")
    print(f"   Size: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
