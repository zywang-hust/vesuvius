#!/usr/bin/env python3
"""
推理脚本 - 多 Checkpoint 集成 (分批处理版)

策略 A: 同训练多 epoch 集成 + 分批内存管理
- 分批处理：将样本分成多个批次，避免内存爆炸
- 批内缓存：每批内 image_t 只读取一次，3个模型共用
- 即时保存：每批处理完立即保存结果，释放内存

流程:
┌─────────────────────────────────────────────────────────────┐
│ Batch 1 (samples 0~B-1):                                    │
│   ├── 读取 B 个 TIFF → 预处理 → 缓存 image_t               │
│   ├── Model_1 处理 → prob_sum += prob                       │
│   ├── Model_2 处理 → prob_sum += prob                       │
│   ├── Model_3 处理 → prob_sum += prob                       │
│   ├── 平均 → 后处理 → 保存 B 个 TIFF                       │
│   └── 释放 batch 内存                                       │
│ Batch 2, 3, ... 重复                                        │
└─────────────────────────────────────────────────────────────┘

显存: 单模型推理 (~3GB) - 与原版相同
CPU内存: B × 160MB (B=批次大小，可控)
模型加载: 3 × num_batches 次 (trade-off for memory safety)
"""

import os
import sys
import gc
import math
import zipfile
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from scipy import ndimage
    from scipy.ndimage import generate_binary_structure
except Exception as e:
    ndimage = None
    generate_binary_structure = None
    _SCIPY_IMPORT_ERROR = e

# ==================== 手动配置 (修改这里!) ====================
USE_KAGGLE = True              # True=Kaggle环境, False=本地
USE_TRAIN_FOR_TEST = True      # True=用train测试(多样本), False=用test提交
USE_DUAL_GPU = True            # True=双卡并行, False=单卡

# ==================== 内存配置 ====================
TOTAL_MEMORY_GB = 30.0         # Kaggle 总 RAM
MEMORY_MARGIN_GB = 10.0        # 预留给模型、CUDA、系统等
PER_SAMPLE_MB = 60             # 每样本估计内存 (实测: 31.3MB, 留余量)

# ==================== 集成配置 ====================
# 策略 A: 同训练多 epoch 集成
KAGGLE_ENSEMBLE_CHECKPOINTS = [
    "/kaggle/input/segresnet-ds-focal/pytorch/default/1/checkpoints/epoch_262_dice_0.5388.ckpt",
    "/kaggle/input/segresnet-ds-focal/pytorch/default/1/checkpoints/epoch_263_dice_0.5398.ckpt",
    "/kaggle/input/segresnet-ds-focal/pytorch/default/1/checkpoints/epoch_275_dice_0.5387.ckpt",
]

LOCAL_ENSEMBLE_CHECKPOINTS = [
    "../logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_262_dice_0.5388.ckpt",
    "../logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_263_dice_0.5398.ckpt",
    "../logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_275_dice_0.5387.ckpt",
]

MODEL_NAME = "segresnetds"
INIT_FILTERS = 32
# ==============================================================

# ==================== 后处理 ====================
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# Hysteresis Thresholding (已验证: t_high=0.7, t_low=0.5 提升 +1.25%)
HYSTERESIS_ENABLED = True
HYSTERESIS_HIGH = 0.7
HYSTERESIS_LOW = 0.5
# ==========================================================

# ==================== 自动路径配置 ====================
if USE_KAGGLE:
    print("Kaggle Environment")
    DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
    ENSEMBLE_CHECKPOINTS = KAGGLE_ENSEMBLE_CHECKPOINTS
    OUTPUT_DIR = Path("/kaggle/working")

    if USE_TRAIN_FOR_TEST:
        print("   Mode: TEST (using train_images)")
        TEST_DIR = DATA_DIR / "train_images"
    else:
        print("   Mode: SUBMISSION (using test_images)")
        TEST_DIR = DATA_DIR / "test_images"

    os.system("pip install -q monai tifffile")
else:
    print("Local Environment")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    DATA_DIR = Path("../data")
    ENSEMBLE_CHECKPOINTS = LOCAL_ENSEMBLE_CHECKPOINTS
    TEST_DIR = DATA_DIR / "npy_160" / "images"
    OUTPUT_DIR = Path("../outputs/inference")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================== 推理配置 ====================
MODEL_INPUT_SIZE = (160, 160, 160)
TTA_ENABLED = True
THRESHOLD = 0.5
# ================================================

try:
    import tifffile
except ImportError:
    os.system("pip install -q tifffile")
    import tifffile

if not USE_KAGGLE:
    from core.models import build_model
else:
    from monai.networks.nets import SegResNet, SegResNetDS

    def build_model(name, in_channels, out_channels, init_filters, dropout_prob=0.2):
        if name == 'segresnet':
            return SegResNet(
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=out_channels,
                init_filters=init_filters,
                dropout_prob=dropout_prob,
            )
        elif name == 'segresnetds':
            return SegResNetDS(
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=out_channels,
                init_filters=init_filters,
                dsdepth=3,
            )
        else:
            raise ValueError(f"Unknown model: {name}")


def get_tta_transforms() -> List[Tuple[bool, bool, bool]]:
    """返回 8 种翻转组合 (flip_z, flip_y, flip_x)"""
    return [
        (False, False, False),
        (False, False, True),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ]


def apply_flip(x: torch.Tensor, flip_z: bool, flip_y: bool, flip_x: bool) -> torch.Tensor:
    if flip_z:
        x = torch.flip(x, dims=[1])
    if flip_y:
        x = torch.flip(x, dims=[2])
    if flip_x:
        x = torch.flip(x, dims=[3])
    return x


def create_tta_batch(image: torch.Tensor) -> torch.Tensor:
    transforms = get_tta_transforms()
    tta_images = []
    for flip_z, flip_y, flip_x in transforms:
        aug = apply_flip(image, flip_z, flip_y, flip_x)
        tta_images.append(aug)
    return torch.stack(tta_images, dim=0)


def reverse_tta_batch(probs: torch.Tensor) -> torch.Tensor:
    transforms = get_tta_transforms()
    reversed_probs = []
    for i, (flip_z, flip_y, flip_x) in enumerate(transforms):
        prob = probs[i].unsqueeze(0)
        prob = apply_flip(prob, flip_z, flip_y, flip_x)
        reversed_probs.append(prob.squeeze(0))
    return torch.stack(reversed_probs, dim=0)


def load_volume(path: Path) -> np.ndarray:
    if path.suffix == '.npy':
        return np.load(path)
    elif path.suffix == '.npz':
        data = np.load(path)
        return data[list(data.files)[0]]
    elif path.suffix == '.tif':
        return tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return mask
    if ndimage is None or generate_binary_structure is None:
        raise ImportError(f"SciPy required: {_SCIPY_IMPORT_ERROR!r}")

    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(mask.astype(bool), structure=struct)
    if n_components == 0:
        return mask

    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled].astype(mask.dtype)


def apply_hysteresis_3d(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """
    3D Hysteresis Thresholding

    Args:
        prob: 概率图 [0, 1]
        t_high: 高阈值（strong seeds）
        t_low: 低阈值（weak candidates）

    Returns:
        二值 mask (uint8), 只包含与 strong seeds 连通的 weak 区域
    """
    if ndimage is None or generate_binary_structure is None:
        raise ImportError(f"SciPy required for Hysteresis: {_SCIPY_IMPORT_ERROR!r}")

    # Strong seeds 和 weak candidates
    strong = prob > t_high
    weak = prob > t_low

    # 连通分量分析（26-连通）
    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(weak, structure=struct)

    # 找出包含 strong seeds 的分量
    strong_labels = set(np.unique(labeled[strong])) - {0}

    # 只保留包含 strong seeds 的分量
    result = np.isin(labeled, list(strong_labels))

    return result.astype(np.uint8)


def load_single_model(ckpt_path: str, device: str) -> torch.nn.Module:
    """加载单个模型到指定设备"""
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    model = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        init_filters=INIT_FILTERS,
    )

    state_dict = {k.replace('model.', ''): v
                  for k, v in checkpoint['state_dict'].items()
                  if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: Path) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """预处理图像，返回 (image_tensor, original_shape)"""
    image = load_volume(image_path)
    original_shape = image.shape if image.ndim == 3 else image.shape[1:]

    if image.ndim == 3:
        image_t = torch.from_numpy(image).float().div(255.0).unsqueeze(0)
    elif image.ndim == 4 and image.shape[0] == 1:
        image_t = torch.from_numpy(image[0]).float().div(255.0).unsqueeze(0)
    else:
        raise ValueError(f"Unexpected shape: {image.shape}")

    image_t = F.interpolate(
        image_t.unsqueeze(0),
        size=MODEL_INPUT_SIZE,
        mode='trilinear',
        align_corners=False,
    ).squeeze(0)

    return image_t, original_shape


def inference_single_sample(
    model: torch.nn.Module,
    image_t: torch.Tensor,
    device: str,
) -> np.ndarray:
    """单模型单样本推理 (含 TTA)，返回 CPU numpy 概率图"""
    if TTA_ENABLED:
        tta_batch = create_tta_batch(image_t)
    else:
        tta_batch = image_t.unsqueeze(0)

    tta_batch = tta_batch.to(device)

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            logits = model(tta_batch)
            if isinstance(logits, list):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1)[:, 1]

    if TTA_ENABLED:
        probs_aligned = reverse_tta_batch(probs)
        prob_avg = probs_aligned.mean(dim=0)
    else:
        prob_avg = probs[0]

    return prob_avg.cpu().numpy()


def finalize_prediction(
    prob_sum: np.ndarray,
    num_models: int,
    original_shape: Tuple[int, int, int],
) -> np.ndarray:
    """最终处理：平均 → Hysteresis/二值化 → 后处理 → resize"""
    prob_avg = prob_sum / num_models

    # Hysteresis Thresholding 或 简单阈值
    if HYSTERESIS_ENABLED:
        pred_small = apply_hysteresis_3d(
            prob_avg,
            t_high=HYSTERESIS_HIGH,
            t_low=HYSTERESIS_LOW,
        )
    else:
        pred_small = (prob_avg > THRESHOLD).astype(np.uint8)

    # 移除小连通分量
    if POSTPROCESS_RM_SMALL and POSTPROCESS_MIN_SIZE > 0:
        pred_small = remove_small_components(pred_small, POSTPROCESS_MIN_SIZE)

    # Resize 回原始尺寸
    pred_t = torch.from_numpy(pred_small).float().unsqueeze(0).unsqueeze(0)
    pred = F.interpolate(
        pred_t,
        size=original_shape,
        mode='trilinear',
        align_corners=False,
    ).squeeze(0).squeeze(0)
    pred = (pred > 0.5).byte().numpy()

    return pred


def calculate_batch_size(
    available_memory_gb: float,
    per_sample_mb: float = PER_SAMPLE_MB,
) -> int:
    """
    计算安全的批次大小

    Args:
        available_memory_gb: 可用于数据的内存 (已扣除 margin)
        per_sample_mb: 每样本估计内存

    Returns:
        安全的批次大小
    """
    batch_size = int(available_memory_gb * 1024 / per_sample_mb)
    return max(1, batch_size)


def get_memory_usage_gb() -> float:
    """获取当前进程内存使用 (GB)"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 ** 3)
    except ImportError:
        return -1.0


def run_ensemble_single_gpu(
    test_files: List[Path],
    checkpoints: List[str],
    device: str = "cuda:0",
    output_dir: Optional[Path] = None,
    available_memory_gb: float = None,
) -> List[Tuple[str, np.ndarray]]:
    """
    单 GPU 集成推理：分批处理 + 批内缓存

    Args:
        test_files: 测试文件列表
        checkpoints: checkpoint 路径列表
        device: GPU 设备
        output_dir: 输出目录 (如果提供，则即时保存)
        available_memory_gb: 该线程可用的内存

    Returns:
        [(frag_id, pred_mask), ...] 结果列表
    """
    if available_memory_gb is None:
        available_memory_gb = TOTAL_MEMORY_GB - MEMORY_MARGIN_GB

    num_models = len(checkpoints)
    num_samples = len(test_files)
    batch_size = calculate_batch_size(available_memory_gb)
    num_batches = math.ceil(num_samples / batch_size)

    print(f"[{device}] Batch processing config:")
    print(f"  Total samples: {num_samples}")
    print(f"  Batch size: {batch_size}")
    print(f"  Num batches: {num_batches}")
    print(f"  Available memory: {available_memory_gb}GB")

    all_results = []

    # 分批处理
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num_samples)
        batch_files = test_files[start_idx:end_idx]

        mem_before = get_memory_usage_gb()
        print(f"\n[{device}] {'='*40}")
        print(f"[{device}] Batch {batch_idx+1}/{num_batches}: samples {start_idx}-{end_idx-1} ({len(batch_files)} files)")
        print(f"[{device}] Memory before: {mem_before:.1f}GB")

        # ========== 阶段 A: 预处理这批样本 ==========
        batch_data: Dict[str, dict] = {}
        for img_path in tqdm(batch_files, desc=f"[{device}] Preprocess", leave=False):
            frag_id = img_path.stem
            image_t, original_shape = preprocess_image(img_path)
            batch_data[frag_id] = {
                'image_t': image_t,  # 批内共用，只读取一次
                'original_shape': original_shape,
                'prob_sum': np.zeros(MODEL_INPUT_SIZE, dtype=np.float32),
                'img_path': img_path,  # 保留路径用于错误信息
            }

        # ========== 阶段 B: 3个模型依次处理 ==========
        for ckpt_idx, ckpt_path in enumerate(checkpoints):
            ckpt_name = Path(ckpt_path).stem
            print(f"  [{device}] [{ckpt_idx+1}/{num_models}] {ckpt_name}")

            model = load_single_model(ckpt_path, device)

            for frag_id, data in tqdm(batch_data.items(), desc=f"[{device}] Model {ckpt_idx+1}", leave=False):
                prob = inference_single_sample(model, data['image_t'], device)
                data['prob_sum'] += prob

            # 释放模型
            del model
            torch.cuda.empty_cache()

        # ========== 阶段 C: 保存这批结果 ==========
        for frag_id, data in batch_data.items():
            pred = finalize_prediction(
                data['prob_sum'],
                num_models,
                data['original_shape'],
            )
            all_results.append((frag_id, pred))

            # 即时保存 (如果提供了输出目录)
            if output_dir is not None:
                output_path = output_dir / f"{frag_id}.tif"
                tifffile.imwrite(str(output_path), pred)

        # ========== 阶段 D: 释放这批内存 ==========
        del batch_data
        gc.collect()

        mem_after = get_memory_usage_gb()
        print(f"  [{device}] Batch done. Memory: {mem_before:.1f}GB → {mem_after:.1f}GB")

    return all_results


def run_ensemble_dual_gpu(
    test_files: List[Path],
    checkpoints: List[str],
    output_dir: Optional[Path] = None,
) -> List[Tuple[str, np.ndarray]]:
    """
    双 GPU 集成推理：每个 GPU 独立处理一半样本

    内存分配:
        总可用 = TOTAL_MEMORY_GB - MEMORY_MARGIN_GB
        每卡可用 = 总可用 / 2
    """
    from concurrent.futures import ThreadPoolExecutor

    mid = len(test_files) // 2
    files_gpu0 = test_files[:mid]
    files_gpu1 = test_files[mid:]

    # 双卡并行，每卡分一半可用内存
    total_available = TOTAL_MEMORY_GB - MEMORY_MARGIN_GB
    per_gpu_available = total_available / 2

    print(f"Dual GPU mode:")
    print(f"  GPU0: {len(files_gpu0)} samples")
    print(f"  GPU1: {len(files_gpu1)} samples")
    print(f"  Total available: {total_available}GB")
    print(f"  Per-GPU available: {per_gpu_available}GB")

    with ThreadPoolExecutor(max_workers=2) as executor:
        future0 = executor.submit(
            run_ensemble_single_gpu,
            files_gpu0,
            checkpoints,
            "cuda:0",
            output_dir,
            per_gpu_available,
        )
        future1 = executor.submit(
            run_ensemble_single_gpu,
            files_gpu1,
            checkpoints,
            "cuda:1",
            output_dir,
            per_gpu_available,
        )

        results0 = future0.result()
        results1 = future1.result()

    return results0 + results1


def main():
    print("="*60)
    print("Ensemble Inference (Batched Memory Management)")
    print("="*60)
    print(f"Environment: {'Kaggle' if USE_KAGGLE else 'Local'}")
    print(f"Mode: {'Train Test' if USE_TRAIN_FOR_TEST else 'Submission'}")
    print(f"Dual GPU: {USE_DUAL_GPU}")
    print(f"TTA: {TTA_ENABLED}")
    if HYSTERESIS_ENABLED:
        print(f"Hysteresis:  t_high={HYSTERESIS_HIGH}, t_low={HYSTERESIS_LOW} (已验证 +1.25%)")
    else:
        print(f"Threshold:   {THRESHOLD}")
    print(f"Ensemble: {len(ENSEMBLE_CHECKPOINTS)} checkpoints")
    for i, ckpt in enumerate(ENSEMBLE_CHECKPOINTS):
        print(f"  [{i+1}] {Path(ckpt).name}")
    print("="*60)

    # 查找测试文件
    print(f"\nScanning test files from {TEST_DIR}...")
    test_files = sorted(
        list(TEST_DIR.glob("*.tif")) +
        list(TEST_DIR.glob("*.npy")) +
        list(TEST_DIR.glob("*.npz"))
    )

    if not test_files:
        print("No test files found!")
        return

    print(f"Found {len(test_files)} files")

    # 限制处理数量
    if USE_TRAIN_FOR_TEST and len(test_files) > 500:
        print(f"Test mode: limiting to 500 samples")
        test_files = test_files[:500]

    if not USE_KAGGLE and len(test_files) > 6:
        print(f"Local mode: limiting to 6 samples")
        test_files = test_files[:6]

    # 内存管理信息
    total_available = TOTAL_MEMORY_GB - MEMORY_MARGIN_GB
    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        per_gpu_available = total_available / 2
    else:
        per_gpu_available = total_available

    batch_size = calculate_batch_size(per_gpu_available)
    num_batches = math.ceil(len(test_files) / batch_size)
    peak_mem_estimate = batch_size * PER_SAMPLE_MB / 1024

    print(f"\nMemory management:")
    print(f"  Total RAM: {TOTAL_MEMORY_GB}GB, Margin: {MEMORY_MARGIN_GB}GB")
    print(f"  Available: {total_available}GB")
    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print(f"  Per-GPU available: {per_gpu_available}GB (dual GPU)")
    print(f"  Batch size: {batch_size} samples")
    print(f"  Num batches: {num_batches}")
    print(f"  Est. peak per batch: {peak_mem_estimate:.1f}GB")

    # 运行集成推理
    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print(f"\nUsing 2 GPUs")
        all_results = run_ensemble_dual_gpu(test_files, ENSEMBLE_CHECKPOINTS, OUTPUT_DIR)
    else:
        if USE_DUAL_GPU:
            print(f"Only {torch.cuda.device_count()} GPU available")
        print(f"\nUsing single GPU")
        all_results = run_ensemble_single_gpu(test_files, ENSEMBLE_CHECKPOINTS, "cuda:0", OUTPUT_DIR)

    # 保存结果 (如果没有在推理过程中即时保存)
    print(f"\nVerifying {len(all_results)} predictions...")
    predictions = []
    for frag_id, pred in all_results:
        output_path = OUTPUT_DIR / f"{frag_id}.tif"
        # 即时保存模式下文件已存在，否则现在保存
        if not output_path.exists():
            tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

        if not USE_KAGGLE:
            print(f"  {frag_id}: {pred.shape}, fg_ratio={pred.mean():.4f}")

    # 打包
    print(f"\nCreating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filename in predictions:
            file_path = OUTPUT_DIR / filename
            zipf.write(file_path, filename)
            if USE_KAGGLE:
                file_path.unlink()

    print(f"\nDone!")
    print(f"  Submission: {zip_path}")
    print(f"  Files: {len(predictions)}")
    print(f"  Size: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
