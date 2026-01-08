#!/usr/bin/env python3
"""
滑窗推理脚本 - nnUNet 风格 (优化版 v4)

特点:
1. 滑窗推理 (160³ patch, 50% overlap, 高斯加权)
2. 2-flip TTA (原始 + flip x)
3. 双卡并行
4. AMP 混合精度
5. GPU 推理 + CPU 累加 (避免显存碎片累积导致后期 OOM)
"""

import os
import sys
import warnings

# ===== 抑制 Kaggle 环境警告 (必须在任何其他导入之前) =====
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'           # 禁用 TensorFlow 日志
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'          # 禁用 oneDNN 优化日志
os.environ['CUDA_MODULE_LOADING'] = 'LAZY'         # 延迟加载 CUDA 模块
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'  # 解决 protobuf MessageFactory 错误
os.environ['TENSORBOARD_LOG_DIR'] = ''             # 禁用 tensorboard
os.environ['WANDB_MODE'] = 'disabled'              # 禁用 wandb
os.environ['WANDB_SILENT'] = 'true'
os.environ['GRPC_VERBOSITY'] = 'ERROR'             # 抑制 gRPC 日志
os.environ['GLOG_minloglevel'] = '2'               # 抑制 Google 日志
# 注意: expandable_segments 与 torch 2.9.1 不兼容，已移除

# 抑制 Python 警告
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import gc
import math
import time
import zipfile
from pathlib import Path
from typing import Tuple, List, Optional
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

try:
    from scipy import ndimage
    from scipy.ndimage import generate_binary_structure
except Exception as e:
    ndimage = None
    generate_binary_structure = None
    _SCIPY_IMPORT_ERROR = e

# ==================== 手动配置 (修改这里!) ====================
USE_KAGGLE = True
USE_TRAIN_FOR_TEST = True
USE_DUAL_GPU = True

# ==================== 内存配置 ====================
TOTAL_MEMORY_GB = 30.0         # Kaggle 总 RAM
MEMORY_MARGIN_GB = 10.0        # 预留给系统
PER_VOLUME_MB = 600            # 每个 320³ volume 峰值估计

# ==================== Checkpoint 配置 ====================
KAGGLE_CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/2/epoch_183_dice_0.5794.ckpt"
LOCAL_CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/patch160_fullres_f32_0106_1240/checkpoints/epoch_183_dice_0.5794.ckpt"

MODEL_NAME = "segresnetds"
INIT_FILTERS = 32

# ==================== 滑窗配置 ====================
PATCH_SIZE = (160, 160, 160)
TILE_STEP_SIZE = 0.5
USE_GAUSSIAN = True
SIGMA_SCALE = 1.0 / 8
PATCH_BATCH_SIZE = 6  # T4 显存限制

# ==================== TTA 配置 ====================
TTA_ENABLED = True  # 2-flip TTA (原始 + flip x)

# ==================== 后处理 ====================
THRESHOLD = 0.5
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# ==================== 调试配置 ====================
VERBOSE = True

# ==================== 自动路径配置 ====================
if USE_KAGGLE:
    print("=" * 60)
    print("Kaggle Environment")
    DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
    CHECKPOINT = KAGGLE_CHECKPOINT
    OUTPUT_DIR = Path("/kaggle/working")

    if USE_TRAIN_FOR_TEST:
        print("  Mode: TEST (using train_images)")
        TEST_DIR = DATA_DIR / "train_images"
    else:
        print("  Mode: SUBMISSION (using test_images)")
        TEST_DIR = DATA_DIR / "test_images"

    os.system("pip install -q monai tifffile")
else:
    print("=" * 60)
    print("Local Environment")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    DATA_DIR = Path("../data")
    CHECKPOINT = LOCAL_CHECKPOINT
    TEST_DIR = DATA_DIR / "raw" / "train_images"
    OUTPUT_DIR = Path("../outputs/inference_patch")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import tifffile
except ImportError:
    os.system("pip install -q tifffile")
    import tifffile

if not USE_KAGGLE:
    from core.models import build_model
else:
    from monai.networks.nets import SegResNetDS

    def build_model(name, in_channels, out_channels, init_filters, dropout_prob=0.0):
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


# ==================== 内存监控 ====================

def get_memory_usage_gb() -> float:
    """获取当前进程 CPU 内存使用 (GB)"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 ** 3)
    except ImportError:
        return -1.0


def get_gpu_memory_usage_mb(device: int = 0) -> Tuple[float, float]:
    """获取 GPU 显存使用 (已用, 总量) MB"""
    try:
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)
        return allocated, reserved
    except:
        return -1.0, -1.0


def print_memory_status(prefix: str = "", device: int = 0):
    """打印内存状态"""
    if not VERBOSE:
        return
    cpu_gb = get_memory_usage_gb()
    gpu_alloc, gpu_reserved = get_gpu_memory_usage_mb(device)
    print(f"  {prefix}Memory - CPU: {cpu_gb:.2f}GB, GPU: {gpu_alloc:.0f}/{gpu_reserved:.0f}MB (alloc/reserved)")


# ==================== 滑窗推理核心函数 ====================

# 全局缓存高斯权重
_gaussian_cache = {}


def compute_gaussian(tile_size, sigma_scale=1.0/8, dtype=torch.float16, device='cuda'):
    """计算高斯权重图 (带缓存)"""
    cache_key = (tile_size, sigma_scale, dtype, str(device))
    if cache_key in _gaussian_cache:
        return _gaussian_cache[cache_key]

    tmp = np.zeros(tile_size)
    center_coords = [i // 2 for i in tile_size]
    sigmas = [i * sigma_scale for i in tile_size]
    tmp[tuple(center_coords)] = 1
    gaussian_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)
    gaussian_map = torch.from_numpy(gaussian_map).to(dtype=dtype, device=device)
    gaussian_map /= gaussian_map.max()
    mask = gaussian_map == 0
    gaussian_map[mask] = gaussian_map[~mask].min()

    _gaussian_cache[cache_key] = gaussian_map
    return gaussian_map


def compute_steps(image_size, tile_size, step_size):
    """计算滑窗步长 (nnUNet 风格)"""
    target_steps = [int(t * step_size) for t in tile_size]
    steps = []
    for img_s, tile_s, step_s in zip(image_size, tile_size, target_steps):
        if img_s <= tile_s:
            steps.append([0])
        else:
            num_steps = int(np.ceil((img_s - tile_s) / step_s)) + 1
            max_start = img_s - tile_s
            if num_steps > 1:
                actual_step = max_start / (num_steps - 1)
                steps.append([int(np.round(actual_step * i)) for i in range(num_steps)])
            else:
                steps.append([0])
    return steps


def pad_if_needed(image, patch_size):
    """如果图像小于 patch_size，进行 padding"""
    shape = image.shape
    pad_needed = [max(0, p - s) for s, p in zip(shape, patch_size)]
    if any(p > 0 for p in pad_needed):
        pad_width = [(0, p) for p in pad_needed]
        image = np.pad(image, pad_width, mode='constant', constant_values=0)
    return image, shape


def get_all_slicers(image_size, patch_size, step_size):
    """生成所有 patch 的 slicer"""
    steps = compute_steps(image_size, patch_size, step_size)
    slicers = []
    for sx in steps[0]:
        for sy in steps[1]:
            for sz in steps[2]:
                slicers.append((sx, sy, sz))
    return slicers


# ==================== TTA 函数 ====================

def get_tta_transforms() -> List[Tuple[bool, bool, bool]]:
    """返回 2 种翻转组合 (原始 + flip x)"""
    return [
        (False, False, False),  # 原始
        (False, False, True),   # flip x
    ]


def apply_flip_batch(x: torch.Tensor, flip_z: bool, flip_y: bool, flip_x: bool) -> torch.Tensor:
    """对 (B, C, D, H, W) 应用翻转"""
    if flip_z:
        x = torch.flip(x, dims=[2])
    if flip_y:
        x = torch.flip(x, dims=[3])
    if flip_x:
        x = torch.flip(x, dims=[4])
    return x


# ==================== 模型加载 ====================

def load_model(checkpoint_path: str, device: str) -> torch.nn.Module:
    """加载模型"""
    print(f"  Loading checkpoint: {Path(checkpoint_path).name}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', INIT_FILTERS),
        dropout_prob=0.0,
    )

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # 统计参数量
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model loaded: {num_params:.1f}M parameters on {device}")

    return model


# ==================== Batch 滑窗推理 ====================

def sliding_window_inference_batched(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: Tuple[int, int, int],
    step_size: float,
    device: str,
    batch_size: int = 6,
    use_gaussian: bool = True,
    use_tta: bool = True,
    verbose: bool = False,
) -> np.ndarray:
    """
    Batch 滑窗推理 (速度优化版)

    优化: 合并 TTA 和 patch batch，减少前向次数
    原来: num_batches × num_tta 次前向
    现在: ceil(num_patches × num_tta / batch_size) 次前向
    """
    orig_shape = image.shape

    # Padding if needed
    image_padded, _ = pad_if_needed(image, patch_size)
    padded_shape = image_padded.shape

    # 获取所有 slicer
    slicers = get_all_slicers(padded_shape, patch_size, step_size)
    total_patches = len(slicers)

    # TTA transforms
    tta_transforms = get_tta_transforms() if use_tta else [(False, False, False)]
    num_tta = len(tta_transforms)

    if verbose:
        print(f"    Padded: {padded_shape}, Patches: {total_patches}, TTA: {num_tta}")
        print(f"    Total items: {total_patches * num_tta}, Batch: {batch_size}, Forwards: {math.ceil(total_patches * num_tta / batch_size)}")

    # 预分配 CPU tensors (关键！避免 GPU 内存碎片累积导致后期 OOM)
    predicted_probs = torch.zeros(padded_shape, dtype=torch.float32)  # CPU
    n_predictions = torch.zeros(padded_shape, dtype=torch.float32)    # CPU

    # 高斯权重 (CPU 版本用于累加)
    if use_gaussian:
        gaussian_cpu = compute_gaussian(patch_size, sigma_scale=SIGMA_SCALE, dtype=torch.float32, device='cpu')
    else:
        gaussian_cpu = torch.ones(patch_size, dtype=torch.float32)  # CPU

    # 保持图像在 CPU (关键！避免 GPU 上做切片和 flip 产生碎片)
    image_t = torch.from_numpy(image_padded).float()  # CPU tensor

    # 生成所有 (slicer, flip_config) 组合
    all_items = []
    for slicer in slicers:
        for flip_config in tta_transforms:
            all_items.append((slicer, flip_config))

    # 分 batch 处理
    num_forwards = math.ceil(len(all_items) / batch_size)

    with torch.no_grad():
        for batch_idx in range(num_forwards):
            try:
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(all_items))
                batch_items = all_items[start_idx:end_idx]

                # 在 CPU 上提取并翻转 patches (避免 GPU 内存碎片)
                patches = []
                for (sx, sy, sz), (flip_z, flip_y, flip_x) in batch_items:
                    patch = image_t[sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]]
                    # 应用翻转 (在 CPU 上)
                    if flip_z:
                        patch = torch.flip(patch, dims=[0])
                    if flip_y:
                        patch = torch.flip(patch, dims=[1])
                    if flip_x:
                        patch = torch.flip(patch, dims=[2])
                    patches.append(patch)

                # 一次性转到 GPU (和 inference.py 相同模式)
                batch_patches = torch.stack(patches, dim=0).unsqueeze(1).to(device)  # (B, 1, D, H, W)

                # 前向推理 (GPU)
                with torch.amp.autocast('cuda'):
                    logits = model(batch_patches)
                    if isinstance(logits, list):
                        logits = logits[0]
                    probs = torch.softmax(logits, dim=1)[:, 1]  # (B, D, H, W)

                # 立即移到 CPU (关键！释放 GPU 显存给下一个 batch)
                probs_cpu = probs.cpu()

                # 立即释放 GPU 内存 (关键！避免碎片累积导致后期 OOM)
                del patches, batch_patches, logits, probs
                torch.cuda.empty_cache()

                # 在 CPU 上反向翻转并累加 (不产生 GPU 碎片)
                for i, ((sx, sy, sz), (flip_z, flip_y, flip_x)) in enumerate(batch_items):
                    prob = probs_cpu[i]
                    # 反向翻转 (在 CPU 上)
                    if flip_x:
                        prob = torch.flip(prob, dims=[2])
                    if flip_y:
                        prob = torch.flip(prob, dims=[1])
                    if flip_z:
                        prob = torch.flip(prob, dims=[0])
                    # 加权累加 (在 CPU 上)
                    predicted_probs[sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]] += prob * gaussian_cpu
                    n_predictions[sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]] += gaussian_cpu

                del probs_cpu

            except Exception as e:
                print(f"[ERROR] Batch {batch_idx} failed: {e}")
                raise  # 直接抛出，不恢复

    # 归一化 (避免除零) - 在 CPU 上
    n_predictions = torch.clamp(n_predictions, min=1e-8)
    predicted_probs /= n_predictions

    # 转为 numpy (已经在 CPU)
    prob = predicted_probs.numpy()

    # 显式释放 tensors
    del predicted_probs, n_predictions, gaussian_cpu  # CPU tensors
    del image_t  # CPU tensor

    # 裁剪回原始尺寸
    prob = prob[:orig_shape[0], :orig_shape[1], :orig_shape[2]]

    return prob


# ==================== 后处理 ====================

def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return mask
    if ndimage is None:
        return mask

    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(mask.astype(bool), structure=struct)
    if n_components == 0:
        return mask

    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled].astype(mask.dtype)


# ==================== Volume 处理 ====================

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


def process_single_volume(
    model: torch.nn.Module,
    img_path: Path,
    device: str,
    verbose: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int, int], dict]:
    """处理单个 volume，返回 (pred_mask, original_shape, stats)"""

    stats = {}
    t_start = time.time()

    # 加载图像
    image = load_volume(img_path)
    original_shape = image.shape if image.ndim == 3 else image.shape[1:]
    stats['shape'] = original_shape

    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]

    # 归一化到 [0, 1]
    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)

    # 计算 patch 信息
    slicers = get_all_slicers(original_shape, PATCH_SIZE, TILE_STEP_SIZE)
    stats['num_patches'] = len(slicers)
    stats['num_forwards'] = len(slicers) * (5 if TTA_ENABLED else 1)

    # 滑窗推理
    prob = sliding_window_inference_batched(
        model=model,
        image=image,
        patch_size=PATCH_SIZE,
        step_size=TILE_STEP_SIZE,
        device=device,
        batch_size=PATCH_BATCH_SIZE,
        use_gaussian=USE_GAUSSIAN,
        use_tta=TTA_ENABLED,
        verbose=verbose,
    )

    # 显式释放 image
    del image

    # 二值化
    pred = (prob > THRESHOLD).astype(np.uint8)
    del prob

    # 后处理
    if POSTPROCESS_RM_SMALL and POSTPROCESS_MIN_SIZE > 0:
        pred = remove_small_components(pred, POSTPROCESS_MIN_SIZE)

    stats['time'] = time.time() - t_start

    return pred, original_shape, stats


# ==================== 单卡推理 ====================

def run_single_gpu(
    test_files: List[Path],
    checkpoint: str,
    device: str,
    output_dir: Path,
    desc: str = "",
) -> List[str]:
    """单卡推理 (带完整内存管理)"""

    # 处理空列表
    if not test_files:
        print(f"[{device}] No files to process")
        return []

    device_id = int(device.split(':')[1]) if ':' in device else 0
    print(f"\n[{device}] Starting inference on {len(test_files)} volumes")
    print_memory_status("Initial ", device_id)

    # 加载模型
    model = load_model(checkpoint, device)
    print_memory_status("After model load ", device_id)

    predictions = []
    total_time = 0

    for idx, img_path in enumerate(test_files):
        frag_id = img_path.stem

        # 处理前内存状态
        mem_before = get_memory_usage_gb()

        # 处理
        pred, orig_shape, stats = process_single_volume(model, img_path, device, verbose=VERBOSE)

        # 保存
        output_path = output_dir / f"{frag_id}.tif"
        tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

        # 显式释放
        del pred

        # 清理内存
        torch.cuda.empty_cache()
        gc.collect()

        # 处理后内存状态
        mem_after = get_memory_usage_gb()
        total_time += stats['time']

        # 打印进度
        if VERBOSE or idx % 10 == 0:
            avg_time = total_time / (idx + 1)
            eta = avg_time * (len(test_files) - idx - 1)
            print(f"  [{device}] [{idx+1}/{len(test_files)}] {frag_id}: "
                  f"shape={stats['shape']}, patches={stats['num_patches']}, "
                  f"time={stats['time']:.1f}s, RAM={mem_before:.1f}→{mem_after:.1f}GB, ETA={eta:.0f}s")

    # 最终清理
    del model
    torch.cuda.empty_cache()
    gc.collect()

    if test_files:
        print(f"[{device}] Done. Total time: {total_time:.1f}s, Avg: {total_time/len(test_files):.1f}s/vol")
    print_memory_status("Final ", device_id)

    return predictions


# ==================== 双卡并行 ====================

def run_dual_gpu(
    test_files: List[Path],
    checkpoint: str,
    output_dir: Path,
) -> List[str]:
    """双卡并行推理"""

    # 均分文件
    mid = len(test_files) // 2
    files_gpu0 = test_files[:mid]
    files_gpu1 = test_files[mid:]

    print(f"\nDual GPU mode:")
    print(f"  GPU0: {len(files_gpu0)} volumes")
    print(f"  GPU1: {len(files_gpu1)} volumes")
    print(f"  Total RAM: {TOTAL_MEMORY_GB}GB, Margin: {MEMORY_MARGIN_GB}GB")

    preds0, preds1 = [], []

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future0 = executor.submit(
                run_single_gpu,
                files_gpu0,
                checkpoint,
                "cuda:0",
                output_dir,
                "[GPU0]",
            )
            future1 = executor.submit(
                run_single_gpu,
                files_gpu1,
                checkpoint,
                "cuda:1",
                output_dir,
                "[GPU1]",
            )

            # 等待结果，带异常处理
            try:
                preds0 = future0.result(timeout=36000)  # 10 小时超时
            except Exception as e:
                print(f"[ERROR] GPU0 failed: {e}")
                import traceback
                traceback.print_exc()

            try:
                preds1 = future1.result(timeout=36000)
            except Exception as e:
                print(f"[ERROR] GPU1 failed: {e}")
                import traceback
                traceback.print_exc()

    except Exception as e:
        print(f"[ERROR] ThreadPoolExecutor failed: {e}")
        import traceback
        traceback.print_exc()

    return preds0 + preds1


# ==================== 主流程 ====================

def main():
    print("=" * 70)
    print("Sliding Window Inference (nnUNet Style - Optimized v4)")
    print("=" * 70)
    print(f"Environment:    {'Kaggle' if USE_KAGGLE else 'Local'}")
    print(f"Mode:           {'Train Test' if USE_TRAIN_FOR_TEST else 'Submission'}")
    print(f"Dual GPU:       {USE_DUAL_GPU}")
    print(f"Checkpoint:     {Path(CHECKPOINT).name}")
    print(f"Patch Size:     {PATCH_SIZE}")
    print(f"Step Size:      {TILE_STEP_SIZE} (overlap={1-TILE_STEP_SIZE:.0%})")
    print(f"Patch Batch:    {PATCH_BATCH_SIZE}")
    print(f"Gaussian:       {USE_GAUSSIAN}")
    print(f"TTA:            {TTA_ENABLED} (2-flip: original + flip x)")
    print(f"Threshold:      {THRESHOLD}")
    print(f"Memory Config:  {TOTAL_MEMORY_GB}GB total, {MEMORY_MARGIN_GB}GB margin")
    print("=" * 70)

    # 初始内存状态
    print_memory_status("Initial ")

    # 查找测试文件
    print(f"\nScanning: {TEST_DIR}")
    test_files = sorted(
        list(TEST_DIR.glob("*.tif")) +
        list(TEST_DIR.glob("*.npy")) +
        list(TEST_DIR.glob("*.npz"))
    )

    if not test_files:
        print("ERROR: No test files found!")
        # 创建空的 submission.zip 以避免提交错误
        zip_path = OUTPUT_DIR / "submission.zip"
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            pass
        print(f"Created empty submission.zip")
        return

    print(f"Found {len(test_files)} files")

    # 本地测试限制
    if not USE_KAGGLE and len(test_files) > 6:
        print(f"Local mode: limiting to 6 samples")
        test_files = test_files[:6]

    # 预估计算量
    sample_shape = (320, 320, 320)
    steps = compute_steps(sample_shape, PATCH_SIZE, TILE_STEP_SIZE)
    patches_per_vol = np.prod([len(s) for s in steps])
    num_tta = 5 if TTA_ENABLED else 1
    total_forwards = patches_per_vol * num_tta

    print(f"\nEstimated per volume (320³):")
    print(f"  Patches:       {patches_per_vol}")
    print(f"  TTA forwards:  {total_forwards}")
    print(f"  Batch iters:   {math.ceil(patches_per_vol * num_tta / PATCH_BATCH_SIZE)}")

    # GPU 检查
    num_gpus = torch.cuda.device_count()
    print(f"\nGPU Status: {num_gpus} GPU(s) available")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU{i}: {props.name}, {props.total_memory / 1024**3:.1f}GB")

    # 运行推理
    t_start = time.time()

    if USE_DUAL_GPU and num_gpus >= 2:
        predictions = run_dual_gpu(test_files, CHECKPOINT, OUTPUT_DIR)
    else:
        if USE_DUAL_GPU and num_gpus < 2:
            print(f"WARNING: Dual GPU requested but only {num_gpus} available")
        predictions = run_single_gpu(test_files, CHECKPOINT, "cuda:0", OUTPUT_DIR, "Inference")

    total_time = time.time() - t_start
    print(f"\nTotal inference time: {total_time:.1f}s ({total_time/60:.1f}min)")

    # 如果 predictions 为空，扫描目录中已生成的文件
    if not predictions:
        print(f"\nWARNING: predictions list is empty, scanning output directory...")
        existing_tifs = list(OUTPUT_DIR.glob("*.tif"))
        predictions = [f.name for f in existing_tifs]
        print(f"  Found {len(predictions)} existing .tif files")

    # 验证输出
    print(f"\nVerifying {len(predictions)} predictions...")
    valid_count = 0
    for filename in predictions:
        file_path = OUTPUT_DIR / filename
        if file_path.exists():
            valid_count += 1
        else:
            print(f"  WARNING: Missing {filename}")

    print(f"  Valid files: {valid_count}/{len(predictions)}")

    # 打包 (即使没有文件也创建空 zip)
    print(f"\nCreating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for filename in predictions:
                file_path = OUTPUT_DIR / filename
                if file_path.exists():
                    zipf.write(file_path, filename)
                    if USE_KAGGLE:
                        file_path.unlink()

        print(f"\n{'=' * 70}")
        print(f"DONE!")
        print(f"  Submission: {zip_path}")
        print(f"  Files:      {valid_count}")
        if zip_path.exists():
            print(f"  Size:       {zip_path.stat().st_size / 1024 / 1024:.1f} MB")
        print(f"  Time:       {total_time:.1f}s")
        print(f"{'=' * 70}")
    except Exception as e:
        print(f"[ERROR] Failed to create submission.zip: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
