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
def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip().lower()
    if v in {"1", "true", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid env var {name}={v!r} (expected bool-like 0/1/true/false)")


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return int(v)


def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return float(v)


USE_KAGGLE = _env_bool("USE_KAGGLE", True)
USE_TRAIN_FOR_TEST = _env_bool("USE_TRAIN_FOR_TEST", True)
USE_DUAL_GPU = _env_bool("USE_DUAL_GPU", True)

# ==================== 提交/自检配置 ====================
# Kaggle 评测端很多时候只返回 “Submission failed” 而不展示详细日志。
# 这类失败最常见的原因其实是：submission.zip 缺文件/文件名不对/输出 dtype 或 shape 不对。
# 为了避免“看起来跑完了但其实 zip 不合规”，这里默认启用严格校验。
FAIL_ON_INCOMPLETE_SUBMISSION = _env_bool("FAIL_ON_INCOMPLETE_SUBMISSION", True)

# 可选：跑 task 时清理本次期望的输出文件，避免旧文件“误通过校验/误打包”
CLEAN_EXPECTED_OUTPUTS = _env_bool("CLEAN_EXPECTED_OUTPUTS", False)

# 可选：仅跑推理与校验，不生成 submission.zip（用于本地压力测试）
SKIP_ZIP = _env_bool("SKIP_ZIP", False)

# ==================== 显存模拟/限制（可选） ====================
# 说明：
# - PyTorch 不能真正把 GPU “硬切”成 16GB，但可以限制本进程 allocator 的最大占用比例，
#   用来在本地复现 Kaggle T4(16GB) 的 OOM 风险。
# - 若你的卡本来就是 16GB，可保持为 None。
GPU_MEMORY_LIMIT_GB: Optional[float] = _env_float("GPU_MEMORY_LIMIT_GB", None)

# 本地快速自测：限制处理的 volume 数；设为 None 表示不限制
LOCAL_MAX_FILES: Optional[int] = _env_int("LOCAL_MAX_FILES", 6)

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
# 支持用环境变量覆盖（用于本地/任务调参）
PATCH_BATCH_SIZE = _env_int("PATCH_BATCH_SIZE", PATCH_BATCH_SIZE) or PATCH_BATCH_SIZE
if PATCH_BATCH_SIZE <= 0:
    raise ValueError(f"PATCH_BATCH_SIZE must be >= 1, got {PATCH_BATCH_SIZE}")

# ==================== TTA 配置 ====================
TTA_ENABLED = True  # 2-flip TTA (原始 + flip x)
TTA_ENABLED = _env_bool("TTA_ENABLED", TTA_ENABLED)

# ==================== 后处理 ====================
THRESHOLD = 0.5
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# ==================== 调试配置 ====================
VERBOSE = True
VERBOSE = _env_bool("VERBOSE", VERBOSE)

if (LOCAL_MAX_FILES is not None) and (LOCAL_MAX_FILES <= 0):
    raise ValueError(f"LOCAL_MAX_FILES must be >= 1 or unset, got {LOCAL_MAX_FILES}")
if (GPU_MEMORY_LIMIT_GB is not None) and (GPU_MEMORY_LIMIT_GB <= 0):
    raise ValueError(f"GPU_MEMORY_LIMIT_GB must be > 0 or unset, got {GPU_MEMORY_LIMIT_GB}")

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
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    DATA_DIR = Path("../data")
    CHECKPOINT = LOCAL_CHECKPOINT
    if USE_TRAIN_FOR_TEST:
        TEST_DIR = DATA_DIR / "raw" / "train_images"
    else:
        TEST_DIR = DATA_DIR / "raw" / "test_images"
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

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}

    # 兼容：有些 ckpt 没有保存 init_filters（或保存为 None），会导致建模与权重 shape 不匹配。
    init_filters = hparams.get('init_filters', None)
    if init_filters is None:
        w = state_dict.get("encoder.conv_init.weight")
        if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
            init_filters = int(w.shape[0])
            print(f"  [INFO] init_filters not found in ckpt; inferred init_filters={init_filters} from encoder.conv_init.weight")
        else:
            init_filters = INIT_FILTERS

    model = build_model(
        name=MODEL_NAME,
        in_channels=1,
        out_channels=2,
        init_filters=int(init_filters),
        dropout_prob=0.0,
    )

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
    stats['num_forwards'] = len(slicers) * (len(get_tta_transforms()) if TTA_ENABLED else 1)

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
    torch.cuda.set_device(device_id)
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
        with torch.cuda.device(device_id):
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
    with torch.cuda.device(device_id):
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

        # 任意一张卡失败都直接抛错，避免生成“不完整 submission.zip”导致 Kaggle 端无日志失败
        preds0 = future0.result(timeout=36000)  # 10 小时超时
        preds1 = future1.result(timeout=36000)

    return preds0 + preds1


def get_expected_prediction_filenames(test_files: List[Path]) -> List[str]:
    """根据输入文件列表生成期望的输出文件名（zip 内部 arcname）"""
    return [f"{p.stem}.tif" for p in test_files]


def get_tiff_metadata(path: Path) -> Tuple[Tuple[int, ...], str]:
    """快速读取 tif 的 shape/dtype（优先走元数据，不整块载入）"""
    try:
        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0]
            return tuple(series.shape), str(series.dtype)
    except Exception:
        arr = tifffile.imread(str(path))
        return tuple(arr.shape), str(arr.dtype)


def apply_gpu_memory_limit(limit_gb: Optional[float], device_ids: List[int]) -> None:
    """限制本进程可用 GPU 显存（用于本地模拟 16GB）。"""
    if limit_gb is None:
        return
    if torch.cuda.device_count() <= 0:
        print("[WARN] GPU_MEMORY_LIMIT_GB is set but no CUDA device is available.")
        return

    for device_id in device_ids:
        try:
            props = torch.cuda.get_device_properties(device_id)
            total_gb = props.total_memory / (1024 ** 3)
            if total_gb <= 0:
                continue

            fraction = min(1.0, float(limit_gb) / float(total_gb))
            fraction = max(0.01, fraction)
            torch.cuda.set_per_process_memory_fraction(fraction, device=device_id)
            print(
                f"[GPU] Limit cuda:{device_id}: fraction={fraction:.3f} "
                f"(~{limit_gb:.1f}GB of {total_gb:.1f}GB total)"
            )
        except Exception as e:
            print(f"[WARN] Failed to set per-process memory fraction for cuda:{device_id}: {e}")


def verify_outputs_strict(
    *,
    expected_filenames: List[str],
    output_dir: Path,
    check_format: bool = True,
) -> None:
    """严格校验输出是否齐全且格式合理，避免“无日志提交失败”"""
    missing = [name for name in expected_filenames if not (output_dir / name).exists()]
    if missing:
        sample = ", ".join(missing[:10])
        raise RuntimeError(
            f"Missing {len(missing)}/{len(expected_filenames)} prediction files in {output_dir}. "
            f"Examples: {sample}"
        )

    if not check_format:
        return

    # 只检查前几个，避免对大测试集增加太多 IO
    for name in expected_filenames[:3]:
        shape, dtype = get_tiff_metadata(output_dir / name)
        if len(shape) != 3:
            raise RuntimeError(f"Invalid prediction shape for {name}: shape={shape} (expected 3D volume)")
        if dtype != "uint8":
            raise RuntimeError(f"Invalid prediction dtype for {name}: dtype={dtype} (expected uint8)")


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

    if USE_TRAIN_FOR_TEST:
        print(
            "\n[WARN] USE_TRAIN_FOR_TEST=True: 当前会对 train_images 生成预测，仅用于本地自测/调参。\n"
            "       真实提交请设 USE_TRAIN_FOR_TEST=False（使用 test_images），否则 submission.zip 往往会缺 test 文件。\n"
        )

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
        raise FileNotFoundError(f"No test files found under: {TEST_DIR}")

    print(f"Found {len(test_files)} files")

    # 本地测试限制
    if (not USE_KAGGLE) and (LOCAL_MAX_FILES is not None) and (len(test_files) > LOCAL_MAX_FILES):
        print(f"Local mode: limiting to {LOCAL_MAX_FILES} samples")
        test_files = test_files[:LOCAL_MAX_FILES]

    expected_filenames = get_expected_prediction_filenames(test_files)

    # 可选：清理本次“期望输出”对应的旧文件，防止旧结果误通过校验
    if CLEAN_EXPECTED_OUTPUTS:
        removed = 0
        for name in expected_filenames:
            p = OUTPUT_DIR / name
            if p.exists():
                try:
                    p.unlink()
                    removed += 1
                except Exception as e:
                    raise RuntimeError(f"Failed to remove existing output {p}: {e}")
        if removed > 0:
            print(f"Cleaned {removed} existing prediction files in {OUTPUT_DIR}")

    # 预估计算量
    sample_shape = (320, 320, 320)
    steps = compute_steps(sample_shape, PATCH_SIZE, TILE_STEP_SIZE)
    patches_per_vol = np.prod([len(s) for s in steps])
    num_tta = len(get_tta_transforms()) if TTA_ENABLED else 1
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

    # 本地模拟 16GB 显存（可选）：必须在加载模型前设置
    if GPU_MEMORY_LIMIT_GB is not None:
        apply_gpu_memory_limit(
            GPU_MEMORY_LIMIT_GB,
            device_ids=[0] if (not USE_DUAL_GPU or num_gpus < 2) else [0, 1],
        )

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

    # 严格校验：缺文件/格式不对直接报错（避免 Kaggle 端无日志失败）
    if (not USE_TRAIN_FOR_TEST) or FAIL_ON_INCOMPLETE_SUBMISSION:
        verify_outputs_strict(
            expected_filenames=expected_filenames,
            output_dir=OUTPUT_DIR,
            check_format=True,
        )
    print(f"\nVerified predictions: {len(expected_filenames)}/{len(expected_filenames)}")

    # 打包：按 expected_filenames 顺序写入，确保 zip 内部无子目录且不混入多余文件
    if SKIP_ZIP:
        print("\nSKIP_ZIP=1: skip creating submission.zip")
        return

    print(f"\nCreating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for filename in expected_filenames:
                file_path = OUTPUT_DIR / filename
                zipf.write(file_path, filename)
                if USE_KAGGLE:
                    file_path.unlink()

        print(f"\n{'=' * 70}")
        print(f"DONE!")
        print(f"  Submission: {zip_path}")
        print(f"  Files:      {len(expected_filenames)}")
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
