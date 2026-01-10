#!/usr/bin/env python3
"""
TPU v5e-8 Inference - Full-resolution Sliding Window

特点:
- 原始分辨率推理 (320³/256³/384³ 自适应)
- Sliding window (160³ patches, stride=80, 50% overlap)
- Gaussian weighting (nnU-Net 风格)
- 支持单进程和多进程模式
- BF16 autocast 加速
- CPU 累积避免 XLA 图膨胀
"""

import os
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import tifffile
from tqdm import tqdm
from scipy import ndimage
from scipy.ndimage import generate_binary_structure

# ==================== 手动配置 ====================
USE_TRAIN_FOR_TEST = True  # True=用 train 测试, False=用 test 提交
TRAIN_TEST_LIMIT = 50      # train as test 时只用前 N 张

# TPU 配置
PATCH_SIZE = 160
STRIDE = 80  # 50% overlap
BATCH_SIZE = 2  # TPU v5e 单核 16GB HBM，需要小 batch

# 性能开关
USE_XLA_BF16 = True    # BF16 autocast
WARMUP_ENABLED = True  # 首次推理前预热编译
TTA_ENABLED = True     # Test Time Augmentation (4x: 原始 + 3 flip)

# 后处理 (CPU)
HYSTERESIS_ENABLED = True
HYSTERESIS_HIGH = 0.7
HYSTERESIS_LOW = 0.5
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# 路径配置 (Kaggle TPU 环境)
CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/2/epoch_183_dice_0.5794.ckpt"
DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
OUTPUT_DIR = Path("/kaggle/working")

if USE_TRAIN_FOR_TEST:
    TEST_DIR = DATA_DIR / "train_images"
else:
    TEST_DIR = DATA_DIR / "test_images"

# 模型配置
MODEL_NAME = "segresnetds"
INIT_FILTERS = 32
# ================================================


def print_tpu_diagnostics():
    """打印 TPU 环境诊断信息"""
    print("\n" + "=" * 60)
    print("TPU DIAGNOSTICS")
    print("=" * 60)

    # 环境变量
    print("\n[Environment Variables]")
    tpu_vars = [
        'PJRT_DEVICE', 'TPU_NUM_DEVICES', 'XRT_TPU_CONFIG',
        'TPU_NAME', 'TPU_WORKER_HOSTNAMES', 'TPU_WORKER_ID',
        'CLOUD_TPU_TASK_ID', 'TPU_CHIPS_PER_HOST_BOUNDS',
    ]
    for var in tpu_vars:
        val = os.environ.get(var, '<not set>')
        print(f"  {var}: {val}")

    # Python 和 PyTorch 版本
    print(f"\n[Versions]")
    print(f"  Python: {sys.version}")
    print(f"  PyTorch: {torch.__version__}")

    try:
        import torch_xla
        print(f"  PyTorch/XLA: {torch_xla.__version__}")
    except Exception as e:
        print(f"  PyTorch/XLA: import failed - {e}")

    # XLA 设备检测
    print(f"\n[XLA Device Detection]")
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        device = torch_xla.device()
        print(f"  torch_xla.device(): {device}")

        # 尝试获取所有设备
        try:
            devices = xm.get_xla_supported_devices()
            print(f"  xm.get_xla_supported_devices(): {devices}")
        except Exception as e:
            print(f"  xm.get_xla_supported_devices(): failed - {e}")

    except Exception as e:
        print(f"  XLA device detection failed: {e}")

    # TPU 可用性测试
    print(f"\n[TPU Availability Test]")
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
        device = torch_xla.device()
        x = torch.randn(2, 2).to(device)
        y = x * 2
        result = y.cpu()  # .cpu() 隐式触发 XLA 执行
        print(f"  Simple compute test: PASSED")
        print(f"  Result shape: {result.shape}")
    except Exception as e:
        print(f"  Simple compute test: FAILED - {e}")

    print("=" * 60 + "\n")


def get_gaussian_weight(patch_size: Tuple[int, int, int],
                        sigma_scale: float = 1.0 / 8) -> np.ndarray:
    """生成 3D 高斯权重图 (nnU-Net 风格)"""
    d, h, w = patch_size
    center_d, center_h, center_w = d // 2, h // 2, w // 2
    sigma_d = d * sigma_scale
    sigma_h = h * sigma_scale
    sigma_w = w * sigma_scale

    zz, yy, xx = np.meshgrid(
        np.arange(d, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij"
    )

    gaussian = np.exp(
        -((zz - center_d) ** 2) / (2 * sigma_d ** 2)
        - ((yy - center_h) ** 2) / (2 * sigma_h ** 2)
        - ((xx - center_w) ** 2) / (2 * sigma_w ** 2)
    )

    return gaussian.astype(np.float32)


def _make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    """计算滑窗起始位置"""
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    last = dim - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def load_volume(path: Path) -> np.ndarray:
    """加载体积数据"""
    if path.suffix == ".npy":
        return np.load(path)
    elif path.suffix == ".npz":
        data = np.load(path)
        return data[list(data.files)[0]]
    elif path.suffix == ".tif":
        return tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def apply_hysteresis_3d(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """双阈值连通筛选 (CPU)"""
    strong = prob > t_high
    weak = prob > t_low

    struct = generate_binary_structure(3, 3)
    labeled, _ = ndimage.label(weak, structure=struct)

    strong_labels = set(np.unique(labeled[strong])) - {0}
    result = np.isin(labeled, list(strong_labels))
    return result.astype(np.uint8)


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """移除小于 min_size 的 3D 26-连通分量 (CPU)"""
    if min_size <= 0:
        return mask

    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(mask.astype(bool), structure=struct)
    if n_components == 0:
        return mask

    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled].astype(mask.dtype)


def _infer_init_filters(state_dict: dict, default_filters: int) -> int:
    """从权重推断 init_filters"""
    w = state_dict.get("encoder.conv_init.weight")
    if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
        return int(w.shape[0])
    return default_filters


def build_model(init_filters: int):
    """构建模型"""
    from monai.networks.nets import SegResNetDS, SegResNet

    if MODEL_NAME == "segresnetds":
        return SegResNetDS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=init_filters,
            dsdepth=3,
        )
    else:
        return SegResNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            init_filters=init_filters,
            dropout_prob=0.0,
        )


def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    gaussian_weight: np.ndarray,
    torch_xla_module,
) -> np.ndarray:
    """滑窗推理"""
    d, h, w = image.shape
    ps = PATCH_SIZE

    weighted_sum = np.zeros((d, h, w), dtype=np.float32)
    weight_sum = np.zeros((d, h, w), dtype=np.float32)

    z_starts = _make_starts(d, ps, STRIDE)
    y_starts = _make_starts(h, ps, STRIDE)
    x_starts = _make_starts(w, ps, STRIDE)

    patches = []
    positions = []
    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patch = image[z:z + ps, y:y + ps, x:x + ps]
                patches.append(patch)
                positions.append((z, y, x))

    total_patches = len(patches)

    model.eval()
    with torch.no_grad():
        for i in range(0, total_patches, BATCH_SIZE):
            batch_patches = patches[i:i + BATCH_SIZE]
            batch_positions = positions[i:i + BATCH_SIZE]
            actual_batch_size = len(batch_patches)

            # Padding 到固定 batch size
            if actual_batch_size < BATCH_SIZE:
                pad_count = BATCH_SIZE - actual_batch_size
                batch_patches = batch_patches + [batch_patches[-1]] * pad_count

            batch_np = np.stack(batch_patches)[:, None, :, :, :]
            batch_tensor = torch.from_numpy(batch_np).float().to(device)

            with torch.autocast("xla", dtype=torch.bfloat16, enabled=USE_XLA_BF16):
                logits = model(batch_tensor)
                if isinstance(logits, list):
                    logits = logits[0]

            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            probs = probs[:actual_batch_size]

            # CPU 传输 (隐式触发 XLA 执行)
            probs_np = probs.cpu().numpy()

            # CPU 累积
            for j, (z, y, x) in enumerate(batch_positions):
                weighted_sum[z:z + ps, y:y + ps, x:x + ps] += probs_np[j] * gaussian_weight
                weight_sum[z:z + ps, y:y + ps, x:x + ps] += gaussian_weight

    return weighted_sum / np.maximum(weight_sum, 1e-8)


def inference_single_volume(
    model: torch.nn.Module,
    image_path: Path,
    device: torch.device,
    gaussian_weight: np.ndarray,
    torch_xla_module,
) -> np.ndarray:
    """单样本推理 (支持 TTA)"""
    # 加载数据
    image = load_volume(image_path)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    else:
        image = image.astype(np.float32)

    # TTA: 4 次推理 (原始 + 3 flip)
    if TTA_ENABLED:
        tta_transforms = [
            (lambda x: x, lambda x: x),                    # 原始
            (lambda x: np.flip(x, 0), lambda x: np.flip(x, 0)),  # flip z
            (lambda x: np.flip(x, 1), lambda x: np.flip(x, 1)),  # flip y
            (lambda x: np.flip(x, 2), lambda x: np.flip(x, 2)),  # flip x
        ]
        prob_maps = []
        for i, (forward_fn, inverse_fn) in enumerate(tta_transforms):
            aug_image = np.ascontiguousarray(forward_fn(image))
            prob = sliding_window_inference(model, aug_image, device, gaussian_weight, torch_xla_module)
            prob = np.ascontiguousarray(inverse_fn(prob))
            prob_maps.append(prob)
        prob_map = np.mean(prob_maps, axis=0)
    else:
        prob_map = sliding_window_inference(model, image, device, gaussian_weight, torch_xla_module)

    # 后处理 (CPU)
    if HYSTERESIS_ENABLED:
        pred = apply_hysteresis_3d(prob_map, t_high=HYSTERESIS_HIGH, t_low=HYSTERESIS_LOW)
    else:
        pred = (prob_map > 0.5).astype(np.uint8)

    if POSTPROCESS_RM_SMALL and POSTPROCESS_MIN_SIZE > 0:
        pred = remove_small_components(pred, POSTPROCESS_MIN_SIZE)

    return pred


def run_single_process(state_dict: dict, init_filters: int, test_files: list,
                       gaussian_weight: np.ndarray, global_start: float):
    """单进程模式"""
    import torch_xla

    device = torch_xla.device()
    print(f"[Single Process] Device: {device}")

    # 构建模型
    model = build_model(init_filters)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("[Single Process] Model loaded")

    # Warmup: 预热编译
    if WARMUP_ENABLED:
        print("[Single Process] Warming up...")
        dummy = torch.zeros(
            BATCH_SIZE, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE,
            dtype=torch.float32, device=device
        )
        with torch.no_grad():
            with torch.autocast("xla", dtype=torch.bfloat16, enabled=USE_XLA_BF16):
                out = model(dummy)
                if isinstance(out, list):
                    out = out[0]
                # 强制同步：将结果传回 CPU
                _ = out.cpu()
        print("[Single Process] Warmup done")

    # 推理循环
    print(f"\n[Single Process] Processing {len(test_files)} volumes...")
    predictions = []

    pbar_vol = tqdm(test_files, desc="Volumes", unit="vol")
    for file_idx, img_path in enumerate(pbar_vol):
        frag_id = img_path.stem
        pbar_vol.set_postfix({"file": frag_id[:12]})
        vol_start = time.time()

        pred = inference_single_volume(model, img_path, device, gaussian_weight, torch_xla)

        # 保存
        output_path = OUTPUT_DIR / f"{frag_id}.tif"
        tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

        vol_elapsed = time.time() - vol_start
        pbar_vol.set_postfix({
            "file": frag_id[:12],
            "fg": f"{pred.mean():.3f}",
            "t": f"{vol_elapsed:.1f}s"
        })

    return predictions


def main():
    """主入口"""
    global_start = time.time()

    print("=" * 60)
    print("TPU Inference - Full-Resolution Sliding Window")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Patch: {PATCH_SIZE}^3, Stride: {STRIDE}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  BF16: {USE_XLA_BF16}")
    print(f"  TTA: {TTA_ENABLED} (4x: original + 3 flips)")
    print(f"  Hysteresis: {HYSTERESIS_ENABLED} (high={HYSTERESIS_HIGH}, low={HYSTERESIS_LOW})")
    print("=" * 60)

    # 打印诊断信息
    print_tpu_diagnostics()

    # 准备输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 生成高斯权重
    print("Generating Gaussian weights...")
    gaussian_weight = get_gaussian_weight(
        (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE),
        sigma_scale=1.0 / 8
    )
    print(f"  center={gaussian_weight[PATCH_SIZE//2, PATCH_SIZE//2, PATCH_SIZE//2]:.4f}")

    # 加载 checkpoint
    print(f"Loading checkpoint: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters", {})

    state_dict = {
        k.replace("model.", ""): v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("model.")
    }

    init_filters = hparams.get("init_filters", None)
    if init_filters is None:
        init_filters = _infer_init_filters(state_dict, INIT_FILTERS)
    print(f"  Model: {MODEL_NAME}, init_filters={init_filters}")

    # 扫描测试文件
    print(f"Scanning test files: {TEST_DIR}")
    test_files = sorted(
        list(TEST_DIR.glob("*.tif"))
        + list(TEST_DIR.glob("*.npy"))
        + list(TEST_DIR.glob("*.npz"))
    )

    if not test_files:
        raise FileNotFoundError(f"No test files found in {TEST_DIR}")

    print(f"  Found {len(test_files)} files")

    # Train as test: 限制数量
    if USE_TRAIN_FOR_TEST and len(test_files) > TRAIN_TEST_LIMIT:
        test_files = test_files[:TRAIN_TEST_LIMIT]
        print(f"  Limited to {TRAIN_TEST_LIMIT} files (train as test mode)")

    # 运行推理 (单进程模式)
    print(f"\nStarting inference (TTA={TTA_ENABLED})...")
    predictions = run_single_process(
        state_dict, int(init_filters), test_files, gaussian_weight, global_start
    )

    # 打包 zip
    print("\nCreating submission.zip...")
    zip_path = OUTPUT_DIR / "submission.zip"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for filename in predictions:
            file_path = OUTPUT_DIR / filename
            if file_path.exists():
                zipf.write(file_path, filename)

    total_time = time.time() - global_start
    zip_size_mb = zip_path.stat().st_size / 1024 / 1024

    print("=" * 60)
    print(f"Submission: {zip_path}")
    print(f"Files: {len(predictions)}")
    print(f"Size: {zip_size_mb:.1f} MB")
    print(f"Total time: {total_time:.1f}s")
    if predictions:
        print(f"Avg per volume: {total_time / len(predictions):.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
