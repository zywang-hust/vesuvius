#!/usr/bin/env python3
"""
推理脚本 - 单模型推理，支持双 GPU 分流 + Hysteresis

顶部手动配置:
- USE_KAGGLE: Kaggle/本地
- USE_TRAIN_FOR_TEST: 用 train_images 测试/用 test_images 提交
- USE_DUAL_GPU: 双 GPU 并行/单 GPU
"""

import os
import sys
import zipfile
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Optional dependency used for fast connected-component filtering on CPU.
# The user requested this postprocess to be enabled by default; fail loudly if SciPy is unavailable.
try:
    from scipy import ndimage
    from scipy.ndimage import generate_binary_structure
except Exception as e:  # pragma: no cover
    ndimage = None
    generate_binary_structure = None
    _SCIPY_IMPORT_ERROR = e

# ==================== 手动配置 (修改这里) ====================
USE_KAGGLE = True              # True=Kaggle环境, False=本地
USE_TRAIN_FOR_TEST = False    # True=用train测试(多样本), False=用test提交
USE_DUAL_GPU = True            # True=双GPU并行, False=单GPU

# ==================== 后处理 (默认关闭) ====================
# rm_small_100: 先二值化，再在模型分辨率上移除 < min_size 的 26-连通分量。
POSTPROCESS_RM_SMALL = False
POSTPROCESS_MIN_SIZE = 100

# ==================== Hysteresis Thresholding (双阈值) ====================
# 经验值: t_high=0.7, t_low=0.5。
# 性质: 当 t_low = simple_threshold 时，Hysteresis ⊆ Simple。
HYSTERESIS_ENABLED = True
HYSTERESIS_HIGH = 0.7
HYSTERESIS_LOW = 0.5
# =======================================================================

# Kaggle checkpoint 路径
KAGGLE_CHECKPOINT = "/kaggle/input/segresnet-deeps/pytorch/default/12/label_smooth.ckpt"
# ==============================================================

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

    # 仅 Kaggle 环境安装依赖
    os.system("pip install -q monai tifffile")
else:
    print("💻 Local Environment")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    DATA_DIR = Path("../../data")
    CHECKPOINT = "../../logs/segresnet_seqsplit_1210_1621/checkpoints/epoch_153_dice_0.7368.ckpt"
    TEST_DIR = DATA_DIR / "npy_160" / "images"
    OUTPUT_DIR = Path("../../outputs/inference")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================== 推理配置 ====================
MODEL_INPUT_SIZE = (160, 160, 160)
TTA_ENABLED = True
THRESHOLD = 0.5
# ================================================

# 依赖
try:
    import tifffile
except ImportError:
    os.system("pip install -q tifffile")
    import tifffile

if not USE_KAGGLE:
    from core.models import build_model
else:
    from monai.networks.nets import SegResNet, SegResNetDS

    def build_model(name, in_channels, out_channels, init_filters, dropout_prob):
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
    """8 种翻转组合 (z, y, x)。"""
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
    """翻转 (C, D, H, W)。"""
    if flip_z:
        x = torch.flip(x, dims=[1])
    if flip_y:
        x = torch.flip(x, dims=[2])
    if flip_x:
        x = torch.flip(x, dims=[3])
    return x


def create_tta_batch(image: torch.Tensor) -> torch.Tensor:
    """生成 TTA batch: (8, 1, D, H, W)。"""
    transforms = get_tta_transforms()
    tta_images = []
    for flip_z, flip_y, flip_x in transforms:
        aug = apply_flip(image, flip_z, flip_y, flip_x)
        tta_images.append(aug)
    return torch.stack(tta_images, dim=0)


def reverse_tta_batch(probs: torch.Tensor) -> torch.Tensor:
    """反转 TTA 预测 (8, D, H, W)。"""
    transforms = get_tta_transforms()
    reversed_probs = []
    for i, (flip_z, flip_y, flip_x) in enumerate(transforms):
        prob = probs[i].unsqueeze(0)
        prob = apply_flip(prob, flip_z, flip_y, flip_x)
        reversed_probs.append(prob.squeeze(0))
    return torch.stack(reversed_probs, dim=0)


def load_volume(path: Path) -> np.ndarray:
    """加载体积 (npy/npz/tif)。"""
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
    """移除 < min_size 的 3D 26-连通分量 (D,H,W)。"""
    if min_size <= 0:
        return mask

    if ndimage is None or generate_binary_structure is None:  # pragma: no cover
        raise ImportError(
            "SciPy is required for POSTPROCESS_RM_SMALL, but could not be imported. "
            f"Original import error: {_SCIPY_IMPORT_ERROR!r}"
        )

    # 26-连通：与 postprocess_eval.py 一致
    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(mask.astype(bool), structure=struct)
    if n_components == 0:
        return mask

    # label=0 为背景
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labeled].astype(mask.dtype)


def apply_hysteresis_3d(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """双阈值连通筛选 (D,H,W)。"""
    if ndimage is None or generate_binary_structure is None:
        raise ImportError(f"SciPy required for Hysteresis: {_SCIPY_IMPORT_ERROR!r}")

    # strong/weak
    strong = prob > t_high
    weak = prob > t_low

    # 26-连通
    struct = generate_binary_structure(3, 3)
    labeled, n_components = ndimage.label(weak, structure=struct)

    # 取包含 strong 的分量
    strong_labels = set(np.unique(labeled[strong])) - {0}

    # 只保留包含 strong 的分量
    result = np.isin(labeled, list(strong_labels))

    return result.astype(np.uint8)


def inference_single(
    model: torch.nn.Module,
    volume: np.ndarray,
    device: str = "cuda",
) -> np.ndarray:
    """单样本推理 (含 TTA)。"""
    # 1) 预处理
    if volume.ndim == 3:
        image_t = torch.from_numpy(volume).float().div(255.0).unsqueeze(0)
    elif volume.ndim == 4 and volume.shape[0] == 1:
        image_t = torch.from_numpy(volume[0]).float().div(255.0).unsqueeze(0)
    else:
        raise ValueError(f"Unexpected shape: {volume.shape}")

    original_shape = volume.shape if volume.ndim == 3 else volume.shape[1:]

    # Resize -> MODEL_INPUT_SIZE
    image_t = F.interpolate(
        image_t.unsqueeze(0),
        size=MODEL_INPUT_SIZE,
        mode='trilinear',
        align_corners=False,
    ).squeeze(0)

    # 2) TTA
    if TTA_ENABLED:
        tta_batch = create_tta_batch(image_t)
    else:
        tta_batch = image_t.unsqueeze(0)

    # 3) 推理
    tta_batch = tta_batch.to(device)
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            logits = model(tta_batch)
            # SegResNetDS 返回 list，取第一个（原分辨率）
            if isinstance(logits, list):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1)[:, 1]

    # 4) 反转 TTA + 平均
    if TTA_ENABLED:
        probs_aligned = reverse_tta_batch(probs)
        prob_avg = probs_aligned.mean(dim=0)
    else:
        prob_avg = probs[0]

    # 5) 二值化：Hysteresis 或简单阈值
    if HYSTERESIS_ENABLED:
        # Hysteresis 在 CPU 上做
        prob_cpu = prob_avg.cpu().numpy()
        pred_small_np = apply_hysteresis_3d(
            prob_cpu,
            t_high=HYSTERESIS_HIGH,
            t_low=HYSTERESIS_LOW,
        )
        pred_small = torch.from_numpy(pred_small_np).to(device=device).byte()
    else:
        # 简单阈值
        pred_small = (prob_avg > THRESHOLD).byte()

    # 5.1) rm_small_100：模型分辨率上做
    if POSTPROCESS_RM_SMALL and POSTPROCESS_MIN_SIZE > 0:
        pred_small_np = pred_small.detach().to("cpu").numpy()
        pred_small_np = remove_small_components(pred_small_np, POSTPROCESS_MIN_SIZE)
        pred_small = torch.from_numpy(pred_small_np).to(device=device).byte()

    # 6) Resize 回原尺寸
    pred = F.interpolate(
        pred_small.unsqueeze(0).unsqueeze(0).float(),
        size=original_shape,
        mode='trilinear',
        align_corners=False,
    ).squeeze(0).squeeze(0)
    pred = (pred > 0.5).byte().cpu().numpy()  # 重新二值化

    return pred


def main():
    print("="*60)
    print("🔮 Inference Script (Single Checkpoint + Hysteresis)")
    print("="*60)
    print(f"Environment: {'Kaggle' if USE_KAGGLE else 'Local'}")
    print(f"Mode: {'Train Test' if USE_TRAIN_FOR_TEST else 'Submission'}")
    print(f"GPU Mode: {'Dual GPU' if USE_DUAL_GPU else 'Single GPU'}")
    print(f"Test Dir: {TEST_DIR}")
    print(f"TTA: {TTA_ENABLED}")
    if HYSTERESIS_ENABLED:
        print(f"Hysteresis:  t_high={HYSTERESIS_HIGH}, t_low={HYSTERESIS_LOW} (已验证 +1.25%)")
    else:
        print(f"Threshold:   {THRESHOLD}")
    if POSTPROCESS_RM_SMALL:
        print(f"Postprocess: rm_small (min_size={POSTPROCESS_MIN_SIZE})")
    print("="*60)

    # 1) 加载模型
    print("\n📥 Loading model...")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', 32),
        dropout_prob=hparams.get('dropout_prob', 0.2),
    )

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval()

    # 双 GPU 分流
    if USE_DUAL_GPU and torch.cuda.device_count() >= 2:
        print(f"✅ Using 2 GPUs: cuda:0 and cuda:1")

        # GPU0 模型
        model_gpu0 = model.to("cuda:0")

        # GPU1 模型：避免 CPU deepcopy
        model_gpu1 = build_model(
            name='segresnetds',
            in_channels=1,
            out_channels=2,
            init_filters=hparams.get('init_filters', 32),
            dropout_prob=hparams.get('dropout_prob', 0.2),
        )
        model_gpu1.load_state_dict(state_dict)
        model_gpu1 = model_gpu1.to("cuda:1")
        model_gpu1.eval()
    else:
        if USE_DUAL_GPU:
            print(f"⚠️  Only {torch.cuda.device_count()} GPU available, using single GPU")
        model_gpu0 = model.to("cuda:0")
        model_gpu1 = None

    # 2) 查找测试文件
    print(f"\n📂 Scanning test files...")
    test_files = sorted(list(TEST_DIR.glob("*.tif")) +
                       list(TEST_DIR.glob("*.npy")) +
                       list(TEST_DIR.glob("*.npz")))

    if not test_files:
        print("❌ No test files found!")
        return

    print(f"✅ Found {len(test_files)} files")

    # 测试模式：限制样本数
    if USE_TRAIN_FOR_TEST and len(test_files) > 50:
        print(f"⚠️  Test mode: processing first 50 samples only")
        test_files = test_files[:50]

    # 本地环境：限制样本数
    if not USE_KAGGLE and len(test_files) > 6:
        print(f"⚠️  Local mode: processing first 6 files only")
        test_files = test_files[:6]

    # 3) 推理
    print(f"\n🚀 Processing {len(test_files)} volumes...")
    predictions = []

    if model_gpu1 is not None:
        # 双 GPU 并行
        from concurrent.futures import ThreadPoolExecutor

        def process_on_gpu(gpu_id, files):
            """在指定 GPU 上处理文件列表"""
            model = model_gpu0 if gpu_id == 0 else model_gpu1
            device = f"cuda:{gpu_id}"
            results = []

            # 进度条
            pbar = tqdm(files, desc=f"GPU{gpu_id}", position=gpu_id, leave=True)
            for img_path in pbar:
                frag_id = img_path.stem
                pbar.set_postfix({"file": frag_id[:12]})

                vol = load_volume(img_path)
                pred = inference_single(model, vol, device)
                results.append((frag_id, pred))

                # 清理内存
                del vol
                import gc
                gc.collect()

            return results

        # 分配任务
        mid = len(test_files) // 2
        files_gpu0 = test_files[:mid]
        files_gpu1 = test_files[mid:]

        print(f"   GPU0: {len(files_gpu0)} samples")
        print(f"   GPU1: {len(files_gpu1)} samples")
        print(f"   Total: {len(test_files)} samples")
        print()

        with ThreadPoolExecutor(max_workers=2) as executor:
            future0 = executor.submit(process_on_gpu, 0, files_gpu0)
            future1 = executor.submit(process_on_gpu, 1, files_gpu1)

            results0 = future0.result()
            results1 = future1.result()

        all_results = results0 + results1
    else:
        # 单 GPU
        all_results = []
        for img_path in tqdm(test_files, desc="Inference"):
            frag_id = img_path.stem
            vol = load_volume(img_path)
            pred = inference_single(model_gpu0, vol, "cuda:0")
            all_results.append((frag_id, pred))

    # 4) 保存
    print(f"\n💾 Saving predictions...")
    for frag_id, pred in tqdm(all_results, desc="Saving"):
        output_path = OUTPUT_DIR / f"{frag_id}.tif"
        tifffile.imwrite(str(output_path), pred)
        predictions.append(output_path.name)

        if not USE_KAGGLE:
            print(f"  {frag_id}: {pred.shape}, fg_ratio={pred.mean():.3f}")

    # 5) 打包
    print(f"\n📦 Creating submission.zip...")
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
