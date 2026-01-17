#!/usr/bin/env python3
"""
滑窗推理导出 - nnUNet 风格

对 val volume 用 sliding window 在原始分辨率推理，导出 image + pred + label
"""

import sys
from pathlib import Path
import zipfile

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.models import build_model
from data.dataset import split_sequential

# ==================== 配置 ====================
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/patch160_fullres_f32_0106_1240/checkpoints/epoch_143_dice_0.5724.ckpt"
DATA_DIR = "/root/lanyun-tmp/kaggle/data/npy_fullres"
OUT_DIR = "/root/lanyun-tmp/kaggle/export_patch_pred"

PATCH_SIZE = (160, 160, 160)
TILE_STEP_SIZE = 0.5  # 50% overlap
USE_GAUSSIAN = True
SIGMA_SCALE = 1.0 / 8

THRESHOLD = 0.5
NUM_SAMPLES = 5
DEVICE = "cuda"
# ==============================================


def compute_gaussian(tile_size, sigma_scale=1.0/8, dtype=torch.float32, device='cuda'):
    """计算高斯权重图 (nnUNet 风格)"""
    tmp = np.zeros(tile_size)
    center_coords = [i // 2 for i in tile_size]
    sigmas = [i * sigma_scale for i in tile_size]
    tmp[tuple(center_coords)] = 1
    gaussian_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)
    gaussian_map = torch.from_numpy(gaussian_map).to(dtype=dtype, device=device)
    gaussian_map /= gaussian_map.max()
    # 避免 0
    mask = gaussian_map == 0
    gaussian_map[mask] = gaussian_map[~mask].min()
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


def load_model(checkpoint_path: str):
    """加载模型"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', 32),
        dropout_prob=0.0,
    )

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(DEVICE)


def pad_if_needed(image, patch_size):
    """如果图像小于 patch_size，进行 padding"""
    shape = image.shape
    pad_needed = [max(0, p - s) for s, p in zip(shape, patch_size)]
    if any(p > 0 for p in pad_needed):
        pad_width = [(0, p) for p in pad_needed]
        image = np.pad(image, pad_width, mode='constant', constant_values=0)
    return image, shape  # 返回原始 shape 用于裁剪


def sliding_window_inference(model, image: np.ndarray, patch_size, step_size, use_gaussian=True):
    """
    滑窗推理 (nnUNet 风格)

    image: (D, H, W) 原始分辨率
    返回: (D, H, W) 概率图
    """
    orig_shape = image.shape

    # Padding if needed
    image_padded, _ = pad_if_needed(image, patch_size)
    padded_shape = image_padded.shape

    # 计算滑窗步长
    steps = compute_steps(padded_shape, patch_size, step_size)
    print(f"    Steps: {[len(s) for s in steps]} = {np.prod([len(s) for s in steps])} patches")

    # 预分配
    predicted_logits = torch.zeros((2, *padded_shape), dtype=torch.float32, device=DEVICE)
    n_predictions = torch.zeros(padded_shape, dtype=torch.float32, device=DEVICE)

    # 高斯权重
    if use_gaussian:
        gaussian = compute_gaussian(patch_size, sigma_scale=SIGMA_SCALE, device=DEVICE)
    else:
        gaussian = torch.ones(patch_size, device=DEVICE)

    # 滑窗推理
    total_patches = np.prod([len(s) for s in steps])
    patch_idx = 0

    with torch.no_grad():
        for sx in steps[0]:
            for sy in steps[1]:
                for sz in steps[2]:
                    patch_idx += 1

                    # 提取 patch
                    patch = image_padded[sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]]

                    # 准备输入
                    x = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

                    # 推理
                    logits = model(x)
                    if isinstance(logits, list):
                        logits = logits[0]
                    pred = logits[0]  # (2, D, H, W)

                    # 加权累加
                    predicted_logits[:, sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]] += pred * gaussian
                    n_predictions[sx:sx+patch_size[0], sy:sy+patch_size[1], sz:sz+patch_size[2]] += gaussian

    # 归一化
    predicted_logits /= n_predictions.unsqueeze(0)

    # Softmax 得到概率
    prob = torch.softmax(predicted_logits, dim=0)[1]  # (D, H, W)
    prob = prob.cpu().numpy()

    # 裁剪回原始尺寸
    prob = prob[:orig_shape[0], :orig_shape[1], :orig_shape[2]]

    return prob


def main():
    print(f"\n{'='*60}")
    print("Sliding Window Inference (nnUNet Style)")
    print(f"{'='*60}")
    print(f"Checkpoint:  {CHECKPOINT}")
    print(f"Data:        {DATA_DIR}")
    print(f"Patch Size:  {PATCH_SIZE}")
    print(f"Step Size:   {TILE_STEP_SIZE} (overlap={1-TILE_STEP_SIZE:.0%})")
    print(f"Gaussian:    {USE_GAUSSIAN}")
    print(f"Samples:     {NUM_SAMPLES}")
    print(f"{'='*60}\n")

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    print("Loading model...")
    model = load_model(CHECKPOINT)
    print("Model loaded.\n")

    # 获取 validation 数据
    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Total validation samples: {len(val_images)}")
    print(f"Exporting first {NUM_SAMPLES} samples...\n")

    exported_files = []

    for i in range(min(NUM_SAMPLES, len(val_images))):
        img_path = val_images[i]
        lbl_path = val_labels[i]
        vol_id = Path(img_path).stem

        print(f"[{i+1}/{NUM_SAMPLES}] Processing {vol_id}...")

        # 加载数据
        image = np.load(img_path)
        label = np.load(lbl_path)

        # 处理 channel 维度
        if image.ndim == 4:
            image = image[0]
        if label.ndim == 4:
            label = label[0]

        print(f"    Shape: {image.shape}")

        # 滑窗推理
        prob = sliding_window_inference(model, image, PATCH_SIZE, TILE_STEP_SIZE, USE_GAUSSIAN)
        pred = (prob > THRESHOLD).astype(np.uint8)

        # 转换 image 到 uint8 [0, 255]
        if image.max() <= 1.0:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image.astype(np.uint8)

        # 保存为 tif
        img_file = out_dir / f"{vol_id}_image.tif"
        pred_file = out_dir / f"{vol_id}_pred.tif"
        label_file = out_dir / f"{vol_id}_label.tif"

        tifffile.imwrite(img_file, image_uint8)
        tifffile.imwrite(pred_file, pred)
        tifffile.imwrite(label_file, label.astype(np.uint8))

        exported_files.extend([img_file, pred_file, label_file])
        print(f"    Saved: {img_file.name}, {pred_file.name}, {label_file.name}")

        torch.cuda.empty_cache()

    # 打包成 zip
    zip_path = out_dir / "patch_sliding_window_5samples.zip"
    print(f"\nCreating zip: {zip_path}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in exported_files:
            zf.write(f, f.name)
    print(f"Zip created: {zip_path}")

    # 显示文件大小
    zip_size_mb = zip_path.stat().st_size / 1024 / 1024
    print(f"Zip size: {zip_size_mb:.1f} MB")

    print(f"\nDone!")


if __name__ == "__main__":
    main()
