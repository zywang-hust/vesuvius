#!/usr/bin/env python3
"""
可视化全部数据增强效果

增强方法:
1. RandFlipd - 三轴翻转
2. RandRotate90d - 90度整数倍旋转 (无插值误差)
3. RandCoarseDropoutd - 粗粒度遮挡
4. RandScaleIntensityd - 对比度 ±15%
5. RandShiftIntensityd - 亮度偏移 ±0.1
6. RandGaussianNoised - 高斯噪声 σ=0.01
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import torch
import monai.transforms as MT

# 配置
DATA_DIR = Path(__file__).parent.parent.parent / "data" / "npy_160_nearest"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "visualizations"
SAMPLE_IDX = 0


def load_sample(data_dir: Path, idx: int = 0):
    """加载一个样本"""
    import pandas as pd
    csv_path = data_dir / "train.csv"
    df = pd.read_csv(csv_path)
    vol_id = df.iloc[idx]["id"]
    image = np.load(data_dir / "images" / f"{vol_id}.npy")
    label = np.load(data_dir / "labels" / f"{vol_id}.npy")
    return image, label, vol_id


def get_full_transforms():
    """与 train.py 一致的全部增强"""
    return MT.Compose([
        # 几何变换
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(0, 1)),
        MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(1, 2)),
        MT.RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3, spatial_axes=(0, 2)),
        # 遮挡
        MT.RandCoarseDropoutd(
            keys=["image"], holes=15, spatial_size=(20, 20, 20),
            dropout_holes=True, fill_value=0, prob=0.4,
        ),
        # 强度变换
        MT.RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.5),
        MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
    ])


def get_individual_transforms():
    """单独的增强用于对比"""
    return {
        "Original": MT.Compose([]),
        "Flip (Z)": MT.Compose([MT.Flipd(keys=["image", "label"], spatial_axis=0)]),
        "Rotate90 (XY)": MT.Compose([MT.Rotate90d(keys=["image", "label"], k=1, spatial_axes=(0, 1))]),
        "CoarseDropout": MT.Compose([
            MT.RandCoarseDropoutd(keys=["image"], holes=15, spatial_size=(20, 20, 20),
                                   dropout_holes=True, fill_value=0, prob=1.0)
        ]),
        "Contrast +15%": MT.Compose([MT.ScaleIntensityd(keys=["image"], minv=None, maxv=None, factor=0.15)]),
        "Contrast -15%": MT.Compose([MT.ScaleIntensityd(keys=["image"], minv=None, maxv=None, factor=-0.15)]),
        "Shift +0.1": MT.Compose([MT.ShiftIntensityd(keys=["image"], offset=0.1)]),
        "Noise σ=0.01": MT.Compose([MT.RandGaussianNoised(keys=["image"], prob=1.0, mean=0.0, std=0.01)]),
    }


def visualize_individual_effects(image, label, vol_id, output_path):
    """可视化各个增强的单独效果"""
    transforms = get_individual_transforms()
    z = image.shape[1] // 2  # 中间切片

    n_transforms = len(transforms)
    fig, axes = plt.subplots(2, n_transforms, figsize=(3 * n_transforms, 6))

    for i, (name, transform) in enumerate(transforms.items()):
        data = {
            "image": torch.from_numpy(image.copy()).float(),
            "label": torch.from_numpy(label.copy()).float(),
        }
        result = transform(data)
        img_aug = result["image"].numpy()
        lbl_aug = result["label"].numpy()

        # 图像
        axes[0, i].imshow(img_aug[0, z], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(name, fontsize=10)
        axes[0, i].axis('off')

        # 标签
        axes[1, i].imshow(lbl_aug[0, z], cmap='gray', vmin=0, vmax=2)
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel('Image', fontsize=12)
    axes[1, 0].set_ylabel('Label', fontsize=12)

    fig.suptitle(f'Individual Augmentation Effects - {vol_id} (z={z})', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_full_augmentation(image, label, vol_id, output_path, n_samples=6):
    """可视化多次完整增强的效果"""
    transform = get_full_transforms()
    z = image.shape[1] // 2

    fig, axes = plt.subplots(2, n_samples + 1, figsize=(3 * (n_samples + 1), 6))

    # 原图
    axes[0, 0].imshow(image[0, z], cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Original', fontsize=10)
    axes[0, 0].axis('off')
    axes[1, 0].imshow(label[0, z], cmap='gray', vmin=0, vmax=2)
    axes[1, 0].axis('off')

    # 多次增强
    for i in range(n_samples):
        data = {
            "image": torch.from_numpy(image.copy()).float(),
            "label": torch.from_numpy(label.copy()).float(),
        }
        result = transform(data)
        img_aug = result["image"].numpy()
        lbl_aug = result["label"].numpy()

        # 找到最佳切片 (label 最多的)
        z_aug = z
        if img_aug.shape[1] == image.shape[1]:
            z_aug = z
        else:
            # 如果旋转改变了维度顺序，找label最多的切片
            z_aug = img_aug.shape[1] // 2

        axes[0, i + 1].imshow(img_aug[0, z_aug], cmap='gray', vmin=0, vmax=1)
        axes[0, i + 1].set_title(f'Aug #{i+1}', fontsize=10)
        axes[0, i + 1].axis('off')

        axes[1, i + 1].imshow(lbl_aug[0, z_aug], cmap='gray', vmin=0, vmax=2)
        axes[1, i + 1].axis('off')

    axes[0, 0].set_ylabel('Image', fontsize=12)
    axes[1, 0].set_ylabel('Label', fontsize=12)

    fig.suptitle(f'Full Augmentation Pipeline (multiple runs) - {vol_id}', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_intensity_histogram(image, vol_id, output_path):
    """可视化强度变换对直方图的影响"""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # 原始直方图
    axes[0, 0].hist(image.flatten(), bins=100, density=True, alpha=0.7)
    axes[0, 0].set_title('Original')
    axes[0, 0].set_xlim(0, 1)

    # 对比度变换
    transforms_intensity = {
        "Contrast +15%": MT.ScaleIntensityd(keys=["image"], minv=None, maxv=None, factor=0.15),
        "Contrast -15%": MT.ScaleIntensityd(keys=["image"], minv=None, maxv=None, factor=-0.15),
        "Shift +0.1": MT.ShiftIntensityd(keys=["image"], offset=0.1),
        "Shift -0.1": MT.ShiftIntensityd(keys=["image"], offset=-0.1),
        "Noise σ=0.01": MT.RandGaussianNoised(keys=["image"], prob=1.0, mean=0.0, std=0.01),
    }

    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (name, transform), (r, c) in zip(transforms_intensity.items(), positions):
        data = {"image": torch.from_numpy(image.copy()).float()}
        result = transform(data)
        img_aug = result["image"].numpy()

        axes[r, c].hist(img_aug.flatten(), bins=100, density=True, alpha=0.7)
        axes[r, c].set_title(name)
        axes[r, c].set_xlim(0, 1.2)

    fig.suptitle(f'Intensity Transform Histograms - {vol_id}', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Full Augmentation Visualization")
    print("=" * 60)
    print("Augmentations:")
    print("  - RandFlipd (3 axes, prob=0.5)")
    print("  - RandRotate90d (3 plane pairs, prob=0.5, max_k=3)")
    print("  - RandCoarseDropoutd (15 holes x 20^3, prob=0.4)")
    print("  - RandScaleIntensityd (+/-15%, prob=0.5)")
    print("  - RandShiftIntensityd (+/-0.1, prob=0.5)")
    print("  - RandGaussianNoised (std=0.01, prob=0.3)")
    print()

    # 加载样本
    image, label, vol_id = load_sample(DATA_DIR, SAMPLE_IDX)
    print(f"Sample: {vol_id}, shape: {image.shape}")

    # 1. 单独增强效果
    visualize_individual_effects(
        image, label, vol_id,
        OUTPUT_DIR / f"aug_individual_{vol_id}.png"
    )

    # 2. 完整增强管道（多次）
    visualize_full_augmentation(
        image, label, vol_id,
        OUTPUT_DIR / f"aug_full_pipeline_{vol_id}.png"
    )

    # 3. 强度变换直方图
    visualize_intensity_histogram(
        image, vol_id,
        OUTPUT_DIR / f"aug_intensity_hist_{vol_id}.png"
    )

    print()
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
