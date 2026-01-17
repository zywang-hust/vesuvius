"""
统一的数据增强配置

支持两种模式：
- 'full': 全图训练 (160³ 下采样)
- 'patch': Patch训练 (原始分辨率 160³ patch)
"""

import monai.transforms as MT


def get_train_transforms(mode='full'):
    """
    获取训练增强配置

    Args:
        mode: 'full' 或 'patch'

    Returns:
        MONAI Compose transform
    """
    keys = ["image", "label"]

    # ============ 共同增强 ============
    common_transforms = [
        # 几何变换
        MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        MT.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        MT.RandRotated(
            keys=keys,
            range_x=0.52,  # ±30° ≈ ±0.52 rad
            range_y=0.52,
            range_z=0.52,
            prob=0.5,
            keep_size=True,
            mode=["bilinear", "nearest"],
            padding_mode="zeros",
        ),
        # 强度变换 - GaussianNoise
        MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
    ]

    if mode == 'full':
        # ============ 全图训练增强 (较保守) ============
        return MT.Compose(
            common_transforms + [
                MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            ],
            map_items=False,
        )

    elif mode == 'patch':
        # ============ Patch训练增强 (更激进) ============
        return MT.Compose(
            common_transforms + [
                # 强度变换 - 更激进
                MT.RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.5),  # 0.1 → 0.15
                MT.RandGaussianSmoothd(
                    keys=["image"],
                    prob=0.2,
                    sigma_x=(0.5, 1.0),
                    sigma_y=(0.5, 1.0),
                    sigma_z=(0.5, 1.0),
                ),
                MT.RandAdjustContrastd(keys=["image"], prob=0.2, gamma=(0.8, 1.2)),
                # 小块随机遮挡 (参考高分方案: 6块×8³)
                MT.RandCoarseDropoutd(
                    keys=["image"],
                    holes=6,
                    spatial_size=(8, 8, 8),
                    fill_value=0.0,
                    prob=0.5,
                ),
            ],
            map_items=False,
        )

    else:
        raise ValueError(f"Unknown mode: {mode}, expected 'full' or 'patch'")


def get_val_transforms():
    """
    验证集增强 (无增强)

    Returns:
        空的 Compose transform
    """
    return MT.Compose([])
