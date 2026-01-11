# 数据增强研究笔记

> 探索 MONAI 和 nnUNet 的数据增强方法，为 Vesuvius Challenge 选择最佳策略

## 1. 当前配置

```python
# src/data/dataset.py
MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),  # Z轴
MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),  # Y轴
MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),  # X轴
# [关闭] MT.RandRotate90d - 消融实验显示训练退化
MT.RandRotated(range_x/y/z=0.52, prob=0.5, mode=["bilinear", "nearest"]),  # ±30°
# [关闭] MT.RandCoarseDropoutd - 消融实验无显著收益
MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
```

---

## 2. nnUNet 默认增强策略

nnUNet v2 使用 `batchgeneratorsv2` 库，**GPU 原生设计**，性能优于 CPU 实现。

### 2.1 完整管道 (按执行顺序)

| # | 增强 | 参数 | 说明 |
|---|------|------|------|
| 1 | **SpatialTransform** | rotation=0~2π, scaling=0.7~1.4 | 旋转+缩放，弹性变形默认关闭 |
| 2 | **GaussianNoise** | σ ∈ [0, 0.1] | 高斯噪声 |
| 3 | **GaussianBlur** | σ ∈ [0.5, 1.0] | 高斯模糊 |
| 4 | **MultiplicativeBrightness** | ×[0.75, 1.25] | 乘法亮度 |
| 5 | **Contrast** | ×[0.75, 1.25] | 均值中心化后缩放 |
| 6 | **SimulateLowResolution** | scale=0.5~1.0 | 下采样再上采样 |
| 7 | **Gamma #1** | γ=0.7~1.5, **反演** | 带反演的伽玛 |
| 8 | **Gamma #2** | γ=0.7~1.5, 不反演 | 标准伽玛 |
| 9 | **Mirror** | 3轴独立 50% | 翻转 |

### 2.2 关键设计理念

1. **GPU 原生**: PyTorch 实现，比 NumPy 快 2-5 倍
2. **统计保留**: 伽玛变换可恢复原始均值/方差
3. **反演策略**: `img *= -1` 后做伽玛，增加多样性
4. **BGContrast 采样**: 保证对比度增强/减弱平衡

### 2.3 nnUNet 未使用的增强

- 弹性变形 (`p_elastic_deform=0`)
- CoarseDropout / CutOut
- MixUp / CutMix

---

## 3. MONAI 可用增强 (分类)

### 3.1 几何变换

| 方法 | 功能 | 推荐参数 | 分割友好 |
|------|------|---------|---------|
| `RandFlipd` | 单轴翻转 | prob=0.5 | ✓✓ 必用 |
| `RandRotate90d` | 90°旋转 | prob=0.5, spatial_axes | ⚠️ 谨慎 |
| `RandRotated` | 任意角度旋转 | range=±30°, bilinear/nearest | ✓✓ 推荐 |
| `RandZoomd` | 随机缩放 | 0.85~1.15, keep_size=True | ✓ 可选 |
| `RandAffined` | 仿射组合 | 旋转+剪切+平移+缩放 | ✓ 可选 |
| `Rand3DElasticd` | 弹性变形 | sigma=2~3, magnitude=50~150 | ⚠️ 风险 |

### 3.2 强度变换

| 方法 | 功能 | 推荐参数 | 用途 |
|------|------|---------|------|
| `RandShiftIntensityd` | 亮度平移 | offsets=0.1 | 当前使用 |
| `RandScaleIntensityd` | 亮度缩放 | factors=0.1 | 可替代 |
| `RandAdjustContrastd` | 对比度 (Gamma) | gamma=(0.75, 1.25) | **推荐添加** |
| `RandGaussianNoised` | 高斯噪声 | std=0.01 | 当前使用 |
| `RandGaussianSmoothd` | 高斯模糊 | sigma=(0.5, 1.0) | **推荐添加** |
| `RandGaussianSharpend` | 锐化 | alpha=0.5 | 可选 |

### 3.3 遮挡/Dropout

| 方法 | 功能 | 推荐参数 | 备注 |
|------|------|---------|------|
| `RandCoarseDropoutd` | 矩形区域丢弃 | holes=20, size=24³ | 消融无收益 |
| `RandCoarseShuffled` | 矩形区域洗牌 | holes=10, size=16³ | 未测试 |

---

## 4. 对比分析

### 4.1 当前配置 vs nnUNet

| 增强类型 | 当前 | nnUNet | 差距 |
|----------|------|--------|------|
| 翻转 | ✅ 3轴 | ✅ 3轴 | 相同 |
| 旋转 | ✅ ±30° | ✅ 0~360° | nnUNet 更激进 |
| 缩放 | ❌ | ✅ 0.7~1.4 | **缺失** |
| 高斯噪声 | ✅ σ=0.01 | ✅ σ∈[0,0.1] | 范围可扩大 |
| 高斯模糊 | ❌ | ✅ σ∈[0.5,1.0] | **缺失** |
| 亮度 | ✅ 加法 | ✅ 乘法 | 可改进 |
| 对比度 | ❌ | ✅ ×[0.75,1.25] | **缺失** |
| 伽玛 | ❌ | ✅ 带反演 | **缺失** |
| 低分辨率 | ❌ | ✅ 0.5~1.0 | 可选 |
| 弹性变形 | ❌ | ❌ | 两者都不用 |

### 4.2 推荐添加 (优先级)

| 优先级 | 增强 | MONAI 实现 | 理由 |
|--------|------|-----------|------|
| ⭐⭐⭐ | 高斯模糊 | `RandGaussianSmoothd` | nnUNet 标配，模拟扫描质量 |
| ⭐⭐⭐ | 对比度 | `RandAdjustContrastd` | 强化边界识别 |
| ⭐⭐ | 缩放 | `RandZoomd` | 多尺度学习 |
| ⭐ | 伽玛 | 自定义实现 | nnUNet 特色，带反演 |

### 4.3 不推荐添加

| 增强 | 原因 |
|------|------|
| 弹性变形 | 可能破坏纸张连续性，创建人工桥接 |
| RandRotate90d ×3 | 之前实验显示训练退化 |
| 激进 CoarseDropout | 消融实验无显著收益 |
| 过度旋转 (>45°) | 纸莎草纸结构有方向性 |

---

## 5. 建议的增强配置

### 5.1 保守方案 (推荐先测试)

```python
def _get_train_transforms(self):
    return MT.Compose([
        # 几何 - 当前配置
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        MT.RandRotated(
            keys=["image", "label"],
            range_x=0.52, range_y=0.52, range_z=0.52,
            prob=0.5, keep_size=True,
            mode=["bilinear", "nearest"],
        ),

        # 强度 - 新增
        MT.RandGaussianSmoothd(
            keys=["image"],
            sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0),
            prob=0.2,
        ),
        MT.RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.75, 1.25)),

        # 强度 - 当前配置
        MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
    ])
```

### 5.2 中等方案

```python
# 在保守方案基础上添加:
MT.RandZoomd(
    keys=["image", "label"],
    min_zoom=0.85, max_zoom=1.15,
    mode=["trilinear", "nearest"],
    prob=0.3,
    keep_size=True,
),
```

### 5.3 激进方案 (风险较高)

```python
# 在中等方案基础上添加:
MT.Rand3DElasticd(
    keys=["image", "label"],
    sigma_range=(1.0, 2.0),
    magnitude_range=(20.0, 50.0),
    prob=0.1,  # 低概率
    mode=["bilinear", "nearest"],
),
```

---

## 6. 实验记录

| 日期 | 配置 | 结果 | 备注 |
|------|------|------|------|
| - | RandRotate90d ×3轴 | 训练退化 | 已关闭 |
| - | CoarseDropout 20×24³ | 无显著收益 | 已关闭 |
| TBD | +高斯模糊+对比度 | - | 待测试 |

---

## 7. 参考

- MONAI transforms: `/root/miniconda/lib/python3.12/site-packages/monai/transforms/`
- nnUNet batchgeneratorsv2: `/root/miniconda/lib/python3.12/site-packages/batchgeneratorsv2/transforms/`
- nnUNet 管道示例: `batchgeneratorsv2/benchmarks/bg_comparison/nnUNet_pipeline_here.py`
