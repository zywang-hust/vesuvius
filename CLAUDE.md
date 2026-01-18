# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication

- **请始终使用中文与用户交流**，除非用户明确要求使用其他语言。

## Project Overview

**Kaggle Competition**: Vesuvius Challenge - Surface Detection (Nov 2025 - Feb 2026)

### Task
Segment papyrus scroll surfaces in 3D CT scans. Model traces the scroll's **recto surface** (horizontal fiber layer) through folds, gaps, and compression distortions.

### Key Challenges
1. **Topological correctness**: Avoid bridges between sheets and splits within sheets
2. **Incomplete labeling**: Labels have ignore regions (label=2)
3. **Complex geometry**: Tightly wound, frayed, sometimes touching layers

## Commands

```bash
cd src/scripts

# Training (硬编码配置，无命令行参数)
python train.py                    # 160³ 全图训练 (8卡 DDP)
python train_patch.py              # Patch 训练 (nnUNet 风格)

# Evaluation
python evaluate.py                 # 验证集评估 (Dice, TopoScore, SurfaceDice, VOI)
python evaluate_postprocess.py     # 后处理方法对比: Simple vs Hysteresis vs Meijering

# Inference
python inference.py                # 全图推理 (下采样 160³ + TTA + Hysteresis)
python inference_patch.py          # 滑窗推理 (原始分辨率, 192³ patch)

# Data preprocessing
cd src && python -m data.preprocess --size 160 --data_dir ../data/raw --output_dir ../data/npy_160_nearest

# Install metric library
cd metrics/topological-metrics-kaggle && pip install -e .
```

## Code Architecture

```
src/
├── scripts/
│   ├── train.py              # 160³ 全图训练 (Lightning, 硬编码配置)
│   ├── train_patch.py        # Patch 训练 (nnUNet 风格)
│   ├── inference.py          # 全图推理 (Hysteresis 默认开启)
│   ├── inference_patch.py    # 滑窗推理 (192³ patch, 高斯加权)
│   ├── evaluate.py           # 验证集评估
│   ├── evaluate_postprocess.py  # 后处理方法对比 (Simple/Hysteresis/Meijering)
│   ├── export_3d_view.py     # 导出 3D 可视化数据
│   └── ssl/                  # 自监督学习
│       ├── ssl_pipeline.py       # SSL 训练 pipeline
│       ├── download_unlabeled.py # 下载无标签数据
│       └── prepare_ash2txt.py    # ash2txt 数据准备
├── core/
│   ├── models.py             # build_model(): SegResNet, SegResNetDS, UNet, SwinUNETR, MedNeXt
│   ├── metrics.py            # Parallel metrics (EDT)
│   ├── lightning_module.py   # VesuviusSegmentationModule (统一 Lightning 模块)
│   └── callbacks.py          # StepProfiler 等 callbacks
├── data/
│   ├── dataset.py            # VesuviusDataset, VesuviusDataModule
│   ├── augmentations.py      # 统一增强配置: get_train_transforms(mode), get_val_transforms()
│   ├── patch_dataset.py      # Patch Dataset
│   ├── patch_datamodule.py   # Patch DataModule
│   └── preprocess.py         # Volume resizing
├── losses/
│   └── dice_focal.py         # DiceFocalLoss
└── postprocess/
    └── sheetness.py          # Frangi Sheetness 滤波器

experiments/                   # 实验性代码
├── marching_ants/            # 拓扑后处理 (Dijkstra)
└── export_patch_pred.py      # Patch 预测导出
```

### Data Flow

1. Raw CT volumes (TIF) → `preprocess.py` (resize to 160³) → Save as `.npy`
2. DataModule loads `.npy`, splits sequentially (front 80% train, back 20% val)
3. **Augmentation in DataLoader workers (CPU)**, not GPU
4. Transfer to GPU → Forward pass → Loss (ignore_label=2)
5. Validation: Compute Dice, optional TopoScore/SurfaceDice/VOI

### Key Design Patterns

**增强配置** (`src/data/augmentations.py`):
```python
# 两种模式
get_train_transforms(mode='full')   # 全图训练: 较保守
get_train_transforms(mode='patch')  # Patch训练: 更激进 (CoarseDropout, GaussianSmooth, AdjustContrast)
```

**Lightning Module** (`src/core/lightning_module.py`):
- 支持全图训练和 Patch 训练
- Deep Supervision 多尺度损失
- Warmup + CosineAnnealing scheduler

## Model Architecture

**Current model**: **SegResNetDS** (Deep Supervision, dsdepth=3)
- Input: `(B, 1, D, H, W)` → Training output: `list[3]` at scales 160³, 80³, 40³
- Inference: 只用 `outputs[0]` (全分辨率)
- Parameters: `init_filters=32`

```python
# 正确用法
from core.models import build_model
model = build_model(
    name="segresnetds",
    in_channels=1,
    out_channels=2,
    init_filters=32,
)

# ⚠️ SegResNetDS 不支持 dropout_prob，SegResNet 支持
```

## Loss Function

```python
DiceFocalLoss(gamma=2.0, alpha=0.75, ignore_index=2)
```
- Deep Supervision 权重: `[1.0, 0.5, 0.25]`

## Inference Strategy

### 全图推理 (`inference.py`)
- 下采样到 160³ → 模型推理 → 上采样回原始分辨率
- 8-flip TTA
- **Hysteresis Thresholding 默认开启**: `t_high=0.7, t_low=0.5`
- 双卡并行 (可选)

### 滑窗推理 (`inference_patch.py`)
- 原始分辨率滑窗 (192³ patch, 50% overlap)
- 高斯加权融合

## Competition Metric

**Final Score** = 0.30 × TopoScore + 0.35 × SurfaceDice@τ + 0.35 × VOI_score

```python
from topometrics import compute_leaderboard_score
report = compute_leaderboard_score(predictions, labels, ignore_label=2, surface_tolerance=2.0, voi_alpha=0.3)
```

| Metric | Weight | Measures |
|--------|--------|----------|
| TopoScore | 30% | Betti number matching (topology) |
| SurfaceDice@τ | 35% | Surface proximity (±2 voxels tolerance) |
| VOI_score | 35% | Split/merge errors in connected components |

## Training Configuration

硬编码在 `src/scripts/train.py`:

| Config | Value |
|--------|-------|
| Model | SegResNetDS (init_filters=32, dsdepth=3) |
| Input Size | 160³ |
| Batch Size | 8 (per GPU) |
| Learning Rate | 5e-4 |
| Max Epochs | 12 |
| Early Stop | patience=5 |
| Warmup | 2 epochs |
| DDP | 8 GPUs |

## Dataset

**Raw**: `data/raw/` - TIF files (320³)
**Preprocessed**: `data/npy_160_nearest/` - NPY files (160³)

- **Image**: `(1, 160, 160, 160)`, float16, range `[0.0, 1.0]`
- **Label**: `(1, 160, 160, 160)`, uint8, values `{0, 1, 2}`
- **0**: Background, **1**: Foreground (papyrus), **2**: Ignore

| scroll_id | Count | Notes |
|-----------|-------|-------|
| 34117 | 382 | ~49% unlabeled |
| 35360 | 176 | Mixed quality |
| 26010 | 130 | Medium quality |
| 26002 | 88 | Fully labeled, clean |
| 44430 | 17 | Rare |
| 53997 | 13 | Rare |

## 常见编码错误

### 1. 数据维度
```python
# 数据格式: (1, 160, 160, 160) 带 channel 维度

# ❌ 错误
image = np.load("xxx.npy")  # (1, 160, 160, 160)
plt.imshow(image[80])  # Invalid shape

# ✅ 正确
image = np.load("xxx.npy")[0]  # squeeze channel
plt.imshow(image[80])
```

### 2. SegResNetDS 输出
```python
# ❌ 错误: 直接用 outputs
logits = model(x)
prob = torch.softmax(logits, dim=1)  # Error if outputs is list

# ✅ 正确: 检查是否为 list
logits = model(x)
if isinstance(logits, list):
    logits = logits[0]
prob = torch.softmax(logits, dim=1)[:, 1]
```

### 3. 模型参数
```python
# ❌ 错误: SegResNetDS 没有 dropout_prob
model = SegResNetDS(..., dropout_prob=0.2)

# ✅ 正确
model = SegResNetDS(spatial_dims=3, in_channels=1, out_channels=2, init_filters=32, dsdepth=3)
```

### 4. MONAI transforms spatial_axes
```python
# 数据格式: (C, D, H, W) = (C, Z, Y, X)
# xy 平面 = spatial_axes (1, 2) = (Y, X)

# ❌ 混淆
MT.RandRotate90d(..., spatial_axes=(0, 1))  # Z-Y 平面

# ✅ 正确: xy 平面内旋转
MT.RandRotate90d(..., spatial_axes=(1, 2))
```

## 用户偏好

- **禁止自行运行长耗时程序** - 写好脚本让用户执行
- **硬编码配置** - 不使用命令行参数，直接修改脚本内常量
- **中文交流**

### 路径约定
```
/root/lanyun-tmp/kaggle/
├── data/
│   ├── raw/              # 原始 TIF (320³)
│   ├── npy_160_nearest/  # 预处理 NPY (160³, 当前使用)
│   ├── npy_fullres/      # 全分辨率 NPY
│   └── ash2txt/          # ash2txt 数据
├── logs/                 # 训练日志和 checkpoints
├── src/scripts/          # 所有脚本
└── visualizations/       # 可视化输出
```

### Git 操作
- Push 前执行 `source /etc/network_turbo`

## Dependencies

**Core**: `pytorch_lightning`, `monai`, `torch`, `numpy`, `scipy`, `tifffile`, `wandb`
**Metrics**: `edt`, `surface-distance`, `topometrics` (from `metrics/topological-metrics-kaggle`)
