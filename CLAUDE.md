# CLAUDE.md

Claude Code 项目指南 - Vesuvius Challenge Surface Detection

## Communication

- **请始终使用中文与用户交流**，除非用户明确要求使用其他语言。

---

## 运行环境

**百度智能云 8 卡 H20 服务器**

| 配置 | 值 |
|------|-----|
| 平台 | 百度 PaddleJob |
| GPU | 8× NVIDIA H20 (97GB VRAM each) |
| 系统 | Ubuntu 18.04 |
| 工作目录 | `/root/paddlejob/workspace/env_run/xjwu/vesuvius` |
| Git 仓库 | https://github.com/wzyfromhust/vesuvius.git |

---

## 项目概述

**Kaggle Competition**: Vesuvius Challenge - Surface Detection (2025.11 - 2026.02)

### 任务
在 3D CT 扫描中分割莎草纸卷轴表面。模型追踪卷轴的 **recto surface**（水平纤维层），穿过褶皱、间隙和压缩变形。

### 核心挑战
1. **拓扑正确性**: 避免层间桥梁 (bridge) 和层内分裂 (split)
2. **不完整标注**: 标签有忽略区域 (label=2)
3. **复杂几何**: 紧密缠绕、破损、层间接触

### 竞赛评分
```
Final Score = 0.30 × TopoScore + 0.35 × SurfaceDice@τ=2.0 + 0.35 × VOI_score
```

| 指标 | 权重 | 衡量内容 |
|------|------|----------|
| TopoScore | 30% | Betti 数匹配（拓扑正确性）|
| SurfaceDice@τ | 35% | 表面邻近度（±2 体素容差）|
| VOI_score | 35% | 分裂/合并错误（连通分量）|

---

## 常用命令

```bash
cd src/scripts

# 训练（硬编码配置，无命令行参数）
python train.py                    # 160³ 全图训练 (8卡 DDP)
python train_patch.py              # Patch 训练 (nnUNet 风格, 160³)

# 评估
python evaluate.py                 # 验证集评估 (Dice, TopoScore, SurfaceDice, VOI)
python evaluate_postprocess.py     # 后处理对比: Simple vs Hysteresis vs Meijering

# 推理
python inference.py                # 全图推理 (下采样 160³ + TTA + Hysteresis)
python inference_patch.py          # 滑窗推理 (原始分辨率, 192³ patch)

# 数据预处理
cd src && python -m data.preprocess --size 160 --data_dir ../data/raw --output_dir ../data/npy_160_nearest

# 安装指标库
cd topological-metrics-kaggle && pip install -e .
```

---

## 代码架构

```
vesuvius/
├── src/
│   ├── scripts/                      # 执行脚本
│   │   ├── train.py                  # 160³ 全图训练 (Lightning + DDP)
│   │   ├── train_patch.py            # Patch 训练 (nnUNet 风格采样)
│   │   ├── inference.py              # 全图推理 (Hysteresis 默认开启)
│   │   ├── inference_patch.py        # 滑窗推理 (高斯加权融合)
│   │   ├── evaluate.py               # 竞赛指标评估
│   │   ├── evaluate_postprocess.py   # 后处理方法对比
│   │   ├── export_3d_view.py         # 3D 可视化导出
│   │   └── ssl/                      # 自监督学习
│   │       ├── ssl_pipeline.py       # SSL 训练 pipeline
│   │       ├── setup_data.py         # 下载无标签数据
│   │       └── download_unlabeled.py
│   ├── core/                         # 核心模块
│   │   ├── models.py                 # build_model(): SegResNet, SegResNetDS, UNet, SwinUNETR, MedNeXt
│   │   ├── lightning_module.py       # VesuviusSegmentationModule (统一 Lightning 模块)
│   │   ├── metrics.py                # 并行指标计算 (EDT 多线程)
│   │   └── callbacks.py              # StepProfiler 等 callbacks
│   ├── data/                         # 数据处理
│   │   ├── dataset.py                # VesuviusDataset, VesuviusDataModule
│   │   ├── patch_dataset.py          # PatchDataset (IterableDataset, 前景过采样)
│   │   ├── patch_datamodule.py       # PatchDataModule
│   │   ├── augmentations.py          # get_train_transforms(mode), get_val_transforms()
│   │   ├── preprocess.py             # 下采样预处理 (160³)
│   │   └── preprocess_fullres.py     # 全分辨率预处理
│   ├── losses/
│   │   └── dice_focal.py             # DiceFocalLoss (Dice + Focal)
│   └── postprocess/
│       └── sheetness.py              # Frangi Sheetness 滤波器
├── experiments/                      # 实验性代码
│   ├── marching_ants/                # 拓扑后处理 (Dijkstra)
│   └── export_patch_pred.py          # Patch 预测导出
├── topological-metrics-kaggle/       # 竞赛指标库
├── data/                             # 数据目录
└── logs/                             # 训练日志和 checkpoints
```

---

## 数据流

```
原始 TIF (320³/256³/384³)
        │
        ▼
  preprocess.py (下采样到 160³)
        │
        ▼
  NPY 文件 (1, 160, 160, 160)
        │
    ┌───┴───┐
    ▼       ▼
全图训练  Patch训练
    │       │
    ▼       ▼
VesuviusDataModule  PatchDataModule
(顺序划分 80/20)   (前景过采样 33%)
    │       │
    ▼       ▼
  增强 (CPU workers)
        │
        ▼
  VesuviusSegmentationModule
  (Deep Supervision 多尺度损失)
        │
        ▼
  Checkpoints
        │
        ▼
  推理 → Hysteresis → 输出
```

---

## 模型架构

**当前主模型**: **SegResNetDS** (Deep Supervision)

| 参数 | 值 |
|------|-----|
| 架构 | SegResNetDS (MONAI) |
| init_filters | 32 |
| dsdepth | 3 |
| 输入 | (B, 1, D, H, W) |
| 训练输出 | list[3]: [全分辨率, 1/2, 1/4] |
| 推理输出 | outputs[0] (仅全分辨率) |

```python
# 正确用法
from core.models import build_model
model = build_model(
    name="segresnetds",
    in_channels=1,
    out_channels=2,
    init_filters=32,
)

# ⚠️ SegResNetDS 不支持 dropout_prob
```

**支持的其他模型**:
- `segresnet`: 轻量级，支持 dropout
- `unet`: 基础 3D UNet
- `swinunetr`: Transformer 主干，支持预训练
- `mednext`: ConvNeXt 医学分割

---

## 损失函数

```python
DiceFocalLoss(
    ignore_index=2,      # 忽略未标注区域
    gamma=2.0,           # Focal 难度参数
    alpha=0.75,          # 前景权重
    lambda_dice=1.0,
    lambda_focal=1.0,
    label_smoothing=0.0  # 仅对 Focal 应用
)
```

**Deep Supervision 权重**: `[1.0, 0.5, 0.25]`

---

## 训练配置

### 全图训练 (`train.py`)

| 配置 | 值 |
|------|-----|
| 模型 | SegResNetDS (f=32, depth=3) |
| 输入尺寸 | 160³ |
| Batch Size | 12 (per GPU) |
| Effective Batch | 12 × 1 × 8 = 96 |
| 学习率 | 5e-4 |
| Max Epochs | 200 |
| Warmup | 20 epochs |
| Early Stop | patience=20, min_delta=0.001 |
| 精度 | 16-mixed (fp16) |
| DDP | 8 GPUs (static_graph=True) |

### Patch 训练 (`train_patch.py`)

| 配置 | 值 |
|------|-----|
| Patch Size | 160³ |
| 数据源 | npy_fullres (原始分辨率) |
| 前景过采样 | 33% |
| 迭代/Epoch | 100 (per GPU) |
| 验证 Patches | 200 (固定 seed=42) |
| 增强模式 | 'patch' (更激进) |

---

## 推理策略

### 全图推理 (`inference.py`)
- 下采样到 160³ → 推理 → 上采样回原始分辨率
- 8-flip TTA
- **Hysteresis 默认开启**: t_high=0.7, t_low=0.5

### 滑窗推理 (`inference_patch.py`)
- 原始分辨率滑窗 (192³ patch, 50% overlap)
- 高斯加权融合
- 双 GPU 并行

---

## 数据格式

| 类型 | 格式 | 说明 |
|------|------|------|
| Image | (1, D, H, W), float16, [0, 1] | 带 channel 维度 |
| Label | (1, D, H, W), uint8, {0,1,2} | 0=背景, 1=前景, 2=忽略 |

**数据集统计** (原始 320³):

| scroll_id | 数量 | 备注 |
|-----------|------|------|
| 34117 | 382 | ~49% 未标注 |
| 35360 | 176 | 混合质量 |
| 26010 | 130 | 中等质量 |
| 26002 | 88 | 完全标注，干净 |
| 44430 | 17 | 稀少 |
| 53997 | 13 | 稀少 |

---

## 常见编码错误

### 1. 数据维度
```python
# ❌ 错误
image = np.load("xxx.npy")  # (1, 160, 160, 160)
plt.imshow(image[80])        # Invalid shape

# ✅ 正确
image = np.load("xxx.npy")[0]  # squeeze channel
plt.imshow(image[80])
```

### 2. Deep Supervision 输出
```python
# ❌ 错误
logits = model(x)
prob = torch.softmax(logits, dim=1)  # Error if list

# ✅ 正确
logits = model(x)
if isinstance(logits, list):
    logits = logits[0]
prob = torch.softmax(logits, dim=1)[:, 1]
```

### 3. SegResNetDS 参数
```python
# ❌ 错误
model = SegResNetDS(..., dropout_prob=0.2)  # 不支持

# ✅ 正确
model = SegResNetDS(
    spatial_dims=3, in_channels=1, out_channels=2,
    init_filters=32, dsdepth=3
)
```

### 4. MONAI transforms spatial_axes
```python
# 数据格式: (C, D, H, W) = (C, Z, Y, X)
# xy 平面 = spatial_axes (1, 2) = (Y, X)

# ❌ 混淆
MT.RandRotate90d(..., spatial_axes=(0, 1))  # Z-Y 平面

# ✅ 正确
MT.RandRotate90d(..., spatial_axes=(1, 2))  # xy 平面
```

---

## 用户偏好

- **禁止自行运行长耗时程序** - 写好脚本让用户执行
- **硬编码配置** - 不使用命令行参数，直接修改脚本内常量
- **中文交流**

### 路径约定
```
/root/paddlejob/workspace/env_run/xjwu/vesuvius/
├── data/                     # 数据目录
│   ├── raw/                  # 原始 TIF (320³)
│   ├── npy_160_nearest/      # 160³ 下采样 NPY
│   ├── npy_fullres/          # 全分辨率 NPY
│   └── ash2txt/              # ash2txt 数据
├── logs/                     # 训练日志和 checkpoints
├── src/scripts/              # 所有脚本
└── topological-metrics-kaggle/  # 指标库
```

---

## Git 配置

```bash
# 已配置
git config --global user.name "wzyfromhust"
git config --global user.email "wzyfromhust@users.noreply.github.com"
git config --global credential.helper store

# 仓库
origin: https://github.com/wzyfromhust/vesuvius.git
```

---

## 依赖

**核心**: `pytorch_lightning`, `monai`, `torch`, `numpy`, `scipy`, `tifffile`, `wandb`

**指标**: `edt`, `surface-distance`, `topometrics` (from `topological-metrics-kaggle/`)

---

## 增强配置

两种模式 (`src/data/augmentations.py`):

| 模式 | 用途 | 特点 |
|------|------|------|
| `'full'` | 全图训练 | 保守: Flip×3 + Rotate±30° + ShiftIntensity + GaussianNoise |
| `'patch'` | Patch训练 | 激进: + GaussianSmooth + AdjustContrast + CoarseDropout(6×8³) |

```python
from data.augmentations import get_train_transforms, get_val_transforms

train_transforms = get_train_transforms(mode='full')   # 全图
train_transforms = get_train_transforms(mode='patch')  # Patch
val_transforms = get_val_transforms()
```

---

## 后处理

### Hysteresis Thresholding（推荐）
```python
# 双阈值 + 连通性约束
t_high = 0.7  # 确定前景
t_low = 0.5   # 候选区域
# 结果: 高阈值种子 + 与种子连通的低阈值区域
```

### Sheetness 滤波器
```python
# Hessian 特征值分析，增强薄板结构
from postprocess.sheetness import frangi_sheetness
sheetness = frangi_sheetness(volume, sigmas=[1.0, 2.0])
```

---

## WandB 配置

```python
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
```

---

## 关键设计模式

### Deep Supervision
- 训练时输出多尺度: `[160³, 80³, 40³]`
- 加权损失: `1.0 * L₁ + 0.5 * L₂ + 0.25 * L₃`
- 推理时仅用 `outputs[0]`

### 前景过采样 (Patch 训练)
- 33% batch 强制包含前景体素
- 67% 从已标注区域采样（避开 ignore=2）
- 使用 `class_locations.pkl` 缓存坐标

### 数据划分
- **顺序划分**: 前 80% 训练，后 20% 验证
- **不随机打乱**: 保证可复现性

### 显存优化
```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```
