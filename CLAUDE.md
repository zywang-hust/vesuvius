# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication

- **请始终使用中文与用户交流**，除非用户明确要求使用其他语言。

---

## 运行环境

**百度智能云 8 卡 H20 服务器**

- 平台: 百度 PaddleJob
- GPU: 8× NVIDIA H20 (97GB VRAM each)
- 工作目录: `/root/paddlejob/workspace/env_run/xjwu/vesuvius`
- Git 仓库: https://github.com/wzyfromhust/vesuvius.git

---

## 项目概述

**Kaggle Competition**: Vesuvius Challenge - Surface Detection (2025.11 - 2026.02)

在 3D CT 扫描中分割莎草纸卷轴表面（recto surface）。

**竞赛评分**:
```
Final Score = 0.30 × TopoScore + 0.35 × SurfaceDice@τ=2.0 + 0.35 × VOI_score
```

**核心挑战**: 拓扑正确性（避免层间桥梁/分裂）、不完整标注（label=2 为忽略区域）、复杂几何。

---

## 常用命令

```bash
cd src/scripts

# 训练（硬编码配置，无命令行参数）
python train.py                    # 160³ 全图训练 (8卡 DDP, 5-fold CV)
python train_patch.py              # Patch 训练 (nnUNet 风格, 160³)

# 评估
python evaluate.py                 # 验证集评估 (Dice, TopoScore, SurfaceDice, VOI)
python evaluate_postprocess.py     # 后处理对比
python evaluate_frangi_surf_fold.py  # Frangi Surfaceness 后处理评估

# 推理
python inference.py                # 全图推理 (下采样 160³ + TTA + Hysteresis)
python inference_patch.py          # 滑窗推理 (原始分辨率, 192³ patch)

# 数据准备
python generate_kfold.py           # 生成 5-fold 交叉验证划分 → data/kfold_splits.json
cd src && python -m data.preprocess --size 160 --data_dir ../data/raw --output_dir ../data/npy_160_nearest

# 安装指标库
cd topological-metrics-kaggle && pip install -e .
```

---

## 代码架构

```
src/
├── scripts/          # 训练/推理/评估脚本 (train.py, inference.py, evaluate.py 等)
├── core/
│   ├── models.py           # build_model(): SegResNetDS, SegResNet, UNet, SwinUNETR, MedNeXt
│   ├── lightning_module.py # VesuviusSegmentationModule (支持 Deep Supervision + 可选 Topology Loss)
│   ├── metrics.py          # 并行指标计算
│   └── callbacks.py        # StepProfiler
├── data/
│   ├── dataset.py          # VesuviusDataset, VesuviusDataModule
│   ├── patch_dataset.py    # PatchDataset (IterableDataset, 前景过采样)
│   ├── patch_datamodule.py # PatchDataModule
│   ├── augmentations.py    # get_train_transforms(mode='full'|'patch'), get_val_transforms()
│   ├── kfold.py            # 分层连续块 K-Fold 划分
│   └── preprocess*.py      # 数据预处理
├── losses/
│   └── dice_focal.py       # DiceFocalLoss (Dice + Focal, ignore_index=2)
└── postprocess/
    ├── sheetness.py        # Frangi Sheetness 滤波器
    └── frangi_surf.py      # Frangi Surfaceness 后处理 pipeline
```

---

## 核心组件

### 模型 (SegResNetDS)

```python
from core.models import build_model
model = build_model(
    name="segresnetds",  # 主模型
    in_channels=1,
    out_channels=2,
    init_filters=32,
)
# 训练输出: list[3] = [全分辨率, 1/2, 1/4]
# 推理时: outputs[0]
# ⚠️ SegResNetDS 不支持 dropout_prob
```

### 损失函数

```python
DiceFocalLoss(
    ignore_index=2,      # 忽略未标注区域
    gamma=2.0,           # Focal 难度参数
    alpha=0.75,          # 前景权重
)
# Deep Supervision 权重: [1.0, 0.5, 0.25]
```

### 学习率策略

Warmup (线性 10 epochs) + CosineAnnealing (衰减到 1e-5)

### 5-Fold 交叉验证

- 分层连续块划分：按 scroll_id 分层，每个 scroll 内按 ID 排序切连续块
- 配置 `FOLD = 0~4` (train.py)，`FOLD = None` 退回 80/20 顺序划分
- 划分文件: `data/kfold_splits.json`

---

## 数据格式

| 类型 | 格式 | 说明 |
|------|------|------|
| Image | (1, D, H, W), float16, [0, 1] | 带 channel 维度 |
| Label | (1, D, H, W), uint8, {0,1,2} | 0=背景, 1=前景, 2=忽略 |

**路径约定**:
```
data/
├── raw/              # 原始 TIF (320³)
├── npy_160_nearest/  # 160³ 下采样 NPY
├── npy_fullres/      # 全分辨率 NPY
└── kfold_splits.json # K-Fold 划分
logs/                 # 训练日志和 checkpoints
```

---

## 常见编码错误

### 1. 数据维度
```python
# ❌ 错误
image = np.load("xxx.npy")  # (1, 160, 160, 160)
plt.imshow(image[80])        # Invalid shape

# ✅ 正确
image = np.load("xxx.npy")[0]  # squeeze channel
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

### 3. MONAI transforms spatial_axes
```python
# 数据格式: (C, D, H, W) = (C, Z, Y, X)
# xy 平面 = spatial_axes (1, 2)

# ✅ 正确
MT.RandRotate90d(..., spatial_axes=(1, 2))  # xy 平面
```

---

## 后处理

### Hysteresis Thresholding（推荐）
```python
# 双阈值 + 连通性约束: t_high=0.7, t_low=0.5
```

### Frangi Surfaceness
```python
from postprocess.frangi_surf import frangi_surf_postprocess
binary, response = frangi_surf_postprocess(prob_map, pre_threshold=0.75, final_threshold=0.5)
```

---

## 用户偏好

- **禁止自行运行长耗时程序** - 写好脚本让用户执行
- **硬编码配置** - 不使用命令行参数，直接修改脚本内常量
- **中文交流**

---

## 依赖

**核心**: `pytorch_lightning`, `monai`, `torch`, `numpy`, `scipy`, `tifffile`, `wandb`

**指标**: `edt`, `surface-distance`, `topometrics` (from `topological-metrics-kaggle/`)

---

## Git 配置

```bash
git config --global user.name "wzyfromhust"
git config --global user.email "wzyfromhust@users.noreply.github.com"
# 仓库: https://github.com/wzyfromhust/vesuvius.git
```

---

## WandB

```python
WANDB_PROJECT = "vesuvius-challenge"
WANDB_ENTITY = "1278117059-huazhong-university-of-science-and-technology"
```

---

## 显存优化

```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.set_float32_matmul_precision("medium")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```
