# Patch Training 全流程指南

> SegResNetDS 160³ patch · 8×A800 DDP · 5-Fold

---

## 0. 环境

```bash
conda activate gen4u
pip install -r requirements.txt
```

---

## 1. 软链接原始数据

脚本期望数据位于 `data/raw/`，结构如下：

```
data/raw/
├── train_images/    # *.tif (uint8, 320³)
├── train_labels/    # *.tif (uint8, 320³)
└── train.csv        # 列: id, scroll_id
```

将挂载目录软链接过来：

```bash
cd vesuvius
mkdir -p data
ln -s /path/to/data/vesuvius data/raw
```

验证：

```bash
ls data/raw/train_images/ | head -3
ls data/raw/train_labels/ | head -3
cat data/raw/train.csv | head -3
```

---

## 2. 预处理 (TIF → NPY + class_locations)

```bash
cd src/data
python preprocess_fullres.py
```

输出 `data/npy_fullres/`：

```
data/npy_fullres/
├── images/              # float16, shape (1,D,H,W)
├── labels/              # uint8,   shape (1,D,H,W)
├── train.csv
└── class_locations.pkl  # 前景/已标注区域坐标，用于过采样
```

---

## 3. 生成 K-Fold 划分

```bash
cd src/scripts
python generate_kfold.py
```

输出 `data/kfold_splits.json`，按 scroll_id 分层连续块划分，5 折。

验证：

```bash
python -c "import json; d=json.load(open('../../data/kfold_splits.json')); [print(f'fold{k}: train={len(v[\"train\"])}, val={len(v[\"val\"])}') for k,v in d.items()]"
```

---

## 4. 训练

### 训练单个 Fold（例如 fold0）

修改 `src/scripts/train_patch.py` 第 91 行：

```python
FOLDS = [0]          # 只训练 fold0
# FOLDS = [0,1,2,3,4]  # 训练全部 5 折
```

启动：

```bash
cd src/scripts
torchrun --nproc_per_node=8 train_patch.py
```

> **单卡调试**：将第 103 行 `NUM_DEVICES = 8` 改为 `1`，直接 `python train_patch.py`。

### 关键配置一览

| 参数 | 值 | 位置 |
|------|----|----|
| `PATCH_SIZE` | `(160,160,160)` | L50 |
| `BATCH_SIZE` | `12` | L57 |
| `NUM_DEVICES` | `8` | L103 |
| `Effective Batch` | `12×1×8 = 96` | |
| `NUM_EPOCHS` | `200` | L56 |
| `LEARNING_RATE` | `5e-4` | L59 |
| `PRECISION` | `16-mixed` | L63 |
| `EARLY_STOP_PATIENCE` | `40 epochs` | L69 |

### 输出

```
logs/segresnetds_patch160_f32_b12x1x8_fold0_MMDD_HHMM/
└── checkpoints/
    ├── epoch_XXX_dice_X.XXXX.ckpt   # top-3
    └── last.ckpt
```

WandB 日志自动上传到项目 `vesuvius-challenge`。

---

## 目录结构总览

```
vesuvius/
├── data/
│   ├── raw/  →  (symlink to mounted data)
│   │   ├── train_images/
│   │   ├── train_labels/
│   │   └── train.csv
│   ├── npy_fullres/          # Step 2 生成
│   └── kfold_splits.json     # Step 3 生成
├── src/
│   ├── data/
│   │   ├── preprocess_fullres.py   # Step 2
│   │   └── patch_datamodule.py
│   └── scripts/
│       ├── generate_kfold.py       # Step 3
│       └── train_patch.py          # Step 4
└── logs/                           # 训练输出
```
