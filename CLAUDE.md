# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication

- **请始终使用中文与用户交流**，除非用户明确要求使用其他语言。

## Project Overview

**Kaggle Competition**: Vesuvius Challenge - Surface Detection (Nov 2025 - Feb 2026)

### Background
The Villa dei Papiri library is the only surviving classical antiquity library. When Mount Vesuvius erupted in AD 79, its scrolls were carbonized into fragile bundles. Physical unrolling would destroy them, so virtual unwrapping via CT scans is the only viable approach.

### Task
Segment papyrus scroll surfaces in 3D CT scans to enable virtual unwrapping. The model must trace the scroll's **recto surface** (horizontal fiber layer facing the scroll's center) as it winds through folds, gaps, and compression distortions.

### Key Challenges
1. **Topological correctness**: Avoid artificial mergers (bridges) between different sheets and splits within the same sheet
2. **Noise handling**: CT scans contain compression artifacts and material damage
3. **Incomplete labeling**: Labels have ignore regions (label=2) where annotation is uncertain
4. **Complex geometry**: Sheets are tightly wound, frayed, and sometimes touching

### Impact
Success could unlock works of philosophy, poetry, and history that haven't been read in ~2,000 years. Previous Vesuvius Challenge already revealed ancient book titles and passages from sealed scrolls.

## Commands

```bash
# Training (SegResNetDS, 160³, Deep Supervision)
cd src
python train.py --name my_experiment --offline

# Debug mode (2 batches for quick testing)
python train.py --debug

# Evaluation on validation set with full metrics
python ./scripts/evaluate.py

# Post-process parameter search (rm_small, opening)
python ./scripts/postprocess_eval.py

# Inference for submission (dual-GPU with TTA)
cd scripts
python inference.py  # Configure USE_KAGGLE, USE_DUAL_GPU inside script

# Visualization (optional diagnostic tools)
cd scripts/visualization
python visualize_multiscale.py      # SegResNetDS multi-scale outputs
python visualize_fragmentation.py   # Most fragmented samples
python visualize_dropout.py         # CoarseDropout effects

# Data preprocessing (resize + distance maps)
cd src
python -m data.preprocess --size 160 --data_dir ../data/npy_320 --output_dir ../data/npy_160
python -m data.preprocess --size 256 --data_dir ../data/npy_320 --output_dir ../data/npy_256

# Install metric library
cd metrics/topological-metrics-kaggle && pip install -e .
```

## Code Architecture

```
src/
├── scripts/
│   ├── train.py              # Entry point + VesuviusModule (Lightning), SegResNetDS training
│   ├── evaluate.py           # Full evaluation (TopoScore, SurfaceDice, VOI) on validation set
│   ├── postprocess_eval.py   # Grid search for post-processing params (rm_small, opening)
│   ├── inference.py          # Dual-GPU inference with TTA, submission generation
│   ├── visualize_predictions.py  # Validation set visualization (8 samples)
│   └── visualization/        # Optional diagnostic tools
│       ├── visualize_multiscale.py     # Multi-scale output diagnosis
│       ├── visualize_fragmentation.py  # Fragmentation analysis
│       └── visualize_dropout.py        # Augmentation effect check
├── core/
│   ├── models.py             # Model factory: SegResNet, SegResNetDS, UNet, SwinUNETR
│   ├── metrics.py            # Parallel metrics (8 processes × 8 threads EDT)
│   └── layer_coupled_fit.py  # Layer-coupled surface fitting postprocess
├── data/
│   ├── dataset.py            # Dataset, DataModule, GPU augmentation (on_after_batch_transfer)
│   └── preprocess.py         # Volume resizing + distance map computation
└── losses/
    ├── combined.py           # TverskyLoss (α=0.5, β=0.5) + DiceCELoss
    ├── auf.py                # AUF (Asynchronous Unbalanced Focus) Loss
    ├── betti_matching.py     # Betti Matching Loss (topology-aware)
    └── supervoxel_combined.py # Supervoxel Combined Loss
```

**Single-file philosophy**: Each module is self-contained (<400 lines). Clear separation of concerns makes debugging and modifications straightforward.

### Key Design Patterns

#### **Data Flow**
1. Raw CT volumes (TIF) → Preprocess (resize to 160³/256³) → Save as `.npy`
2. DataModule loads `.npy`, splits by scroll_id or sequentially
3. CPU loads data as float16 → Transfer to GPU → Apply augmentation on GPU
4. Forward pass through model → Loss computation (ignore_label=2 handled)
5. Validation: Compute Dice, Surface Dice (parallel), optional topometrics

#### **GPU Optimization**
- **Augmentation on GPU**: `on_after_batch_transfer()` applies MONAI transforms after transfer to reduce CPU-GPU overhead
- **FP16 training**: Float16 tensors, mixed-precision compute, warmup scheduler
- **Parallel metrics**: Surface Dice uses 8 processes × 8 threads for EDT computation
- **Dual-GPU inference**: ThreadPoolExecutor splits test files between GPU0 and GPU1
- **Label dtype optimization**: uint8 during transfer, long for loss computation

#### **Training Pipeline**
- **Lightning Module**: Encapsulates forward pass, loss, logging, optimizer
- **Callbacks**: ModelCheckpoint (best 3 + last), EarlyStopping (20 epochs), LearningRateMonitor
- **Scheduler**: Warmup (5 epochs) → CosineAnnealing
- **Logging**: WandB (optional, use `--offline` to disable)

### Critical Implementation Details

#### **Data Preprocessing** (`src/data/preprocess.py`)
- Resizes volumes from 320³ or 256³ to target size (160³, 256³, etc.)
- Uses `scipy.ndimage.zoom` with `order=1` (bilinear) for images
- Uses `order=0` (nearest) for labels to preserve class boundaries {0, 1, 2}
- Computes distance maps: `dist_map = dist_to_fg - dist_to_bg` (signed distance)
- Multi-process with worker initialization to prevent CPU thread contention

#### **Augmentation Strategy** (`src/data/dataset.py`)
Applied **on GPU** during training via MONAI transforms in `on_after_batch_transfer()`:
- **Geometric**: RandFlipd (3 axes, 50%), RandRotate90d (xy平面, 50%), RandRotated (±30°, 50%)
- **Occlusion**: RandCoarseDropoutd (20 holes × 24³, 当前消融关闭)
- **Intensity**: RandShiftIntensityd (±0.1), RandGaussianNoised (σ=0.01)
- **Mode**: Bilinear for images, nearest for labels to preserve discrete classes
- **Validation**: No augmentation (empty transform compose)

**Why aggressive augmentation?**
- Large rotations (±30°) promote view invariance
- Coarse dropout (small distributed holes) trains model to handle gaps without breaking continuity
- More distributed occlusion (20 holes) better simulates natural damage patterns

#### **Model Architecture** (`src/core/models.py`)

**Current model**: **SegResNetDS** (Deep Supervision, dsdepth=3)
- Input: `(1, D, H, W)` → Output at training: `list[3]` = `[(B,2,160,160,160), (B,2,80,80,80), (B,2,40,40,40)]`
- Output at inference: Full-resolution output used (index 0)
- Parameters: `init_filters=32`, `dropout_prob=0.2`
- **Why Deep Supervision?** Multi-scale loss improves gradient flow and convergence

**Alternative models available**:
- **SegResNet**: Standard version without DS, faster single forward pass
- **UNet**: `channels=(16, 32, 64, 128)`, `num_res_units=3` - lightweight baseline
- **SwinUNETR**: `feature_size=48`, Swin encoder + UNet decoder, supports pretrained SSL weights

**Deep Supervision details**:
- Loss computed at 3 scales with weights: `[1.0, 0.5, 0.25]`
- Improves: gradient flow (↑), convergence speed (↑)
- Limited impact on: topology errors (⭐), bridge artifacts (⭐), split errors (⭐⭐)
- Typical improvement: Dice +1-3%

#### **Loss Function** (`src/losses/dice_focal.py`)
```python
DiceFocalLoss(gamma=2.0, alpha=0.75, ignore_index=2)
```
- **DiceLoss**: 处理类别不平衡
- **FocalLoss**: γ=2.0 聚焦难分类样本，α=0.75 前景权重
- **ignore_index=2**: 排除未标注区域
- **Deep Supervision**: 多尺度损失权重 `[1.0, 0.5, 0.25]`

**历史变更**:
- `TverskyLoss + DiceCELoss` → `DiceFocalLoss` (commit 37261c4)

#### **Data Split Strategy** (`src/data/dataset.py`)
Two modes available:
1. **scroll_id split** (`split_by_scroll_id()`): Train on some scrolls, validate on others
2. **Sequential split** (`split_sequential()`): Front 80% train, back 20% validate (current baseline)

**Current Implementation**: Sequential split (default)
- **Total samples**: 806 across 6 scrolls
- **Training set**: First 644 samples (80%)
- **Validation set**: Last 162 samples (20%)
- **Validation scroll_id distribution**:
  - 34117: 75 samples (46%)
  - 35360: 37 samples (23%)
  - 26010: 25 samples (15%)
  - 26002: 17 samples (11%)
  - 44430: 5 samples (3%)
  - 53997: 3 samples (2%)

**Important**: The validation set contains samples from ALL 6 scrolls, NOT just scroll_id=26002. The split is purely sequential based on CSV row order, not based on scroll identity.

## Competition Metric (Topology-Aware Scoring)

**Final Score** = 0.30 × TopoScore + 0.35 × SurfaceDice@τ + 0.35 × VOI_score

All three metrics are in [0, 1], higher is better. Leaderboard ranks by average score over all test volumes.

```python
# Official metric (topometrics library)
from topometrics import compute_leaderboard_score

report = compute_leaderboard_score(
    predictions=pred_mask,  # 3D numpy, binary {0, 1}
    labels=gt_mask,         # 3D numpy, {0, 1, 2}
    ignore_label=2,
    surface_tolerance=2.0,  # voxels
    voi_alpha=0.3,
)
# report.score, report.topo.toposcore, report.surface_dice, report.voi.voi_score

# Proxy metrics (src/core/metrics.py, faster for validation)
from core.metrics import compute_metrics_parallel
result = compute_metrics_parallel(pred, label, threshold=0.5, num_processes=8)
```

### Detailed Metric Breakdown

#### 1. SurfaceDice@τ (35% weight) - Surface Proximity
Measures fraction of surface points (pred + GT) within spatial tolerance τ of each other.
- **τ = 2.0** (in physical spacing units)
- **Tolerant to**: Slight boundary misplacement (≤2 voxels)
- **Computation**: Extract voxelized surfaces → compute nearest-surface distances → count matches ≤ τ
- **Edge cases**: Both empty → 1.0, one empty → 0.0

#### 2. VOI_score (35% weight) - Instance Consistency
Variation of Information measures split/merge errors in connected components.
- **Formula**: VOI_score = 1 / (1 + α × VOI_total), where α=0.3
- **VOI_total** = VOI_split + VOI_merge
  - VOI_split = H(GT | Pred) - over-segmentation penalty
  - VOI_merge = H(Pred | GT) - under-segmentation penalty
- **Connectivity**: 26-connectivity in 3D
- **Sensitive to**: Artificial bridges (merge↓) and within-sheet splits (split↓)

#### 3. TopoScore (30% weight) - Topological Correctness
Betti matching from algebraic topology compares topological features in each dimension.
- **k=0 (components)**: Number of disconnected pieces
- **k=1 (tunnels/handles)**: Number of loops/holes
- **k=2 (cavities)**: Number of enclosed voids
- **Weights**: w₀=0.34, w₁=0.33, w₂=0.33 (renormalized if dimension inactive)
- **Computation**: Per-dimension Topological-F1 based on matched Betti numbers

### Error Pattern vs Metric Response

| Error Pattern | SurfaceDice@τ | VOI_score | TopoScore |
|---------------|---------------|-----------|-----------|
| Boundary shift ≤2 voxels | Tolerant (≈1.0) | Unaffected | Unaffected |
| **Bridge between layers** | Local effect (may stay high) | **Merge ↓** | **k=0/k=1 ↓** |
| **Split within sheet** | Local effect (may stay high) | **Split ↓** | **k=0 ↓** |
| Spurious holes/handles | Local effect | Small/none | **k=1/k=2 ↓** |

### Metric Implications for Model Design
- **Avoid bridges**: Thin connections between layers devastate VOI_merge and TopoScore (k=0, k=1)
- **Maintain continuity**: Breaks within a sheet hurt VOI_split and TopoScore (k=0)
- **Surface tolerance**: ±2 voxel boundary errors are forgiven by SurfaceDice
- **Augmentation strategy**:
  - Coarse dropout (15.6%) trains model to handle gaps without breaking continuity
  - No erosion/dilation augmentation (would alter topology)
- **Loss design**: TverskyLoss (α=0.7) emphasizes recall to prevent splits

## Dataset Details

### Data Format Specification

#### Raw Data (`data/raw/`)
```
data/raw/
├── train.csv              # id, scroll_id 两列
├── train_images/*.tif     # 原始 CT volumes
└── train_masks/*.tif      # 原始标注
```
- **Image**: `(320, 320, 320)`, uint8, range `[0, 255]`
- **Label**: `(320, 320, 320)`, uint8, values `{0, 1, 2}`
- **文件名**: 纯数字 ID (如 `1004283650.tif`)
- **样本数**: 786

#### Preprocessed Data (`data/npy_160/`)
```
data/npy_160/
├── train.csv              # 同 raw
├── images/*.npy           # 预处理后的 volumes
└── labels/*.npy           # 预处理后的标注
```
- **Image**: `(1, 160, 160, 160)`, float16, range `[0.0, 1.0]`
- **Label**: `(1, 160, 160, 160)`, uint8, values `{0, 1, 2}`
- **文件名**: 纯数字 ID (如 `1004283650.npy`)
- **Channel 维度**: 第 0 维是 channel，用于 MONAI transforms 兼容

#### Data Loading Pipeline
```python
# Dataset.__getitem__ 返回
image: torch.Tensor  # (1, 160, 160, 160), float16
label: torch.Tensor  # (1, 160, 160, 160), uint8
frag_id: str         # 如 "1004283650"

# on_after_batch_transfer 后
images: torch.Tensor  # (B, 1, 160, 160, 160), float32
labels: torch.Tensor  # (B, 1, 160, 160, 160), long
```

### Data Acquisition
- **Source**: Herculaneum papyrus scrolls (carbonized in AD 79)
- **CT Scanners**:
  - ESRF synchrotron (Grenoble, beamline BM18)
  - DLS synchrotron (Oxford, beamline I12)
- **Format**: 3D volumetric chunks, variable dimensions (mostly 320³, some 256³)

### Papyrus Structure
- **Two-layer composition**:
  - **Recto**: Horizontal fibers (target surface, faces scroll center/umbilicus)
  - **Verso**: Vertical fibers (on top of recto)
- **Ideal segmentation**: Recto surface only
- **Acceptable segmentation**: Combined recto+verso position (within reasonable approximation)
- **State**: Partially damaged, frayed from carbonization

### Label Distribution

| scroll_id | Count | Characteristics |
|-----------|-------|-----------------|
| 34117 | 382 | ~49% unlabeled (many ignore regions) |
| 35360 | 176 | Mixed labeling quality |
| 26010 | 130 | Medium quality |
| 26002 | 88 | **Fully labeled, clean, recommended for validation** |
| 44430 | 17 | Rare, limited training signal |
| 53997 | 13 | Rare, limited training signal |

**Total**: 806 samples across 6 scrolls

### Label Encoding
- **0 = Background**: Air, non-papyrus material
- **1 = Foreground**: Papyrus surface (recto layer, or recto+verso approximation)
- **2 = Ignore**: Uncertain/unlabeled regions (excluded from loss and metrics)

### Training Data Characteristics
- **Preprocessed sizes**: Resized to 160³ or 256³ from original 320³
- **Current baseline**: 160³ input (GPU memory constraint for T4/P100)
- **Split strategy**: Sequential (front 80% train, back 20% val)
- **Validation set**: 162 samples from all 6 scrolls (primarily 34117, 35360, 26010, with smaller contributions from 26002, 44430, 53997)

### Data Evolution During Competition
⚠️ **Important**: The competition organizers will release additional labeled data during the competition as their team semi-manually unwraps more papyrus. These new labels will be:
- **Less curated** than the original training set
- **Potentially noisy** (skip careful proofreading/refinement)
- **Judgment required**: Evaluate quality before incorporating into training

### Physical Properties
- **Voxel spacing**: Variable per volume (recorded in metadata)
- **Surface tolerance**: τ=2.0 in physical units (not voxels)
- **Material**: Carbonized papyrus (high density contrast in CT)
- **Geometry**: Tightly wound, compressed, sometimes touching adjacent layers

## Training Configuration

Hardcoded in `src/scripts/train.py`:

| Config | Value | Purpose |
|--------|-------|---------|
| Model | SegResNetDS | Deep Supervision (dsdepth=3) |
| Input Size | 160³ | GPU memory constraint |
| Batch Size | 3 | Per-GPU batch |
| Accumulate Grad | 12 | Effective batch = 36 |
| Learning Rate | 1e-3 | Warmup-safe for FP16 |
| Weight Decay | 1e-4 | L2 regularization |
| Precision | FP16-mixed | GPU acceleration |
| Max Epochs | 300 | Extended training |
| Early Stop Patience | 20 epochs | Prevent overfitting |
| Warmup Epochs | 10 | Stable FP16 training |
| Gradient Clip | 1.0 (norm) | Prevent instability |
| Optimizer | AdamW | |
| Scheduler | Warmup (10 epochs) → CosineAnneal | |
| Loss | DiceFocalLoss(γ=2.0, α=0.75) | Focal + Dice |

**Model-specific parameters**:
- SegResNetDS: `init_filters=32`, `dsdepth=3` (无 dropout_prob)

**DataLoader settings**:
- Num workers: 8 (CPU loaders)
- Prefetch factor: 4
- Pin memory: True
- Val ratio: 0.2 (20%)

## Current Experiment Status

### 最新 Checkpoint
```
logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_263_dice_0.5398.ckpt
```

### 当前增强配置 (dataset.py)
```python
RandFlipd × 3 轴 (prob=0.5)
RandRotate90d (xy平面, prob=0.5)  # 新增 commit e9c0ffd
RandRotated (±30°, prob=0.5)
# CoarseDropout 当前关闭 (消融实验 commit 611a0cc)
RandShiftIntensityd (±0.1, prob=0.5)
RandGaussianNoised (σ=0.01, prob=0.3)
```

### 实验历史 (按时间倒序)
| Commit | 变更 | 备注 |
|--------|------|------|
| e9c0ffd | +RandRotate90d(xy) | 无插值损失 |
| 611a0cc | -CoarseDropout | 消融实验 |
| 37261c4 | DiceFocalLoss | 替代 TverskyLoss+DiceCE |

### 验证集分析结论
- **FP/FN 比例**: 约 3.7 (误检 > 漏检)
- **VOI_merge ≈ VOI_split ≈ 1.4**: 桥接和断裂问题相当
- **TopoScore 是瓶颈**: 0.16-0.25，SurfaceDice 已较好 (0.87+)
- **最佳阈值**: 0.6 (Score=0.5629)

## Inference Strategy (`src/scripts/inference.py`)

**Test-Time Augmentation (TTA)**:
- 8 flip combinations (z, y, x axes)
- No rotation (nearest interpolation causes label jaggedness)
- Average predictions after reversing flips

**Dual-GPU inference**:
- Splits test files between GPU0 and GPU1
- ThreadPoolExecutor with 2 workers
- Each GPU processes its batch independently

**Configuration** (modify in script):
- `USE_KAGGLE`: True for Kaggle paths, False for local
- `USE_DUAL_GPU`: Enable/disable parallel processing
- `TTA_ENABLED`: Enable/disable test-time augmentation
- `THRESHOLD`: Binarization threshold (default 0.5)

## Key File Locations

| File | Responsibility |
|------|-----------------|
| `scripts/train.py` | Entry point, VesuviusModule, SegResNetDS training with Deep Supervision |
| `scripts/evaluate.py` | Full offline validation (TopoScore, SurfaceDice@τ, VOI) on validation set |
| `scripts/postprocess_eval.py` | Grid search for rm_small and opening parameters |
| `scripts/inference.py` | TTA, dual-GPU inference, submission.zip generation |
| `scripts/visualize_predictions.py` | Validation set visualization (8 samples) |
| `scripts/visualization/` | Optional diagnostic tools (multiscale, fragmentation, dropout) |
| `core/models.py` | Model factory (SegResNetDS, SegResNet, UNet, SwinUNETR) |
| `data/dataset.py` | Dataset, DataModule, GPU augmentation pipeline |
| `losses/combined.py` | TverskyLoss (α=0.5, β=0.5) + DiceCELoss |
| `core/metrics.py` | Parallel Dice/Surface Dice computation (EDT) |
| `data/preprocess.py` | Volume resizing, distance map computation |

## Input/Output Specification

**Model I/O**:
- Input: `(B, 1, D, H, W)` - single channel CT volume, float32, range [0, 1]
- Output at training: list of 3 tensors from SegResNetDS `[(B,2,160,160,160), (B,2,80,80,80), (B,2,40,40,40)]`
- Output at inference: Full-resolution tensor used `(B, 2, 160, 160, 160)` logits

**Label encoding**:
- 0: Background
- 1: Foreground (scroll surface)
- 2: Ignore (unlabeled, excluded from loss)

**Data types**:
- Images: float16 during loading, float32 for model
- Labels: uint8 during transfer, long for loss computation

## Optimization Patterns

1. **Memory**: FP16 tensors, gradient checkpointing, batch accumulation
2. **Speed**: GPU augmentation, parallel metrics, dual-GPU inference, matmul precision=medium
3. **Stability**: Warmup scheduler, gradient clipping, early stopping
4. **Accuracy**: Aggressive augmentation, combined loss, TTA

## Common Development Workflows

### Run full evaluation with all metrics
```bash
cd src
python ./scripts/evaluate.py
```
Computes TopoScore, SurfaceDice@τ, VOI, and Dice on validation set using parallel metrics (8 workers × 8 EDT threads).

### Search for optimal post-processing parameters
```bash
cd src
python ./scripts/postprocess_eval.py
```
Grid search over `rm_small` (100, 500) and `opening_iter` (1, 2) configurations. Outputs best parameters and improvement over baseline.

### Visualize validation predictions
```bash
cd src
python ./scripts/visualize_predictions.py
```
Generates visualizations for first 8 validation samples with metrics overlays.

### Diagnostic visualization tools
```bash
cd src/scripts/visualization

# Multi-scale outputs from SegResNetDS
python visualize_multiscale.py

# Most fragmented samples (high CC count)
python visualize_fragmentation.py

# CoarseDropout augmentation effects
python visualize_dropout.py
```

### Experiment with new augmentation
1. Modify `_get_train_transforms()` in `src/data/dataset.py`
2. Train with `python train.py --name aug_experiment --offline`
3. Evaluate with `python ./scripts/evaluate.py`

### Try different model
1. Change `MODEL_NAME` in `src/scripts/train.py` to "segresnet", "unet", or "swinunetr"
2. Adjust `INIT_FILTERS` if needed
3. Train and compare metrics via `evaluate.py`

### Tune post-processing threshold
1. After training, modify `THRESHOLD` in `evaluate.py`
2. Try different thresholds (0.3, 0.5, 0.6, 0.75)
3. Compare TopoScore vs SurfaceDice vs VOI for each threshold

### Debug training issues
1. Use `--debug` flag to run 2 batches only
2. Check logs in `logs/` directory
3. Use visualization tools to inspect outputs

## Submission Format

```python
import tifffile, zipfile

# Save predictions as TIFF (must match source dimensions and dtype)
tifffile.imwrite(f'{vol_id}.tif', mask.astype(np.uint8))

# Create submission zip (only filenames, no directory structure)
with zipfile.ZipFile('submission.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in pred_files:
        zf.write(f, f.name)  # Only filename, no directory
```

### Submission Requirements
- **Format**: Single `submission.zip` containing one `.tif` per test image
- **Naming**: Each mask named `[image_id].tif`
- **Dimensions**: Must match source image exactly
- **Data type**: Same as training masks (uint8)
- **Kaggle limits**:
  - GPU/CPU Notebook: ≤9 hours runtime
  - Internet access: Disabled
  - External data: Pre-trained models allowed if freely & publicly available
  - Submission file: Must be named `submission.zip`

### Scoring Time
⚠️ Metric computation is computationally expensive - scoring may take **several hours** to complete due to:
- Surface distance computation (EDT on 3D volumes)
- Connected component analysis (26-connectivity)
- Betti number matching (persistent homology)
- Average over all test volumes

## Architecture Details & Implementation Notes

### SegResNetDS Multi-Output Handling

**Training Mode**:
- Model returns `list[3]` of logits at different scales: `[160³, 80³, 40³]`
- Loss computed at each scale with weights: `[1.0, 0.5, 0.25]`
- Labels downsampled to match each scale: `interpolate(..., scale_factor=1/2, mode='nearest')`
- **Implementation** (`src/scripts/train.py:training_step`):
  ```python
  outputs = self(images)  # Returns list[3]
  if isinstance(outputs, list):
      for i, logits in enumerate(outputs):
          # Downsample labels if i > 0
          # Compute loss at each scale
  ```

**Inference Mode**:
- Model can run in `.train()` mode to get all 3 outputs for analysis
- Model can run in `.eval()` mode to get single output (default, more efficient)
- **Inference** uses full-resolution output only: `logits[0]` for standard inference

### Evaluation Workflow

**Two main evaluation scripts**:

1. **`evaluate.py`** - Single-pass validation
   - Loads checkpoint, runs inference on validation set
   - Computes all metrics: Dice, TopoScore, SurfaceDice@τ, VOI
   - Single `THRESHOLD` value (0.6 default)
   - Output: Summary of average metrics
   - **Use for**: Quick validation of model performance

2. **`postprocess_eval.py`** - Post-processing parameter search
   - Tests baseline + 5 post-processing configs
   - Configs: rm_small (100, 500), opening (1, 2), combinations
   - Output: CSV with per-config metrics, best config summary
   - **Use for**: Finding optimal post-processing (can improve VOI/TopoScore)

**Recommended workflow**:
```
1. Train model → checkpoint.ckpt
2. Run evaluate.py → baseline metrics
3. Run postprocess_eval.py → best post-processing params
4. Use best config in inference.py for submission
```

### Inference Handling of SegResNetDS

All inference scripts (`evaluate.py`, `postprocess_eval.py`, `inference.py`) handle SegResNetDS properly:
```python
logits = model(batch)
if isinstance(logits, list):
    logits = logits[0]  # Take full-resolution output
prob = torch.softmax(logits, dim=1)[:, 1]
```

This pattern ensures compatibility with both SegResNet and SegResNetDS.

### Post-Processing in Inference

**`inference.py` includes**:
- `POSTPROCESS_RM_SMALL=True`, `POSTPROCESS_MIN_SIZE=100` (default)
- Removes 26-connected components < 100 voxels after thresholding
- Applied at model output resolution (160³) before upsampling to original
- **To disable**: Set `POSTPROCESS_RM_SMALL=False` in script

**How it works**:
```
1. Model inference → probabilities
2. Threshold at 0.5 → binary mask
3. Remove small components (< 100 voxels)
4. Upsample to original volume size (nearest neighbor)
5. Save as TIFF
```

## Important Notes & Common Pitfalls

### 常见编码错误 (Claude 易犯)

#### 1. 模型构建
```python
# ❌ 错误: create_model 不存在
from core.models import create_model

# ✅ 正确: 直接用 MONAI 或参考 inference.py 的 build_model
from monai.networks.nets import SegResNetDS
model = SegResNetDS(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    init_filters=32,
    dsdepth=3,
)

# ❌ 错误: SegResNetDS 没有 dropout_prob 参数
model = SegResNetDS(..., dropout_prob=0.2)  # TypeError

# ✅ 正确: SegResNet 有 dropout_prob，SegResNetDS 没有
```

#### 2. 数据维度处理
```python
# 数据格式: (1, 160, 160, 160) 带 channel 维度

# ❌ 错误: 直接用于可视化
image = np.load("xxx.npy")  # (1, 160, 160, 160)
plt.imshow(image[80])  # TypeError: Invalid shape

# ✅ 正确: squeeze channel 维度
image = np.load("xxx.npy")
if image.ndim == 4:
    image = image[0]  # (160, 160, 160)
plt.imshow(image[80])

# ⚠️ 注意: MONAI transforms 需要 channel 维度，可视化不需要
```

#### 3. Checkpoint 路径
```python
# ❌ 错误: 假设旧路径存在
CHECKPOINT = "/root/.../epoch_170_dice_0.7556.ckpt"

# ✅ 正确: 先确认路径，或让用户指定
# 当前最新: logs/segresnetds_dicefocal_160_0102_1117/checkpoints/
```

#### 4. 验证集样本 ID
```python
# ❌ 错误: 假设样本 ID 格式为 "scroll_id_xxxxx"
sample_id = "26002_00039"

# ✅ 正确: 样本 ID 是纯数字
sample_id = "1004283650"  # 从 train.csv 的 id 列获取
```

#### 5. 显存占用时推理
```python
# ❌ 错误: 训练时显存被占用，直接跑大 batch 推理
model.eval()
for batch in dataloader:  # 可能 OOM

# ✅ 正确: batch=1 逐个推理，及时清理
for sample in samples:
    with torch.no_grad():
        pred = model(sample.unsqueeze(0))
    torch.cuda.empty_cache()  # 释放显存
```

#### 6. 上采样分辨率
```python
# ❌ 错误: 直接 zoom 到 320 假设原始都是 320³
pred_320 = zoom(pred_160, 2.0, order=0)

# ✅ 正确: 根据实际原始尺寸计算 scale
raw_shape = tifffile.imread(raw_path).shape  # 可能是 (320,320,320) 或其他
scale = raw_shape[0] / pred.shape[0]
pred_full = zoom(pred, scale, order=0)
```

#### 7. MONAI transforms spatial_axes
```python
# 数据格式: (C, D, H, W) = (C, Z, Y, X)

# ❌ 错误: 混淆 spatial_axes
MT.RandRotate90d(..., spatial_axes=(0, 1))  # 这是 Z-Y 平面，不是 xy

# ✅ 正确: xy 平面 = (1, 2) = (Y, X)，绕 Z 轴旋转
MT.RandRotate90d(..., spatial_axes=(1, 2))  # xy 平面内旋转
```

### GPU 显存注意事项

| 操作 | 显存占用 | 建议 |
|------|---------|------|
| 训练 batch=3 | ~20 GB | RTX 4090 可用 |
| 推理 batch=1 | ~8 GB | 训练时可同时跑 |
| 推理 batch=4 | ~16 GB | 需单独 GPU |
| TTA (8 flip) | ~10 GB | 逐个 flip 处理 |

**训练时跑推理脚本**: 必须 `batch=1` 并加 `torch.cuda.empty_cache()`

### Data Types & Shapes

- **Images during loading**: float16 → float32 on GPU
- **Labels during loading**: uint8 → long for loss computation
- **Deep Supervision labels**: Must keep dim=1 for interpolation: `(B, 1, D, H, W)` not `(B, D, H, W)`
  - **Error to avoid**: `.squeeze(1)` before loss computation with DS
  - **Correct**: Keep `(B, 1, D, H, W)` format, let loss handle it

### Model Selection

- **SegResNetDS** (current): Best gradient flow, faster convergence, limits topology improvement
- **SegResNet**: If memory is tight (saves ~20% VRAM vs SegResNetDS)
- **SwinUNETR**: If Transformer features help (requires more VRAM, slower training)

### Augmentation Sensitivity

- **CoarseDropout**: 20 holes × 24³ for 160³ input (≈3.2% average dropout)
  - Too aggressive (>20% dropout): Model under-learns surface connectivity
  - Too conservative (<2% dropout): No benefit from occlusion augmentation
- **Rotation ±30°**: Important for view invariance, no erosion/dilation (preserves topology)

### Metric Interpretation

| Metric | What it measures | Sensitive to |
|--------|------------------|--------------|
| **Dice** | Pixel-level overlap | All errors equally |
| **SurfaceDice@τ** | Surface proximity (±2 voxel tolerance) | Boundary misplacement |
| **VOI_score** | Component correctness (splits/merges) | Bridges, internal splits |
| **TopoScore** | Topological features (Betti numbers) | Fundamental topology changes |

**Typical order of importance for Vesuvius**: TopoScore > VOI > SurfaceDice > Dice

### Checkpoint Selection

- Latest checkpoint may not be best (training continues past optimal point)
- Early Stopping with patience=20 should stop at good point
- Check `logs/segresnetds_160_ds3_*/checkpoints/` for all saved checkpoints
- Best validation Dice usually correlates with good topological metrics

## Dependencies

**Core**: `pytorch_lightning`, `monai`, `torch`, `numpy`, `scipy`, `tifffile`, `wandb`
**Metrics**: `edt`, `surface-distance`, `topometrics` (install from `metrics/topological-metrics-kaggle`)
**System**: GPU with CUDA, 24+ GB VRAM (RTX 4090), 8+ CPU cores

## 分析脚本 (未跟踪)

`src/scripts/` 下的临时分析脚本：

| 脚本 | 用途 |
|------|------|
| `analyze_fp_fn.py` | 分析 FP/FN 比例和 VOI_split/merge |
| `analyze_threshold.py` | 测试不同阈值对指标的影响 |
| `analyze_thickness.py` | 分析 GT 和预测的厚度、CC 数量 |
| `export_predictions_for_3d_view.py` | 导出预测结果供 3D 查看 |
| `visualize_augmentation.py` | 可视化数据增强效果 |

## 用户偏好与约定

### 代码风格
- **禁止自行运行长耗时程序** - 写好脚本让用户执行
- **硬编码配置** - 不使用命令行参数，直接修改脚本内常量
- **中文交流** - 所有解释和讨论使用中文

### 脚本编写约定
```python
# 配置区放在文件开头，大写常量
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/xxx/checkpoints/xxx.ckpt"
DATA_DIR = Path("/root/lanyun-tmp/kaggle/data/npy_160")
THRESHOLD = 0.5
DEVICE = "cuda"

# 输出目录统一放在 visualizations/ 或 export_*/
OUT_DIR = Path("/root/lanyun-tmp/kaggle/visualizations/xxx")
```

### 路径约定
```
/root/lanyun-tmp/kaggle/
├── data/
│   ├── raw/              # 原始 TIF (320³)
│   ├── npy_160/          # 预处理 NPY (160³)
│   └── npy_fullres/      # 全分辨率 NPY
├── logs/                 # 训练日志和 checkpoints
├── src/scripts/          # 所有脚本
├── visualizations/       # 可视化输出
└── export_*/             # 导出文件
```
