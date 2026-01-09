# Repository Guidelines

## Project Structure & Module Organization
- `src/` is the core package.
  - `src/scripts/`: full-volume train/eval/infer entrypoints (Lightning, metrics, TTA).
  - `src/scripts/patch/`: patch-based training/inference/export.
  - `src/core/`: model factory (`build_model`) and metric utilities.
  - `src/data/`: dataset + preprocessing pipelines.
  - `src/losses/`: custom losses (Dice/Focal, combined).
- `kaggle/`: notebook helpers (e.g., `kaggle/notebook_train.py`).
- `CLAUDE.md`: repo-specific workflow constraints and paths.

## Build, Test, and Development Commands
Python-only, no build step. Run from `src/scripts/` unless noted:
- Train (full volume, DDP): `python train.py --name my_experiment --offline`
- Train (patch): `python patch/train_patch.py`
- Debug (2 batches): `python train.py --debug`
- Evaluate metrics: `python evaluate.py` (upsamples predictions to raw label size)
- Post-process search: `python postprocess_eval.py`
- Inference (full volume): `python inference.py` (TTA + optional hysteresis)
- Inference (patch): `python patch/inference_patch.py`
- Preprocess (from `src/`): `python -m data.preprocess --size 160 --data_dir ../data/npy_320 --output_dir ../data/npy_160`
- Metrics install: `cd metrics/topological-metrics-kaggle && pip install -e .`

## Coding Style & Naming Conventions
- 4-space indentation; scripts are single-purpose and configuration is hardcoded at the top (e.g., `CHECKPOINT`, `DATA_DIR`, `THRESHOLD`).
- Labels use `{0,1,2}` with `2` as ignore; keep this in any new loss/metric.
- Data arrays are `(1, D, H, W)` with channel-first; avoid squeezing in training paths.

## Data & Pipeline Details
- `data.preprocess` resizes images with cubic interpolation (order=3) and labels with nearest (order=0); outputs float16 images and uint8 labels with a channel dimension.
- `data.dataset` uses sequential split and a custom collate; GPU augmentation happens in `on_after_batch_transfer` (flip x/y/z, rotate90 in xy, intensity shift, Gaussian noise).
- `scripts/train.py` uses SegResNetDS + DiceFocalLoss, deep supervision weights `[1.0, 0.5, 0.25]`, warmup + cosine LR, and optional step profiling.
- `scripts/inference.py` supports 8-way flip TTA, hysteresis thresholding, and optional small-component removal (26-connectivity).

## Testing Guidelines
- No unit-test suite is present. Validation is performed via `evaluate.py` and `postprocess_eval.py`.
- If adding tests, keep them lightweight and document the command here.

## Commit & Pull Request Guidelines
- Recent commits use `Type: summary` (e.g., `Perf: ...`, `Fix: ...`). Follow that convention.
- PRs should include: motivation, key config changes (LR, size, loss), and before/after metrics or visual evidence.

## Agent-Specific Instructions
- Prefer Chinese for communication, avoid long-running commands, and hardcode configs in scripts (see `CLAUDE.md`).
- Keep outputs under `visualizations/` or `export_*` when exporting artifacts.
