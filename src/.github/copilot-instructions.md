<!-- .github/copilot-instructions.md - Guidance for AI coding agents -->

# Copilot instructions for contributors and AI agents

Short, practical notes to help an AI agent be immediately productive in this codebase.

## Big picture
- Purpose: 3D segmentation pipeline for the Vesuvius Surface Detection challenge (preprocessing → training → inference → evaluation).
- Major components:
  - data/: preprocessing, dataset, and DataModule with GPU-side augmentations (`VesuviusDataModule`).
  - core/: model constructors and metrics (`build_model`, SegResNetDS deep-supervision, pretrained loaders).
  - losses/: project-specific losses (`CombinedLoss` handles ignore label 2).
  - scripts/: convenient orchestration scripts (train.py, evaluate.py, inference.py) — many are single-file runnable scripts.
  - logs/: runtime outputs, checkpoints and wandb artifacts.

## Key conventions and gotchas (must know)
- Label encoding: labels use {0=background, 1=foreground, 2=ignore}. Many modules expect `ignore_index=2` (see `losses/combined.py` and evaluation scripts).
- Data split: default is *sequential split* (first 80% train, last 20% val). There is also `split_by_scroll_id` for reproducible holdouts (`data/dataset.py`).
- DataLoader collate: `custom_collate` returns a list (not a stack). GPU transforms are applied later in `VesuviusDataModule.on_after_batch_transfer()` per-sample (MONAI transforms do not accept batch dims).
- Deep supervision: `SegResNetDS` returns a list of outputs. Training code in `scripts/train.py` accumulates per-output loss with weights [1.0, 0.5, 0.25]. When writing model or loss code, handle list outputs accordingly.
- Checkpoint loading: saved Lightning checkpoint state dict keys are prefixed `model.`; many scripts strip that prefix before `load_state_dict`. Use `map_location='cpu'` and `weights_only=False` for MONAI/Lightning compatibility.
- Preprocessing performance: code sets OMP/MKL/OPENBLAS env vars to `1` to avoid thread contention; `data/preprocess.py` uses multiprocessing with `maxtasksperchild=20` to reduce leaks.

## Useful commands & workflows (examples)
- Preprocess raw tif → npy 160³: 
  - python -m data.preprocess --size 160 --data_dir ../data/raw --output_dir ../data/npy_160
- Fix label dtype (saves disk):
  - python -m data.fix_labels_dtype --labels_dir ../data/npy_320/labels --num_workers 32
- Quick dataset tests:
  - python -m data.dataset
  - python -m core.models
- Train (single GPU Lightning run):
  - python -m scripts.train
  Notes: many training constants are top-of-file variables; edit them (BATCH_SIZE, DATA_DIR, etc.) or modify the file to expose CLI flags if needed.
- Evaluate (edit top-of-file CHECKPOINT / DATA_DIR then run):
  - python -m scripts.evaluate
  - Uses hybrid CPU/GPU strategy and multi-processing for metric computation (TopoScore, Surface Dice (EDT), VOI).
- Inference (edit script-level flags such as USE_KAGGLE, CHECKPOINT):
  - python -m scripts.inference
  - Supports TTA, dual-GPU parallelism, and optional postprocessing `rm_small` (26-connectivity).

## External dependencies & runtime notes
- Major libs: PyTorch, PyTorch Lightning, MONAI, WandB, SciPy, tifffile, topometrics, edt (for compute_surface_dice_fast). Ensure these are installed in the environment.
- SciPy required for some postprocess utilities and preprocessing; if missing some scripts install it (`pip install scipy tifffile monai wandb topometrics edt`).
- When profiling preprocessing or evaluation, watch OMP/MKL env vars to avoid thread oversubscription; containers may have cgroup cpu limits.

## Code patterns to emulate when adding features
- Handle ignore label 2 explicitly (masking) before one-hot or metric computation (see `losses/combined.py`).
- When adding DataLoader changes, preserve `custom_collate` semantics or update `on_after_batch_transfer` accordingly.
- For model checkpoints from Lightning/MONAI, strip `model.` prefix before calling `load_state_dict` or use `load_from_checkpoint` helpers.
- Keep heavy CPU work parallelized with `multiprocessing` pools and set reasonable `maxtasksperchild` / worker thread limits.

## Files to inspect for examples
- `scripts/train.py` — training loop, Deep Supervision handling, WandB logging, checkpointing
- `data/dataset.py` — DataModule, custom collate, GPU-side transformations
- `core/models.py` — model factory and pretrained-weight loading patterns
- `losses/combined.py` — label masking and loss composition
- `scripts/inference.py` — TTA, dual GPU inference pattern, and postprocessing steps
- `scripts/evaluate.py` — hybrid CPU/GPU evaluation, TopoScore/EDT/VOI usage

---
If any section looks unclear or you want more examples (e.g., specific refactors or CLI-ification of scripts), tell me which area to expand and I will iterate. ✅
