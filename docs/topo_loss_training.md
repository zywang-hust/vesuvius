# Topological Loss (Betti Matching) – Patch Training Notes

This repo includes an optional **topology-aware loss** based on the **Betti Matching** C++/pybind module (from `Betti-Matching-3D`).

The practical blocker is **runtime**: the matcher runs on **CPU** and can dominate step time if used at full resolution.

## Environment

All scripts here assume the project conda env:

```bash
conda activate ven
```

The compiled module should be importable as `betti_matching`. In this repo it is typically found at:

`topological-metrics-kaggle/external/Betti-Matching-3D/build/betti_matching*.so`

If it is missing, build it via the metrics package:

```bash
cd topological-metrics-kaggle
make build-betti
```

## Benchmark (real patches + real model outputs)

Run:

```bash
python src/scripts/benchmark_topoloss_patch.py
```

This script:
1) Samples a *real* patch batch from `data/npy_fullres` (same sampler as `train_patch.py`),
2) Runs inference with `epoch_183_dice_0.5794.ckpt`,
3) Times Betti-matching loss for several downsample/sample-count settings,
4) Shows multi-core scaling of `bm.compute_matching(list)` vs sequential calls.

On the current machine (208 CPU threads, 8× H20), for patch size `160³` and batch size `12`:

- `downsample=4` (40³), `max_samples=12`: ~`0.40s` per call
- `downsample=2` (80³), `max_samples=4`: ~`1.50s` per call
- `downsample=1` (160³), `max_samples=1`: ~`6.74s` per call

`compute_matching` is the dominant part (>95% of total time).

If you require the strict constraint **full-res (downsample=1) + full batch coverage (bs=12) + every step + 8×DDP**,
the step time becomes dominated by CPU topo matching (tens of seconds per step).
See `docs/topo_betti_matching_fullres.md` for the real-scenario DDP benchmark and CPU scheduling knobs.

## Topology fine-tune script

Use:

```bash
python src/scripts/train_patch_topo.py
```

This starts from the patch checkpoint and adds a topology term:

`total_loss = base_loss + TOPO_WEIGHT * topo_loss`

Key knobs (hardcoded at the top of the script):

- `TOPO_WEIGHT`: strength of topology regularizer
- `TOPO_DOWNSAMPLE`: reduce resolution before matching (main runtime lever)
- `TOPO_MAX_SAMPLES`: compute topo loss on only the first `N` samples in each batch
- `TOPO_EVERY_N_STEPS`: compute topo loss every `N` steps (amortize CPU cost)

Suggested starting point if you want topo signal without stalling training:

- `TOPO_DOWNSAMPLE = 4`
- `TOPO_MAX_SAMPLES = BATCH_SIZE`
- `TOPO_EVERY_N_STEPS = 1`
- `TOPO_WEIGHT = 0.01 ~ 0.1` (tune)

If you need stronger topo pressure, prefer increasing `TOPO_WEIGHT` first, and only then moving `TOPO_DOWNSAMPLE` from `4 -> 2` (which is much slower).
