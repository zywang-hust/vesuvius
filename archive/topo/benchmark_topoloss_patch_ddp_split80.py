#!/usr/bin/env python3
"""
DDP benchmark for Betti-matching topo loss on real patch inference outputs:
  - Baseline: no topo
  - Topo(full): 160^3, downsample=1
  - Topo(split): split 160^3 into 8×80^3 blocks, downsample=1

This is meant to answer the practical question:
  "Is full 160^3 topo loss per step usable? If not, how much faster is 8×80^3?"

IMPORTANT: split(8×80^3) is NOT mathematically equivalent to full 160^3 topo loss.
This script measures runtime and reports that the objective changes.

Run (in conda env `ven`):
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate ven
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    BM_PIN_CPU=1 BM_NUMA_MEM=1 \
    torchrun --standalone --nproc_per_node=8 src/scripts/benchmark_topoloss_patch_ddp_split80.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from monai.networks.nets import SegResNetDS

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
os.sys.path.insert(0, str(SRC_DIR))

from core.lightning_module import VesuviusSegmentationModule
from data.patch_dataset import PatchDataset
from losses.betti_matching_loss import BettiMatchingLoss
from losses.dice_focal import DiceFocalLoss


# ---------------- Hardcoded config (match train_patch.py) ----------------
CKPT_PATH = REPO_ROOT / "epoch_183_dice_0.5794.ckpt"
DATA_DIR = REPO_ROOT / "data" / "npy_fullres"
CLASS_LOCATIONS_FILE = DATA_DIR / "class_locations.pkl"

PATCH_SIZE = (160, 160, 160)
BATCH_SIZE = 12  # per GPU
VAL_RATIO = 0.10
SEED = 42

USE_CHANNELS_LAST_3D = True
PRECISION_FP16 = True

# Topo loss config (FULL RESOLUTION!)
TOPO_DOWNSAMPLE = 1  # MUST remain 1 (no downsample)
TOPO_WEIGHT = 0.05

BLOCK_SIZE = 80
SPLIT_BM_BATCH_WORKERS = int(os.environ.get("SPLIT_BM_BATCH_WORKERS", "24"))

# Benchmark settings
WARMUP_STEPS = 1
MEASURE_STEPS = 1
# ------------------------------------------------------------------------


def _setup_distributed() -> Tuple[int, int, int]:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def _rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _expand_cpu_list(cpulist: str) -> list[int]:
    cpus: list[int] = []
    for part in cpulist.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(list(range(int(a), int(b) + 1)))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _pin_process_to_numa_cpus(local_rank: int, world_size: int) -> None:
    if os.environ.get("BM_PIN_CPU", "0") not in {"1", "true", "True"}:
        return
    if world_size <= 1:
        return

    import glob

    node_paths = sorted(glob.glob("/sys/devices/system/node/node*/cpulist"))
    if not node_paths:
        if _rank0():
            print("BM_PIN_CPU=1 but no NUMA cpulist found; skip pinning.", flush=True)
        return

    mode = os.environ.get("BM_PIN_CPU_MODE", "paired").strip().lower()
    if mode not in {"paired", "all", "physical"}:
        mode = "paired"

    nodes = []
    for p in node_paths:
        try:
            with open(p, "r") as f:
                nodes.append(_expand_cpu_list(f.read()))
        except Exception:
            continue
    nodes = [n for n in nodes if n]
    if not nodes:
        if _rank0():
            print("BM_PIN_CPU=1 but failed to parse NUMA cpulist; skip pinning.", flush=True)
        return

    num_nodes = len(nodes)
    ranks_per_node = int(np.ceil(world_size / float(num_nodes)))
    node_id = min(num_nodes - 1, local_rank // ranks_per_node)
    idx_in_node = local_rank - node_id * ranks_per_node

    node_cpus = nodes[node_id]
    if mode == "physical" and len(node_cpus) >= 2:
        node_cpus = node_cpus[: len(node_cpus) // 2]

    if mode == "paired":
        if len(node_cpus) % 2 == 0:
            half = len(node_cpus) // 2
            t0 = node_cpus[:half]
            t1 = node_cpus[half:]
            pairs = list(zip(t0, t1)) if len(t0) == len(t1) else [(c,) for c in node_cpus]
        else:
            pairs = [(c,) for c in node_cpus]
        pairs_per_rank = max(1, len(pairs) // ranks_per_node)
        start = idx_in_node * pairs_per_rank
        end = min(len(pairs), start + pairs_per_rank)
        chosen_pairs = pairs[start:end] if start < end else pairs
        cpu_set = sorted({c for pair in chosen_pairs for c in pair})
    else:
        cpus_per_rank = max(1, len(node_cpus) // ranks_per_node)
        start = idx_in_node * cpus_per_rank
        end = min(len(node_cpus), start + cpus_per_rank)
        cpu_set = node_cpus[start:end] if start < end else node_cpus

    try:
        os.sched_setaffinity(0, set(cpu_set))
    except Exception as e:
        if _rank0():
            print(f"BM_PIN_CPU=1 but failed to set affinity: {e}", flush=True)
        return

    print(
        f"[rank {local_rank:02d}] BM_PIN_CPU=1 mode={mode} node={node_id} "
        f"cpus={cpu_set[0]}..{cpu_set[-1]} (n={len(cpu_set)})",
        flush=True,
    )

    if os.environ.get("BM_NUMA_MEM", "0") in {"1", "true", "True"}:
        try:
            import ctypes

            libnuma = ctypes.CDLL("libnuma.so.1")
            libnuma.numa_available.restype = ctypes.c_int
            if libnuma.numa_available() != -1:
                libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
                libnuma.numa_set_preferred(ctypes.c_int(node_id))
                libnuma.numa_run_on_node.argtypes = [ctypes.c_int]
                libnuma.numa_run_on_node(ctypes.c_int(node_id))
                print(
                    f"[rank {local_rank:02d}] BM_NUMA_MEM=1 preferred_node={node_id}",
                    flush=True,
                )
        except Exception as e:
            if _rank0():
                print(f"BM_NUMA_MEM=1 but failed to set NUMA policy: {e}", flush=True)


def _load_one_batch(rank: int, world_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    import pickle

    with open(CLASS_LOCATIONS_FILE, "rb") as f:
        class_locations = pickle.load(f)
    all_vol_ids = sorted(class_locations.keys())
    train_size = int(len(all_vol_ids) * (1 - VAL_RATIO))
    train_vol_ids = all_vol_ids[:train_size]

    ds = PatchDataset(
        data_dir=str(DATA_DIR),
        vol_ids=train_vol_ids,
        class_locations=class_locations,
        patch_size=PATCH_SIZE,
        oversample_foreground_percent=0.33,
        num_patches=BATCH_SIZE,
        batch_size=BATCH_SIZE,
        is_train=False,
        transforms=None,
        seed=SEED,
        rank=rank,
        world_size=world_size,
    )
    images, labels = next(iter(ds))
    return images, labels


def _build_model(local_rank: int) -> torch.nn.Module:
    model_net = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=32,
        dsdepth=3,
    )
    if USE_CHANNELS_LAST_3D:
        model_net = model_net.to(memory_format=torch.channels_last_3d)

    module = VesuviusSegmentationModule(
        model=model_net,
        loss_fn=DiceFocalLoss(ignore_index=2),
        ds_weights=[1.0, 0.5, 0.25],
    )
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    module.load_state_dict(ckpt["state_dict"], strict=True)
    module.train()
    module.cuda(local_rank)
    return module


def _ddp_wrap(module: torch.nn.Module, local_rank: int) -> torch.nn.Module:
    return torch.nn.parallel.DistributedDataParallel(
        module,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
        static_graph=True,
        gradient_as_bucket_view=True,
    )


def _reduce_stats(value: float, op: dist.ReduceOp) -> float:
    t = torch.tensor([value], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=op)
    return float(t.item())


def _compute_base_loss(
    outputs: torch.Tensor | list,
    labels: torch.Tensor,
    base_loss_fn: DiceFocalLoss,
    ds_weights: Tuple[float, float, float] = (1.0, 0.5, 0.25),
) -> torch.Tensor:
    if isinstance(outputs, list):
        if len(outputs) != len(ds_weights):
            raise ValueError(f"outputs={len(outputs)} != ds_weights={len(ds_weights)}")
        total = None
        for i, logits_i in enumerate(outputs):
            if i == 0:
                labels_i = labels
            else:
                scale = 2**i
                labels_i = F.interpolate(
                    labels.float(),
                    scale_factor=1.0 / scale,
                    mode="nearest",
                ).long()
            li = base_loss_fn(logits_i, labels_i)
            w = float(ds_weights[i])
            total = li * w if total is None else total + li * w
        return total / float(sum(ds_weights))
    return base_loss_fn(outputs, labels)


def _split_2x2x2(x: torch.Tensor, block: int) -> torch.Tensor:
    d, h, w = int(x.shape[-3]), int(x.shape[-2]), int(x.shape[-1])
    if (d, h, w) != (2 * block, 2 * block, 2 * block):
        raise ValueError(f"expected spatial=(160,160,160) for block={block}, got {(d,h,w)}")
    blocks = []
    for z0 in (0, block):
        for y0 in (0, block):
            for x0 in (0, block):
                blocks.append(x[..., z0 : z0 + block, y0 : y0 + block, x0 : x0 + block])
    return torch.cat(blocks, dim=0)


def _time_ddp_step(
    ddp_module: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    topo_mode: str,
    topo_loss_fn: BettiMatchingLoss,
    topo_weight: float,
    base_loss_fn: DiceFocalLoss,
) -> Tuple[float, Dict[str, float]]:
    opt = torch.optim.AdamW(ddp_module.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=PRECISION_FP16)

    dist.barrier()
    topo_stats_last: Dict[str, float] = {}

    def compute_topo_loss(logits0: torch.Tensor, labels_: torch.Tensor) -> torch.Tensor:
        nonlocal topo_stats_last
        if topo_mode == "none":
            return torch.zeros((), device=logits0.device, dtype=logits0.dtype)
        if topo_mode == "full":
            os.environ["BETTI_MATCHING_BATCH_WORKERS"] = str(BATCH_SIZE)
            topo_out = topo_loss_fn(logits0, labels_, return_dict=True)
        elif topo_mode == "split80":
            os.environ["BETTI_MATCHING_BATCH_WORKERS"] = str(SPLIT_BM_BATCH_WORKERS)
            logits_b = _split_2x2x2(logits0, BLOCK_SIZE)
            labels_b = _split_2x2x2(labels_, BLOCK_SIZE)
            topo_out = topo_loss_fn(logits_b, labels_b, return_dict=True)
        else:
            raise ValueError(f"Unknown topo_mode={topo_mode}")

        topo_stats = topo_out.get("stats")
        if topo_stats is not None:
            topo_stats_last = {
                "seconds_prepare_numpy": float(topo_stats.seconds_prepare_numpy),
                "seconds_compute_matching": float(topo_stats.seconds_compute_matching),
                "seconds_gather_and_reduce": float(topo_stats.seconds_gather_and_reduce),
                "matched_terms": float(topo_stats.matched_pairs),
                "unmatched_terms": float(topo_stats.unmatched_pairs_input1),
            }
        return topo_out["loss"]

    # Warmup
    for _ in range(WARMUP_STEPS):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=PRECISION_FP16, dtype=torch.float16):
            outs = ddp_module(images)
            loss = _compute_base_loss(outs, labels, base_loss_fn)
            if topo_mode != "none":
                logits0 = outs[0] if isinstance(outs, list) else outs
                loss = loss + topo_weight * compute_topo_loss(logits0, labels)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dist.barrier()

    # Measure
    start = time.perf_counter()
    for _ in range(MEASURE_STEPS):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=PRECISION_FP16, dtype=torch.float16):
            outs = ddp_module(images)
            loss = _compute_base_loss(outs, labels, base_loss_fn)
            if topo_mode != "none":
                logits0 = outs[0] if isinstance(outs, list) else outs
                loss = loss + topo_weight * compute_topo_loss(logits0, labels)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    dist.barrier()
    end = time.perf_counter()

    elapsed = (end - start) / max(1, MEASURE_STEPS)
    return float(elapsed), topo_stats_last


def main() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rank, world_size, local_rank = _setup_distributed()
    _pin_process_to_numa_cpus(local_rank=local_rank, world_size=world_size)

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CKPT_PATH}")
    if not CLASS_LOCATIONS_FILE.exists():
        raise FileNotFoundError(f"Missing class_locations: {CLASS_LOCATIONS_FILE}")

    if _rank0():
        print("\n" + "=" * 120)
        print("DDP TopoLoss Step Benchmark: full 160^3 vs split 8×80^3 (FULL-RES, no downsample)")
        print("=" * 120)
        print(f"World size:           {world_size}")
        print(f"Per-GPU batch size:   {BATCH_SIZE}")
        print(f"Patch size:           {PATCH_SIZE}")
        print(f"Block size:           {BLOCK_SIZE}")
        print(f"SPLIT_BM_BATCH_WORKERS={SPLIT_BM_BATCH_WORKERS}")
        print(f"Warmup steps:         {WARMUP_STEPS}")
        print(f"Measure steps:        {MEASURE_STEPS}")
        print("=" * 120)

    images, labels = _load_one_batch(rank=rank, world_size=world_size)
    images = images.to(
        device=torch.device("cuda", local_rank),
        non_blocking=False,
        dtype=torch.float32,
    )
    if USE_CHANNELS_LAST_3D:
        images = images.to(memory_format=torch.channels_last_3d)
    labels = labels.to(
        device=torch.device("cuda", local_rank),
        non_blocking=False,
        dtype=torch.long,
    )

    base_loss_fn = DiceFocalLoss(ignore_index=2)
    topo_loss_fn = BettiMatchingLoss(
        ignore_index=2,
        foreground_label=1,
        use_background=True,
        include_input1_unmatched_pairs=True,
        include_input2_unmatched_pairs=False,
        downsample=TOPO_DOWNSAMPLE,
        max_samples=None,
        reduction="mean",
    )

    # no topo
    module = _build_model(local_rank)
    ddp_module = _ddp_wrap(module, local_rank)
    no_topo_t, _ = _time_ddp_step(
        ddp_module,
        images,
        labels,
        topo_mode="none",
        topo_loss_fn=topo_loss_fn,
        topo_weight=TOPO_WEIGHT,
        base_loss_fn=base_loss_fn,
    )
    del ddp_module, module
    torch.cuda.empty_cache()
    dist.barrier()

    # full topo
    module = _build_model(local_rank)
    ddp_module = _ddp_wrap(module, local_rank)
    full_t, full_stats = _time_ddp_step(
        ddp_module,
        images,
        labels,
        topo_mode="full",
        topo_loss_fn=topo_loss_fn,
        topo_weight=TOPO_WEIGHT,
        base_loss_fn=base_loss_fn,
    )
    del ddp_module, module
    torch.cuda.empty_cache()
    dist.barrier()

    # split topo
    module = _build_model(local_rank)
    ddp_module = _ddp_wrap(module, local_rank)
    split_t, split_stats = _time_ddp_step(
        ddp_module,
        images,
        labels,
        topo_mode="split80",
        topo_loss_fn=topo_loss_fn,
        topo_weight=TOPO_WEIGHT,
        base_loss_fn=base_loss_fn,
    )
    del ddp_module, module
    torch.cuda.empty_cache()
    dist.barrier()

    # Reduce across ranks (wall=max)
    no_topo_wall = _reduce_stats(no_topo_t, dist.ReduceOp.MAX)
    full_wall = _reduce_stats(full_t, dist.ReduceOp.MAX)
    split_wall = _reduce_stats(split_t, dist.ReduceOp.MAX)

    if _rank0():
        print("\n" + "-" * 120)
        print("Step time (seconds)  [wall = max over ranks]")
        print(f"  no_topo    : wall={no_topo_wall:.3f}s")
        print(f"  topo_full  : wall={full_wall:.3f}s   added=+{(full_wall-no_topo_wall):.3f}s")
        print(f"  topo_split : wall={split_wall:.3f}s   added=+{(split_wall-no_topo_wall):.3f}s")
        print(f"  speedup(full->split) = {full_wall/max(split_wall,1e-12):.3f}x")
        print("-" * 120)

    if full_stats:
        print(
            f"[rank {rank:02d}] full_stats: match={full_stats.get('seconds_compute_matching', 0.0):.3f}s "
            f"unmatched={int(full_stats.get('unmatched_terms', 0))}",
            flush=True,
        )
    if split_stats:
        print(
            f"[rank {rank:02d}] split_stats: match={split_stats.get('seconds_compute_matching', 0.0):.3f}s "
            f"unmatched={int(split_stats.get('unmatched_terms', 0))}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

