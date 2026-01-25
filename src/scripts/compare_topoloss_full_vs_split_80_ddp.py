#!/usr/bin/env python3
"""
Quantify the effect of splitting a full-res 160^3 patch into 8×80^3 blocks
for Betti-Matching topo loss (NO DOWNSAMPLE).

This answers:
  - How different is full topo loss vs "sum of 8 block topo losses"?
  - How do unmatched-pair counts change?
  - How does compute_matching runtime change?

Important:
  - This script DOES NOT claim equivalence; it measures the deviation.
  - It keeps full-res (downsample=1) throughout.
  - It uses real model inference outputs from `epoch_183_dice_0.5794.ckpt`.

Run (recommended, DDP 8 GPUs):
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate ven
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    BM_PIN_CPU=1 BM_NUMA_MEM=1 \
    torchrun --standalone --nproc_per_node=8 src/scripts/compare_topoloss_full_vs_split_80_ddp.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from monai.networks.nets import SegResNetDS

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
os.sys.path.insert(0, str(SRC_DIR))

from core.lightning_module import VesuviusSegmentationModule
from data.patch_dataset import PatchDataset
from losses.betti_matching_loss import BettiMatchingLoss
from losses.dice_focal import DiceFocalLoss


# ---------------- Hardcoded config (match real patch scenario) ----------------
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
TOPO_USE_BACKGROUND = True
TOPO_INCLUDE_INPUT1_UNMATCHED = True
TOPO_INCLUDE_INPUT2_UNMATCHED = os.environ.get("TOPO_INCLUDE_INPUT2_UNMATCHED", "0") in {
    "1",
    "true",
    "True",
}

# Split config: 160^3 -> 2×2×2 blocks of 80^3
BLOCK_SIZE = 80
BLOCKS_PER_SAMPLE = 8
CROSS_BLOCK_SIZE = BLOCK_SIZE  # boundary plane for 2×2×2 split analysis (160 -> 80|80)

# How many batches to sample per rank (keep small; full-res matching is expensive)
NUM_BATCHES = 3

# Parallel tuning:
# - Full (B=12) is typically best with default (12). Keep it explicit for clarity.
# - Split has N=B*8=96 inputs; limit concurrency to avoid runaway thread spawning.
FULL_BM_BATCH_WORKERS = BATCH_SIZE
SPLIT_BM_BATCH_WORKERS = int(os.environ.get("SPLIT_BM_BATCH_WORKERS", "0") or "0") or 24
# -----------------------------------------------------------------------------


def _setup_distributed() -> Tuple[bool, int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(local_rank)
    return True, rank, world_size, local_rank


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
    """
    Optional: pin each DDP rank to a disjoint CPU set, split across NUMA nodes.

    Enable with: BM_PIN_CPU=1
    """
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


def _load_batches(rank: int, world_size: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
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
        num_patches=BATCH_SIZE * NUM_BATCHES,
        batch_size=BATCH_SIZE,
        is_train=False,  # deterministic sequence
        transforms=None,
        seed=SEED,
        rank=rank,
        world_size=world_size,
    )
    it = iter(ds)
    batches = []
    for _ in range(NUM_BATCHES):
        batches.append(next(it))
    return batches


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
    module.eval()
    module.cuda(local_rank)
    return module


def _split_2x2x2(x: torch.Tensor, block: int) -> torch.Tensor:
    """
    Split a (B, ..., 160,160,160) tensor into 8 blocks of (B, ..., 80,80,80),
    concatenated along the batch dimension -> (8B, ..., 80,80,80).
    """
    if x.dim() < 4:
        raise ValueError(f"expected tensor with (B,...,D,H,W), got {x.shape}")
    d, h, w = int(x.shape[-3]), int(x.shape[-2]), int(x.shape[-1])
    if (d, h, w) != (2 * block, 2 * block, 2 * block):
        raise ValueError(f"expected spatial=(160,160,160) for block={block}, got {(d,h,w)}")

    blocks = []
    for z0 in (0, block):
        for y0 in (0, block):
            for x0 in (0, block):
                blocks.append(x[..., z0 : z0 + block, y0 : y0 + block, x0 : x0 + block])
    return torch.cat(blocks, dim=0)


def _set_bm_batch_workers(n: int) -> None:
    os.environ["BETTI_MATCHING_BATCH_WORKERS"] = str(int(n))


def _gather_metrics(metrics: torch.Tensor, *, is_dist: bool, world_size: int) -> torch.Tensor:
    if not is_dist:
        return metrics.unsqueeze(0)
    out_list = [torch.empty_like(metrics) for _ in range(world_size)]
    dist.all_gather(out_list, metrics)
    return torch.stack(out_list, dim=0)


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CKPT_PATH}")
    if not CLASS_LOCATIONS_FILE.exists():
        raise FileNotFoundError(f"Missing class_locations: {CLASS_LOCATIONS_FILE}")

    # Avoid CPU oversubscription from PyTorch/Numpy while leaving cores to the matcher threads.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    is_dist, rank, world_size, local_rank = _setup_distributed()
    _pin_process_to_numa_cpus(local_rank=local_rank, world_size=world_size)

    if _rank0():
        print("\n" + "=" * 120)
        print("Full 160^3 vs Split 8×80^3 TopoLoss Comparison (FULL-RES, no downsample)")
        print("=" * 120)
        print(f"World size:              {world_size}")
        print(f"Per-GPU batch size:      {BATCH_SIZE}")
        print(f"Patch size:              {PATCH_SIZE}")
        print(f"Block size:              {BLOCK_SIZE} (2×2×2 => {BLOCKS_PER_SAMPLE} blocks)")
        print(f"Num batches per rank:    {NUM_BATCHES}")
        print(f"Checkpoint:              {CKPT_PATH}")
        print(f"Topo downsample:         {TOPO_DOWNSAMPLE} (NO DOWNSAMPLE)")
        print(f"Topo include_input2_unmatched: {TOPO_INCLUDE_INPUT2_UNMATCHED}")
        print(f"Cross-block boundary:    {CROSS_BLOCK_SIZE}")
        print(f"Full BM_BATCH_WORKERS:   {FULL_BM_BATCH_WORKERS}")
        print(f"Split BM_BATCH_WORKERS:  {SPLIT_BM_BATCH_WORKERS}  (override via SPLIT_BM_BATCH_WORKERS env)")
        print("=" * 120)

    batches = _load_batches(rank=rank, world_size=world_size)
    model = _build_model(local_rank)

    topo = BettiMatchingLoss(
        ignore_index=2,
        foreground_label=1,
        use_background=TOPO_USE_BACKGROUND,
        include_input1_unmatched_pairs=TOPO_INCLUDE_INPUT1_UNMATCHED,
        include_input2_unmatched_pairs=TOPO_INCLUDE_INPUT2_UNMATCHED,
        downsample=TOPO_DOWNSAMPLE,
        max_samples=None,
        reduction="mean",
    )

    all_rows: List[torch.Tensor] = []

    for batch_idx, (images_cpu, labels_cpu) in enumerate(batches):
        images = images_cpu.to(
            device=torch.device("cuda", local_rank),
            non_blocking=False,
            dtype=torch.float32,
        )
        if USE_CHANNELS_LAST_3D:
            images = images.to(memory_format=torch.channels_last_3d)
        labels = labels_cpu.to(
            device=torch.device("cuda", local_rank),
            non_blocking=False,
            dtype=torch.long,
        )

        with torch.no_grad(), torch.amp.autocast(
            device_type="cuda",
            enabled=PRECISION_FP16,
            dtype=torch.float16,
        ):
            outs = model(images)
            logits0 = outs[0] if isinstance(outs, list) else outs

        # ---------------- Full 160^3 ----------------
        _set_bm_batch_workers(FULL_BM_BATCH_WORKERS)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        full_out = topo(
            logits0,
            labels,
            return_dict=True,
            return_per_sample=True,
            cross_block_size=CROSS_BLOCK_SIZE,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        full_loss_term = float(full_out["loss"].detach().float().item())
        full_loss_per = full_out["per_sample_loss"].detach().float()  # (B,)
        full_loss_sample_mean = float(full_loss_per.mean().item())
        full_unmatched_total = float(full_out["stats"].unmatched_pairs_input1)
        full_match_s = float(full_out["stats"].seconds_compute_matching)
        full_total_s = float(t1 - t0)
        cb = full_out.get("cross_block") or {}
        cb_i1_m_total = float(cb.get("input1_matched_total", 0))
        cb_i1_m_cross = float(cb.get("input1_matched_cross", 0))
        cb_i1_u_total = float(cb.get("input1_unmatched_total", 0))
        cb_i1_u_cross = float(cb.get("input1_unmatched_cross", 0))
        cb_i2_m_total = float(cb.get("input2_matched_total", 0))
        cb_i2_m_cross = float(cb.get("input2_matched_cross", 0))
        cb_i2_u_total = float(cb.get("input2_unmatched_total", 0))
        cb_i2_u_cross = float(cb.get("input2_unmatched_cross", 0))

        # ---------------- Split 8×80^3 ----------------
        logits_blocks = _split_2x2x2(logits0, BLOCK_SIZE)
        labels_blocks = _split_2x2x2(labels, BLOCK_SIZE)

        _set_bm_batch_workers(SPLIT_BM_BATCH_WORKERS)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        split_out = topo(logits_blocks, labels_blocks, return_dict=True, return_per_sample=True)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        split_loss_term = float(split_out["loss"].detach().float().item())
        split_loss_per_block = split_out["per_sample_loss"].detach().float()  # (8B,)
        split_loss_blocks = split_loss_per_block.reshape(BLOCKS_PER_SAMPLE, BATCH_SIZE)  # (8,B)

        # "sum(8×80^3 topo loss)" per original 160^3 sample
        split_loss_sum_blocks_per_sample = split_loss_blocks.sum(dim=0)  # (B,)
        split_loss_mean_blocks_per_sample = split_loss_blocks.mean(dim=0)  # (B,)

        split_loss_sum_blocks_mean = float(split_loss_sum_blocks_per_sample.mean().item())
        split_loss_mean_blocks_mean = float(split_loss_mean_blocks_per_sample.mean().item())

        split_unmatched_total = float(split_out["stats"].unmatched_pairs_input1)
        split_match_s = float(split_out["stats"].seconds_compute_matching)
        split_total_s = float(t3 - t2)

        eps = 1e-12
        ratio_term = split_loss_term / max(full_loss_term, eps)
        ratio_sum_blocks = split_loss_sum_blocks_mean / max(full_loss_sample_mean, eps)
        ratio_mean_blocks = split_loss_mean_blocks_mean / max(full_loss_sample_mean, eps)
        ratio_match_time = split_match_s / max(full_match_s, eps)
        ratio_unmatched_total = split_unmatched_total / max(full_unmatched_total, eps)

        row = torch.tensor(
            [
                full_loss_term,
                split_loss_term,
                full_loss_sample_mean,
                split_loss_mean_blocks_mean,
                split_loss_sum_blocks_mean,
                full_unmatched_total,
                split_unmatched_total,
                full_match_s,
                split_match_s,
                full_total_s,
                split_total_s,
                ratio_term,
                ratio_mean_blocks,
                ratio_sum_blocks,
                ratio_unmatched_total,
                ratio_match_time,
                cb_i1_m_total,
                cb_i1_m_cross,
                cb_i1_u_total,
                cb_i1_u_cross,
                cb_i2_m_total,
                cb_i2_m_cross,
                cb_i2_u_total,
                cb_i2_u_cross,
            ],
            device=torch.device("cuda", local_rank),
            dtype=torch.float64,
        )
        gathered = _gather_metrics(row, is_dist=is_dist, world_size=world_size)
        if _rank0():
            g = gathered.detach().cpu().numpy()  # (world, metrics)
            # Report mean over ranks for this batch_idx.
            mean = g.mean(axis=0)
            cb_sum = g[:, 16:24].sum(axis=0)
            i1_total = cb_sum[0] + cb_sum[2]
            i1_cross = cb_sum[1] + cb_sum[3]
            i1_ratio = (i1_cross / i1_total) if i1_total > 0 else 0.0
            i1_u_ratio = (cb_sum[3] / cb_sum[2]) if cb_sum[2] > 0 else 0.0
            i1_m_ratio = (cb_sum[1] / cb_sum[0]) if cb_sum[0] > 0 else 0.0
            i2_total = cb_sum[4] + cb_sum[6]
            i2_cross = cb_sum[5] + cb_sum[7]
            i2_ratio = (i2_cross / i2_total) if i2_total > 0 else 0.0
            i2_m_ratio = (cb_sum[5] / cb_sum[4]) if cb_sum[4] > 0 else 0.0
            print("\n" + "-" * 120)
            print(f"[batch {batch_idx}] mean-over-ranks")
            print(f"  full.term_loss                 = {mean[0]:.6g}")
            print(f"  split.term_loss                = {mean[1]:.6g}    (ratio={mean[11]:.4f})")
            print(f"  full.sample_mean_loss          = {mean[2]:.6g}")
            print(f"  split.mean(block_loss)         = {mean[3]:.6g}    (ratio={mean[12]:.4f})")
            print(f"  split.sum(block_loss)          = {mean[4]:.6g}    (ratio={mean[13]:.4f})")
            print(f"  full.unmatched_total           = {mean[5]:.0f}")
            print(f"  split.unmatched_total          = {mean[6]:.0f}    (ratio={mean[14]:.4f})")
            print(f"  full.compute_matching_s        = {mean[7]:.3f}")
            print(f"  split.compute_matching_s       = {mean[8]:.3f}    (ratio={mean[15]:.4f})")
            print(f"  full.total_call_s              = {mean[9]:.3f}")
            print(f"  split.total_call_s             = {mean[10]:.3f}")
            print(
                "  full.cross_block.input1_total  = "
                f"{i1_ratio*100.0:.2f}%  (cross={i1_cross:.0f} / total={i1_total:.0f})"
            )
            print(
                "  full.cross_block.input1_match  = "
                f"{i1_m_ratio*100.0:.2f}%  (cross={cb_sum[1]:.0f} / total={cb_sum[0]:.0f})"
            )
            print(
                "  full.cross_block.input1_unm    = "
                f"{i1_u_ratio*100.0:.2f}%  (cross={cb_sum[3]:.0f} / total={cb_sum[2]:.0f})"
            )
            if TOPO_INCLUDE_INPUT2_UNMATCHED:
                print(
                    "  full.cross_block.input2_total  = "
                    f"{i2_ratio*100.0:.2f}%  (cross={i2_cross:.0f} / total={i2_total:.0f})"
                )
                print(
                    "  full.cross_block.input2_match  = "
                    f"{i2_m_ratio*100.0:.2f}%  (cross={cb_sum[5]:.0f} / total={cb_sum[4]:.0f})"
                )
            print("-" * 120)

        all_rows.append(gathered.detach().cpu())

    if _rank0():
        allm = torch.cat(all_rows, dim=0).numpy()  # (NUM_BATCHES*world, metrics)
        mean = allm.mean(axis=0)
        std = allm.std(axis=0)
        cb_sum = allm[:, 16:24].sum(axis=0)
        i1_total = cb_sum[0] + cb_sum[2]
        i1_cross = cb_sum[1] + cb_sum[3]
        i1_ratio = (i1_cross / i1_total) if i1_total > 0 else 0.0
        i1_u_ratio = (cb_sum[3] / cb_sum[2]) if cb_sum[2] > 0 else 0.0
        i1_m_ratio = (cb_sum[1] / cb_sum[0]) if cb_sum[0] > 0 else 0.0
        i2_total = cb_sum[4] + cb_sum[6]
        i2_cross = cb_sum[5] + cb_sum[7]
        i2_ratio = (i2_cross / i2_total) if i2_total > 0 else 0.0
        i2_m_ratio = (cb_sum[5] / cb_sum[4]) if cb_sum[4] > 0 else 0.0
        print("\n" + "=" * 120)
        print("Aggregate stats over (batches × ranks)")
        print("=" * 120)
        print(f"  full.term_loss                 = {mean[0]:.6g} ± {std[0]:.6g}")
        print(f"  split.term_loss                = {mean[1]:.6g} ± {std[1]:.6g}   (ratio={mean[11]:.4f} ± {std[11]:.4f})")
        print(f"  full.sample_mean_loss          = {mean[2]:.6g} ± {std[2]:.6g}")
        print(f"  split.mean(block_loss)         = {mean[3]:.6g} ± {std[3]:.6g}   (ratio={mean[12]:.4f} ± {std[12]:.4f})")
        print(f"  split.sum(block_loss)          = {mean[4]:.6g} ± {std[4]:.6g}   (ratio={mean[13]:.4f} ± {std[13]:.4f})")
        print(f"  full.unmatched_total           = {mean[5]:.0f} ± {std[5]:.0f}")
        print(f"  split.unmatched_total          = {mean[6]:.0f} ± {std[6]:.0f}   (ratio={mean[14]:.4f} ± {std[14]:.4f})")
        print(f"  full.compute_matching_s        = {mean[7]:.3f} ± {std[7]:.3f}")
        print(f"  split.compute_matching_s       = {mean[8]:.3f} ± {std[8]:.3f}   (ratio={mean[15]:.4f} ± {std[15]:.4f})")
        print(f"  full.total_call_s              = {mean[9]:.3f} ± {std[9]:.3f}")
        print(f"  split.total_call_s             = {mean[10]:.3f} ± {std[10]:.3f}")
        print(
            "  full.cross_block.input1_total  = "
            f"{i1_ratio*100.0:.2f}%  (cross={i1_cross:.0f} / total={i1_total:.0f})"
        )
        print(
            "  full.cross_block.input1_match  = "
            f"{i1_m_ratio*100.0:.2f}%  (cross={cb_sum[1]:.0f} / total={cb_sum[0]:.0f})"
        )
        print(
            "  full.cross_block.input1_unm    = "
            f"{i1_u_ratio*100.0:.2f}%  (cross={cb_sum[3]:.0f} / total={cb_sum[2]:.0f})"
        )
        if TOPO_INCLUDE_INPUT2_UNMATCHED:
            print(
                "  full.cross_block.input2_total  = "
                f"{i2_ratio*100.0:.2f}%  (cross={i2_cross:.0f} / total={i2_total:.0f})"
            )
            print(
                "  full.cross_block.input2_match  = "
                f"{i2_m_ratio*100.0:.2f}%  (cross={cb_sum[5]:.0f} / total={cb_sum[4]:.0f})"
            )
        print("=" * 120)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
