#!/usr/bin/env python3
"""
Kaggle Inference - Volume-wise Patch Parallelism (No TTA) + 5-Fold Ensemble (incremental save)

You asked:
- Back to original volume-wise flow (NO global task queue)
- Remove topology split
- Keep dual-GPU patch queue within each volume
- 5-fold ensemble
- Incremental save (per-volume prob_sum on disk, updated fold by fold; only ONE sum file per volume)
- Use EXACT configs you provided (do not change)

Pipeline:
1) For each fold:
   - load model once onto GPU0 and GPU1
   - for each volume:
       - run patch inference with 2-GPU shared queue
       - produce prob_map (normalized by gaussian weight_sum)
       - prob_sum_memmap[volume] += prob_map
2) After all folds:
   - for each volume:
       - prob_mean = prob_sum / 5
       - postprocess: clear3 -> hyst(0.90/0.50) -> z_close(1) -> rm(100)
       - save tif
   - zip submission

Disk:
- Only prob_sum memmap per volume (float16) (NOT 5x; only 1x)
"""

import os
import time
import zipfile
import queue
from pathlib import Path
from threading import Thread, Lock
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure
from skimage.morphology import remove_small_objects as skimage_remove_small
from tqdm import tqdm
import tifffile
from monai.networks.nets import SegResNetDS

# ==================== Fixed Config (DO NOT CHANGE) ====================
USE_TRAIN_FOR_TEST = False
TRAIN_TEST_LIMIT = 50

PATCH_SIZE = 160
STRIDE = 80
BATCH_SIZE = 8

USE_AMP = True
AMP_DTYPE = torch.float16
USE_PINNED_MEMORY = True
ENABLE_TF32 = True
CUDNN_BENCHMARK = True

# Postprocess: clear3 -> hyst(0.90/0.50) -> z_close(1) -> rm(100)
# 严格对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py (Score=0.5607)
CLEAR_BOUNDARY_WIDTH = 3
HYSTERESIS_HIGH = 0.90
HYSTERESIS_LOW = 0.50
Z_CLOSE_RADIUS = 1
RM_SMALL_MIN_SIZE = 100
# =======================================================

# 5-fold checkpoints (fixed)
CHECKPOINTS = [
    "/kaggle/input/segresnetds-patch/pytorch/default/11/best_checkpoints/fold0.ckpt",
    "/kaggle/input/segresnetds-patch/pytorch/default/11/best_checkpoints/fold1.ckpt",
    "/kaggle/input/segresnetds-patch/pytorch/default/11/best_checkpoints/fold2.ckpt",
    "/kaggle/input/segresnetds-patch/pytorch/default/11/best_checkpoints/fold3.ckpt",
    "/kaggle/input/segresnetds-patch/pytorch/default/11/best_checkpoints/fold4.ckpt",
]
NUM_FOLDS = 5

# Kaggle paths
os.system("pip install -q monai tifffile")
DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
OUTPUT_DIR = Path("/kaggle/working")
TEST_DIR = DATA_DIR / ("train_images" if USE_TRAIN_FOR_TEST else "test_images")

# Incremental save dir
PROB_SUM_DIR = OUTPUT_DIR / "prob_sum"
PROB_SUM_DIR.mkdir(parents=True, exist_ok=True)
PROB_SUM_DTYPE = np.float16  # sum range [0,5], float16 OK

DELETE_TIFS_AFTER_ZIP = True  # Kaggle style


# ==================== Utilities ====================
def make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts

def get_gaussian_weight(size: int, sigma_scale: float = 0.125) -> np.ndarray:
    center = size // 2
    sigma = size * sigma_scale
    coords = np.arange(size, dtype=np.float32) - center
    g1d = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    return np.einsum("i,j,k->ijk", g1d, g1d, g1d).astype(np.float32)

def clear_boundary(arr: np.ndarray, width: int) -> np.ndarray:
    """清零边界 width 像素 (对概率图)"""
    result = arr.copy()
    result[:width, :, :] = 0
    result[-width:, :, :] = 0
    result[:, :width, :] = 0
    result[:, -width:, :] = 0
    result[:, :, :width] = 0
    result[:, :, -width:] = 0
    return result


def build_anisotropic_struct(z_radius: int, xy_radius: int):
    """构建各向异性结构元素 (完全对齐 Kaggle 脚本)"""
    z, r = z_radius, xy_radius
    if z == 0 and r == 0:
        return None
    # 仅深度 (z_radius=1, xy_radius=0 -> (3,1,1) 结构)
    if z > 0 and r == 0:
        struct = np.zeros((2 * z + 1, 1, 1), dtype=bool)
        struct[:, 0, 0] = True
        return struct
    # 仅平面
    if z == 0 and r > 0:
        size = 2 * r + 1
        struct = np.zeros((1, size, size), dtype=bool)
        cy, cx = r, r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[0, cy + dy, cx + dx] = True
        return struct
    # 3D 结构
    depth, size = 2 * z + 1, 2 * r + 1
    struct = np.zeros((depth, size, size), dtype=bool)
    cz, cy, cx = z, r, r
    for dz in range(-z, z + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[cz + dz, cy + dy, cx + dx] = True
    return struct


def apply_hysteresis(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    """Hysteresis 使用 binary_propagation (对齐 eval 脚本)"""
    strong = prob >= t_high
    weak = prob >= t_low
    if not strong.any():
        return np.zeros_like(prob, dtype=np.uint8)
    struct = generate_binary_structure(3, 3)
    mask = ndimage.binary_propagation(strong, mask=weak, structure=struct)
    return mask.astype(np.uint8)


def apply_z_close(mask: np.ndarray, z_radius: int) -> np.ndarray:
    """Z 方向各向异性闭运算"""
    if z_radius <= 0:
        return mask
    struct = build_anisotropic_struct(z_radius, 0)
    if struct is not None:
        mask = ndimage.binary_closing(mask.astype(bool), structure=struct)
    return mask.astype(np.uint8)


def remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """移除小于 min_size 的连通组件 (对齐 eval 脚本使用 skimage)"""
    return skimage_remove_small(mask.astype(bool), min_size=min_size).astype(np.uint8)


def postprocess_pipeline(prob: np.ndarray) -> np.ndarray:
    """
    完整后处理流程: clear3 -> hyst(0.90/0.50) -> z_close(1) -> rm(100)
    严格对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py
    """
    # 1. 边界清零 (对概率图)
    prob = clear_boundary(prob, CLEAR_BOUNDARY_WIDTH)
    # 2. Hysteresis
    mask = apply_hysteresis(prob, HYSTERESIS_HIGH, HYSTERESIS_LOW)
    # 3. Z 方向闭运算
    mask = apply_z_close(mask, Z_CLOSE_RADIUS)
    # 4. 移除小物体
    mask = remove_small(mask, RM_SMALL_MIN_SIZE)
    return mask

def load_volume(path: Path) -> np.ndarray:
    vol = tifffile.imread(path)
    if vol.ndim == 4:
        vol = vol[0]
    if vol.dtype == np.uint8:
        vol = vol.astype(np.float32) / 255.0
    else:
        vol = vol.astype(np.float32)
    return vol

def get_shape_fast(path: Path) -> Tuple[int,int,int]:
    with tifffile.TiffFile(path) as tf:
        shape = tf.series[0].shape
    if len(shape) == 4:
        shape = shape[1:]
    return (int(shape[0]), int(shape[1]), int(shape[2]))

def prob_sum_path(stem: str) -> Path:
    return PROB_SUM_DIR / f"{stem}.dat"

def open_prob_sum_memmap(stem: str, shape: Tuple[int,int,int], mode: str) -> np.memmap:
    return np.memmap(prob_sum_path(stem), dtype=PROB_SUM_DTYPE, mode=mode, shape=shape)

def load_ckpt_state_and_init_filters(ckpt_path: str) -> Tuple[dict, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    init_filters = ckpt.get("hyper_parameters", {}).get("init_filters")
    if init_filters is None:
        w = state_dict.get("encoder.conv_init.weight")
        init_filters = int(w.shape[0]) if w is not None else 32
    return state_dict, int(init_filters)

def build_model_from_ckpt(ckpt_path: str, device: str) -> torch.nn.Module:
    state_dict, init_filters = load_ckpt_state_and_init_filters(ckpt_path)
    model = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=init_filters,
        dsdepth=3,
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()


# ==================== Patch Engine (per-volume, dual GPU, no global queue) ====================
class PatchDistributedEngine:
    """
    Two GPU worker threads consume patch batches from a shared queue for a single volume.
    Optimization vs original:
    - NO shared accum_lock: each GPU accumulates into its own local weighted_sum
    - weight_sum is computed once (single array) in main thread for this volume
    """
    def __init__(self, models: List[torch.nn.Module], gaussian: np.ndarray):
        self.models = models
        self.gaussian = gaussian
        self.ps = PATCH_SIZE
        self.stride = STRIDE
        self.bs = BATCH_SIZE

    def _worker(
        self,
        gpu_id: int,
        coord_queue: "queue.Queue[List[Tuple[int,int,int]]]",
        image: np.ndarray,
        local_weighted_sum: np.ndarray,
        pbar: Optional[tqdm],
    ):
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        model = self.models[gpu_id]
        ps = self.ps
        bs = self.bs

        cpu_buf = torch.empty((bs, 1, ps, ps, ps), dtype=torch.float32, pin_memory=USE_PINNED_MEMORY)
        cpu_buf_np = cpu_buf.numpy()

        with torch.inference_mode():
            while True:
                try:
                    batch_coords = coord_queue.get(timeout=0.1)
                except queue.Empty:
                    break

                b = len(batch_coords)
                for i, (z, y, x) in enumerate(batch_coords):
                    cpu_buf_np[i, 0] = image[z:z+ps, y:y+ps, x:x+ps]

                inp = cpu_buf[:b].to(device, non_blocking=USE_PINNED_MEMORY)

                if USE_AMP:
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                        logits = model(inp)
                else:
                    logits = model(inp)

                if isinstance(logits, list):
                    logits = logits[0]

                prob = torch.softmax(logits, dim=1)[:, 1]  # (b,ps,ps,ps)
                prob_np = prob.to(torch.float16).cpu().numpy()

                g = self.gaussian
                for i, (z, y, x) in enumerate(batch_coords):
                    local_weighted_sum[z:z+ps, y:y+ps, x:x+ps] += prob_np[i].astype(np.float32) * g

                if pbar is not None:
                    pbar.update(b)

                coord_queue.task_done()

    def process_volume(self, image: np.ndarray, desc: str = "") -> np.ndarray:
        d, h, w = image.shape
        ps = self.ps

        # coords
        starts_z = make_starts(d, ps, self.stride)
        starts_y = make_starts(h, ps, self.stride)
        starts_x = make_starts(w, ps, self.stride)
        all_pos = [(z, y, x) for z in starts_z for y in starts_y for x in starts_x]

        # weight_sum once
        weight_sum = np.zeros((d, h, w), dtype=np.float32)
        g = self.gaussian
        for (z, y, x) in all_pos:
            weight_sum[z:z+ps, y:y+ps, x:x+ps] += g

        # local weighted sums (no lock)
        local_sums = [np.zeros((d, h, w), dtype=np.float32) for _ in range(len(self.models))]

        q: "queue.Queue[List[Tuple[int,int,int]]]" = queue.Queue()
        for i in range(0, len(all_pos), self.bs):
            q.put(all_pos[i:i+self.bs])

        pbar = tqdm(total=len(all_pos), desc=desc, leave=False)

        threads = []
        for gpu_id in range(len(self.models)):
            t = Thread(target=self._worker, args=(gpu_id, q, image, local_sums[gpu_id], pbar))
            t.start()
            threads.append(t)

        q.join()
        for t in threads:
            t.join()
        pbar.close()

        weighted_sum = local_sums[0]
        for i in range(1, len(local_sums)):
            weighted_sum += local_sums[i]

        prob_map = weighted_sum / np.maximum(weight_sum, 1e-8)
        return prob_map


# ==================== Main ====================
def main():
    if torch.cuda.device_count() < 2:
        raise RuntimeError("This script requires 2 GPUs (dual GPU per-volume).")

    if CUDNN_BENCHMARK:
        torch.backends.cudnn.benchmark = True
    if ENABLE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    files = sorted(list(TEST_DIR.glob("*.tif")))
    if USE_TRAIN_FOR_TEST and len(files) > TRAIN_TEST_LIMIT:
        files = files[:TRAIN_TEST_LIMIT]
    if not files:
        raise RuntimeError(f"No tif files found in {TEST_DIR}")

    stems = [p.stem for p in files]
    shapes = [get_shape_fast(p) for p in files]

    print("=" * 70)
    print("Volume-wise DualGPU Patch Inference + 5-Fold Ensemble (incremental prob_sum save)")
    print("=" * 70)
    print(f"USE_TRAIN_FOR_TEST={USE_TRAIN_FOR_TEST}  files={len(files)}  dir={TEST_DIR}")
    print(f"PATCH_SIZE={PATCH_SIZE} STRIDE={STRIDE} BATCH_SIZE={BATCH_SIZE}")
    print(f"AMP={USE_AMP} dtype={AMP_DTYPE} TF32={ENABLE_TF32}")
    print(f"Postprocess: clear3 -> hyst({HYSTERESIS_HIGH}/{HYSTERESIS_LOW}) -> z_close({Z_CLOSE_RADIUS}) -> rm({RM_SMALL_MIN_SIZE})")
    print("(对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py, Score=0.5607)")
    print("=" * 70)

    gaussian = get_gaussian_weight(PATCH_SIZE)

    # init prob_sum files (ONE per volume)
    print("\n[Init] Initializing prob_sum memmaps (one per volume, float16)...")
    for i in tqdm(range(len(files)), desc="Init prob_sum"):
        p = prob_sum_path(stems[i])
        if p.exists():
            p.unlink()
        mm = open_prob_sum_memmap(stems[i], shapes[i], mode="w+")
        mm[:] = 0
        mm.flush()
        del mm

    t0_all = time.time()

    # folds
    for fold_idx, ckpt in enumerate(CHECKPOINTS):
        print(f"\n[Fold {fold_idx+1}/{NUM_FOLDS}] Loading {Path(ckpt).name} on GPU0 & GPU1")
        model0 = build_model_from_ckpt(ckpt, "cuda:0")
        model1 = build_model_from_ckpt(ckpt, "cuda:1")
        engine = PatchDistributedEngine([model0, model1], gaussian)

        for vi, path in enumerate(tqdm(files, desc=f"Fold{fold_idx} volumes")):
            vol = load_volume(path)
            prob = engine.process_volume(vol, desc=f"f{fold_idx}:{path.stem}")

            mm = open_prob_sum_memmap(stems[vi], shapes[vi], mode="r+")
            mm[:] = (mm.astype(np.float32) + prob.astype(np.float32)).astype(PROB_SUM_DTYPE)
            mm.flush()
            del mm

            del prob
            del vol

        del engine
        del model0, model1
        torch.cuda.empty_cache()

    # final: prob_sum/5 -> postprocess -> tif
    print("\n[Final] prob_sum/5 -> clear3 -> hyst(0.90/0.50) -> z_close(1) -> rm(100) -> tif")
    out_names: List[str] = []
    for i, path in enumerate(tqdm(files, desc="Write TIF")):
        mm = open_prob_sum_memmap(stems[i], shapes[i], mode="r")
        prob_mean = (mm.astype(np.float32) / float(NUM_FOLDS))
        del mm

        # 完整后处理流程 (对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py)
        pred = postprocess_pipeline(prob_mean)

        out_path = OUTPUT_DIR / f"{stems[i]}.tif"
        tifffile.imwrite(str(out_path), pred.astype(np.uint8))
        out_names.append(out_path.name)

        del prob_mean
        del pred

    print("\nZipping submission...")
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in out_names:
            fp = OUTPUT_DIR / name
            zf.write(fp, name)
            if DELETE_TIFS_AFTER_ZIP and fp.exists():
                fp.unlink()

    dt = time.time() - t0_all
    print("=" * 70)
    print(f"Submission: {zip_path}")
    print(f"Time: {dt:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()