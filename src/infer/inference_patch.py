#!/usr/bin/env python3
"""
Kaggle Inference - Patch-Level Parallelism (No TTA)

- 160³ patches (configured as 192), stride=96
- Gaussian weighting
- No TTA (Single pass)
- Patch-Level Dual GPU Load Balancing:
  Both GPUs work on the SAME volume simultaneously by consuming
  batches from a shared queue.
"""

import os
import sys
import time
import zipfile
import queue
from pathlib import Path
from threading import Thread, Lock
from typing import List, Tuple

import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure
from skimage.morphology import remove_small_objects as skimage_remove_small
from tqdm import tqdm
import tifffile
from monai.networks.nets import SegResNetDS

# ==================== Configuration ====================
USE_KAGGLE = True
USE_TRAIN_FOR_TEST = False
TRAIN_TEST_LIMIT = 50

# Inference
PATCH_SIZE = 192
STRIDE = 96
BATCH_SIZE = 4  # Per GPU batch size
USE_DUAL_GPU = True

# TTA (DISABLED)
TTA_ENABLED = False

# Postprocess: clear3 -> hyst(0.90/0.50) -> z_close(1) -> rm(100)
# 严格对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py (Score=0.5607)
CLEAR_BOUNDARY_WIDTH = 3
HYSTERESIS_HIGH = 0.90
HYSTERESIS_LOW = 0.50
Z_CLOSE_RADIUS = 1
RM_SMALL_MIN_SIZE = 100

# Paths
CHECKPOINT = "/kaggle/input/segresnetds-patch/pytorch/default/6/epoch_180_dice_0.5895.ckpt"

# Setup paths
if USE_KAGGLE:
    DATA_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")
    OUTPUT_DIR = Path("/kaggle/working")
    TEST_DIR = DATA_DIR / ("train_images" if USE_TRAIN_FOR_TEST else "test_images")
    os.system("pip install -q monai tifffile")
else:
    # Local debugging paths
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    DATA_DIR = Path("../../data")
    OUTPUT_DIR = Path("../../outputs/inference")
    TEST_DIR = DATA_DIR / "npy_fullres" / "images"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# ======================================================

def get_gaussian_weight(size: int, sigma_scale: float = 0.125) -> np.ndarray:
    """Generate 3D Gaussian weight map."""
    center = size // 2
    sigma = size * sigma_scale
    coords = np.arange(size, dtype=np.float32) - center
    g1d = np.exp(-coords**2 / (2 * sigma**2))
    return np.einsum('i,j,k->ijk', g1d, g1d, g1d).astype(np.float32)

def make_starts(dim: int, patch_size: int, stride: int) -> List[int]:
    """Compute sliding window start positions."""
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, stride))
    if starts[-1] != dim - patch_size:
        starts.append(dim - patch_size)
    return starts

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

def build_model(state_dict: dict, init_filters: int, device: str) -> torch.nn.Module:
    model = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=init_filters,
        dsdepth=3,
    )
    model.load_state_dict(state_dict)
    return model.to(device).eval()

class PatchDistributedEngine:
    """
    Engine that loads one volume and distributes its patches across available GPUs.
    This solves the load balancing issue for single large files.
    """
    def __init__(self, models: List[torch.nn.Module], gaussian: np.ndarray):
        self.models = models
        self.gaussian = gaussian
        self.patch_size = PATCH_SIZE
        self.stride = STRIDE
        self.batch_size = BATCH_SIZE

        # Shared accumulators for the current volume
        self.accum_lock = Lock()
        self.weighted_sum = None
        self.weight_sum = None

    def _worker(self, gpu_id: int, coord_queue: queue.Queue, image: np.ndarray, pbar: tqdm):
        """Worker thread for a specific GPU."""
        model = self.models[gpu_id]
        device = f"cuda:{gpu_id}"
        ps = self.patch_size

        while True:
            try:
                # Get a batch of coordinates
                batch_coords = coord_queue.get(timeout=0.1)
            except queue.Empty:
                break

            # Prepare Batch Data
            # Note: Slicing numpy array is thread-safe for reading
            batch_patches = []
            for (z, y, x) in batch_coords:
                patch = image[z:z+ps, y:y+ps, x:x+ps]
                batch_patches.append(patch)

            # Stack and Move to GPU
            input_tensor = torch.tensor(np.stack(batch_patches)[:, None], dtype=torch.float32, device=device)

            # Inference
            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    logits = model(input_tensor)
                    if isinstance(logits, list):
                        logits = logits[0]
                    probs = torch.softmax(logits, dim=1)[:, 1]

            # Move back to CPU
            probs_np = probs.cpu().numpy()

            # Accumulate Results (Critical Section)
            # We use a lock to prevent race conditions when writing to overlapping regions
            with self.accum_lock:
                for prob, (z, y, x) in zip(probs_np, batch_coords):
                    self.weighted_sum[z:z+ps, y:y+ps, x:x+ps] += prob * self.gaussian
                    self.weight_sum[z:z+ps, y:y+ps, x:x+ps] += self.gaussian

                if pbar:
                    pbar.update(len(batch_coords))

            coord_queue.task_done()

    def process_volume(self, image_path: Path) -> np.ndarray:
        # 1. Load Image
        if image_path.suffix == '.tif':
            image = tifffile.imread(image_path)
        else:
            image = np.load(image_path)
            if isinstance(image, np.lib.npyio.NpzFile):
                image = image[list(image.files)[0]]

        if image.ndim == 4: image = image[0]
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32)

        d, h, w = image.shape

        # 2. Initialize Accumulators
        self.weighted_sum = np.zeros((d, h, w), dtype=np.float32)
        self.weight_sum = np.zeros((d, h, w), dtype=np.float32)

        # 3. Generate Coordinates
        ps = self.patch_size
        starts_z = make_starts(d, ps, self.stride)
        starts_y = make_starts(h, ps, self.stride)
        starts_x = make_starts(w, ps, self.stride)

        all_positions = [
            (z, y, x) for z in starts_z for y in starts_y for x in starts_x
        ]

        # 4. Fill Queue with Batches
        q = queue.Queue()
        for i in range(0, len(all_positions), self.batch_size):
            q.put(all_positions[i : i + self.batch_size])

        # 5. Start Workers
        total_patches = len(all_positions)
        pbar = tqdm(total=total_patches, desc=f"Infer {image_path.stem}", leave=False)

        threads = []
        for gpu_id in range(len(self.models)):
            t = Thread(target=self._worker, args=(gpu_id, q, image, pbar))
            t.start()
            threads.append(t)

        # 6. Wait for completion
        q.join() # Wait for queue to be empty
        for t in threads:
            t.join() # Wait for threads to finish

        pbar.close()

        # 7. Finalize
        prob_map = self.weighted_sum / np.maximum(self.weight_sum, 1e-8)

        # Cleanup large arrays to free RAM
        self.weighted_sum = None
        self.weight_sum = None

        return prob_map

def main():
    start_time = time.time()

    print("=" * 50)
    print("Patch-Level Distributed Inference")
    print("=" * 50)
    print(f"Patch: {PATCH_SIZE}, Stride: {STRIDE}, Batch: {BATCH_SIZE}")
    print(f"TTA: DISABLED (Single Pass)")
    print(f"Dual GPU: {USE_DUAL_GPU} (Simultaneous Patch Processing)")
    print(f"Postprocess: clear3 -> hyst({HYSTERESIS_HIGH}/{HYSTERESIS_LOW}) -> z_close({Z_CLOSE_RADIUS}) -> rm({RM_SMALL_MIN_SIZE})")
    print("(对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py, Score=0.5607)")
    print("=" * 50)

    # Gaussian weight
    gaussian = get_gaussian_weight(PATCH_SIZE)

    # Load checkpoint
    print(f"Loading: {Path(CHECKPOINT).name}")
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state_dict = {k.replace('model.', ''): v for k, v in ckpt['state_dict'].items() if k.startswith('model.')}

    init_filters = ckpt.get('hyper_parameters', {}).get('init_filters')
    if init_filters is None:
        w = state_dict.get("encoder.conv_init.weight")
        init_filters = w.shape[0] if w is not None else 32

    # Build models
    n_gpus = torch.cuda.device_count()
    models = []

    # Model 0
    models.append(build_model(state_dict, init_filters, "cuda:0"))

    # Model 1 (if available)
    if USE_DUAL_GPU and n_gpus >= 2:
        models.append(build_model(state_dict, init_filters, "cuda:1"))
        print("  Running on 2 GPUs.")
    else:
        print("  Running on 1 GPU.")

    # Initialize Engine
    engine = PatchDistributedEngine(models, gaussian)

    # Scan files
    test_files = sorted(
        list(TEST_DIR.glob("*.tif")) +
        list(TEST_DIR.glob("*.npy")) +
        list(TEST_DIR.glob("*.npz"))
    )
    print(f"Found {len(test_files)} files")

    if USE_TRAIN_FOR_TEST and len(test_files) > TRAIN_TEST_LIMIT:
        test_files = test_files[:TRAIN_TEST_LIMIT]

    # Main Inference Loop
    filenames = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nStarting Inference...")
    for path in tqdm(test_files, desc="Files"):
        # Process Volume (Distributed across GPUs)
        prob_map = engine.process_volume(path)

        # 完整后处理流程 (对齐 evaluate_clear3_hyst90_50_zclose1_rm100.py)
        pred = postprocess_pipeline(prob_map)

        # Save
        out_path = OUTPUT_DIR / f"{path.stem}.tif"
        tifffile.imwrite(str(out_path), pred)
        filenames.append(out_path.name)

        # Explicit GC
        del prob_map
        del pred
        torch.cuda.empty_cache()

    # Zip
    print("\nZipping submission...")
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name in filenames:
            path = OUTPUT_DIR / name
            zf.write(path, name)
            if USE_KAGGLE:
                path.unlink()

    elapsed = time.time() - start_time
    print("=" * 50)
    print(f"Submission: {zip_path}")
    print(f"Time: {elapsed:.1f}s")
    print("=" * 50)

if __name__ == "__main__":
    main()
