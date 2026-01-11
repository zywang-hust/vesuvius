#!/usr/bin/env python3
"""
预计算 Medial Surface (中轴面) 用于 Medial Surface Recall Loss

方法：逐 Z 切片做 2D 骨架化，然后聚合
参考：ScrollPrize/villa nnUNet MedialSurfaceTransform
"""

import numpy as np
from pathlib import Path
from skimage.morphology import skeletonize
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

# ==================== 配置 ====================
DATA_DIR = Path("/root/lanyun-tmp/kaggle/data/npy_fullres")
OUTPUT_DIR = DATA_DIR / "medial_surfaces"
NUM_WORKERS = 16
# =============================================


def compute_medial_surface(label: np.ndarray) -> np.ndarray:
    """逐 Z 切片 2D 骨架化，聚合成中轴面"""
    if label.ndim == 4:
        label = label[0]

    foreground = (label == 1)
    medial_surface = np.zeros_like(foreground, dtype=np.uint8)

    for z in range(foreground.shape[0]):
        if foreground[z].any():
            medial_surface[z] = skeletonize(foreground[z])

    return medial_surface


def process_one(label_path: Path) -> str:
    """处理单个样本"""
    vol_id = label_path.stem
    output_path = OUTPUT_DIR / f"{vol_id}.npy"

    if output_path.exists():
        return f"{vol_id}: skipped (exists)"

    label = np.load(label_path)
    medial_surface = compute_medial_surface(label)

    # 保存 (1, D, H, W)
    np.save(output_path, medial_surface[np.newaxis, ...].astype(np.uint8))

    fg = (label[0] if label.ndim == 4 else label) == 1
    ratio = medial_surface.sum() / max(fg.sum(), 1) * 100
    return f"{vol_id}: {ratio:.1f}%"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    label_files = sorted((DATA_DIR / "labels").glob("*.npy"))
    print(f"Found {len(label_files)} labels, using {NUM_WORKERS} workers")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(
            executor.map(process_one, label_files),
            total=len(label_files),
            desc="Computing medial surfaces"
        ))

    for r in results[-5:]:
        print(r)
    print(f"\nDone! Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
