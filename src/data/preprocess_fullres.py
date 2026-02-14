#!/usr/bin/env python3
"""
预处理数据到全分辨率 NPY 格式 (不降采样)

功能:
1. raw TIF → NPY (保持原始分辨率 320³)
2. 预计算 class_locations 用于前景过采样

输出目录结构:
  npy_fullres/
    images/         # float16, shape (1, D, H, W)
    labels/         # uint8, shape (1, D, H, W)
    train.csv
    class_locations.pkl  # {vol_id: {'foreground': coords, 'annotated': coords}}
"""

# ==================== 硬编码配置 ====================
DATA_DIR = "../../data/raw"
OUTPUT_DIR = "../../data/npy_fullres"
IGNORE_LABEL = 2
MAX_SAMPLES_PER_CLASS = 10000  # 每个类别最多采样的体素数
OVERWRITE = False
# ====================================================

import os
import time
import pickle
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
from tqdm import tqdm
import tifffile


def get_effective_cpu_count() -> int:
    """获取实际可用 CPU 核心数 (考虑 cgroup 限制)"""
    try:
        with open('/sys/fs/cgroup/cpu.max', 'r') as f:
            line = f.read().strip()
            if line != 'max':
                quota, period = line.split()
                if quota != 'max':
                    return max(1, int(int(quota) / int(period)))
    except:
        pass

    try:
        with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', 'r') as f:
            quota = int(f.read().strip())
        with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us', 'r') as f:
            period = int(f.read().strip())
        if quota > 0:
            return max(1, quota // period)
    except:
        pass

    try:
        return len(os.sched_getaffinity(0))
    except:
        return mp.cpu_count()


def sample_locations(coords: np.ndarray, max_samples: int, seed: int = 42) -> np.ndarray:
    """从坐标中随机采样，最多 max_samples 个"""
    if len(coords) <= max_samples:
        return coords
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(coords), max_samples, replace=False)
    return coords[idx]


def compute_class_locations(label: np.ndarray, ignore_label: int = 2,
                            max_samples: int = 10000) -> dict:
    """
    计算前景和已标注区域的体素坐标

    Returns:
        {
            'shape': tuple (D, H, W),         # volume 形状
            'foreground': np.ndarray (N, 3),  # label=1 的坐标
            'annotated': np.ndarray (M, 3),   # label!=ignore 的坐标
        }
    """
    # 前景位置 (label=1)
    fg_coords = np.argwhere(label == 1)
    fg_coords = sample_locations(fg_coords, max_samples)

    # 已标注区域位置 (label=0 或 label=1，排除 ignore)
    annotated_coords = np.argwhere(label != ignore_label)
    annotated_coords = sample_locations(annotated_coords, max_samples)

    return {
        'shape': label.shape,  # 保存 volume 形状
        'foreground': fg_coords,
        'annotated': annotated_coords,
    }


def process_single(args: tuple) -> tuple:
    """
    处理单个样本

    Returns:
        (vol_id, success, message, time_elapsed, class_locs)
    """
    vol_id, img_path, lbl_path, out_img, out_lbl, max_samples = args

    t0 = time.perf_counter()

    try:
        # 读取数据
        image = tifffile.imread(img_path)  # (D, H, W), uint8
        label = tifffile.imread(lbl_path)  # (D, H, W), uint8

        orig_shape = image.shape

        # 归一化图像到 [0, 1]
        image = (image / 255.0).astype(np.float16)
        label = label.astype(np.uint8)

        # 计算 class_locations
        class_locs = compute_class_locations(label, IGNORE_LABEL, max_samples)

        # 添加 channel 维度: (D, H, W) -> (1, D, H, W)
        image = image[np.newaxis, ...]
        label = label[np.newaxis, ...]

        # 保存
        np.save(out_img, image)
        np.save(out_lbl, label)

        t_total = time.perf_counter() - t0

        fg_count = len(class_locs['foreground'])
        ann_count = len(class_locs['annotated'])
        msg = f"{orig_shape} | fg={fg_count}, annotated={ann_count}"

        return (vol_id, True, msg, t_total, class_locs)

    except Exception as e:
        t_total = time.perf_counter() - t0
        return (vol_id, False, str(e), t_total, None)


def main():
    data_dir = Path(DATA_DIR)
    output_dir = Path(OUTPUT_DIR)

    # 创建输出目录
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)

    num_workers = get_effective_cpu_count()

    # 检测输入
    img_dir = data_dir / "train_images"
    lbl_dir = data_dir / "train_labels"  # 注意：不是 train_masks
    csv_path = data_dir / "train.csv"

    if not img_dir.exists():
        raise FileNotFoundError(f"train_images not found: {img_dir}")
    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # 复制 CSV 到输出目录
    df.to_csv(output_dir / "train.csv", index=False)

    # 准备任务
    tasks = []
    skipped = 0
    missing = 0

    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = img_dir / f"{vol_id}.tif"
        lbl_path = lbl_dir / f"{vol_id}.tif"

        out_img = output_dir / "images" / f"{vol_id}.npy"
        out_lbl = output_dir / "labels" / f"{vol_id}.npy"

        if not img_path.exists() or not lbl_path.exists():
            missing += 1
            continue

        if out_img.exists() and out_lbl.exists() and not OVERWRITE:
            skipped += 1
            continue

        tasks.append((
            vol_id,
            str(img_path), str(lbl_path),
            str(out_img), str(out_lbl),
            MAX_SAMPLES_PER_CLASS
        ))

    # 打印配置
    print("=" * 70)
    print("Preprocess to Full Resolution NPY")
    print("=" * 70)
    print(f"Input:      {data_dir}")
    print(f"Output:     {output_dir}")
    print(f"Samples:    {len(df)} total, {len(tasks)} to process")
    print(f"            {skipped} skipped (exist), {missing} missing")
    print(f"Workers:    {num_workers}")
    print(f"Max samples per class: {MAX_SAMPLES_PER_CLASS}")
    print("=" * 70)

    if not tasks:
        print("Nothing to do!")
        # 但仍需要生成 class_locations
        if not (output_dir / "class_locations.pkl").exists():
            print("\nGenerating class_locations from existing files...")
            all_class_locations = {}

            for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing class_locations"):
                vol_id = row["id"]
                lbl_path = output_dir / "labels" / f"{vol_id}.npy"

                if lbl_path.exists():
                    label = np.load(lbl_path)
                    if label.ndim == 4:
                        label = label[0]
                    class_locs = compute_class_locations(label, IGNORE_LABEL, MAX_SAMPLES_PER_CLASS)
                    all_class_locations[str(vol_id)] = class_locs

            with open(output_dir / "class_locations.pkl", 'wb') as f:
                pickle.dump(all_class_locations, f)

            print(f"Saved class_locations.pkl with {len(all_class_locations)} volumes")
        return

    # 收集 class_locations
    all_class_locations = {}

    # 加载已有的 class_locations (如果存在)
    class_loc_path = output_dir / "class_locations.pkl"
    if class_loc_path.exists():
        with open(class_loc_path, 'rb') as f:
            all_class_locations = pickle.load(f)
        print(f"Loaded {len(all_class_locations)} existing class_locations")

    # 多进程处理
    success = 0
    failed = 0
    total_time = 0

    t_start = time.perf_counter()

    # 多进程并行处理
    with mp.Pool(processes=num_workers) as pool:
        for vol_id, ok, msg, elapsed, class_locs in tqdm(
            pool.imap_unordered(process_single, tasks),
            total=len(tasks),
            desc="Processing",
        ):
            if ok:
                success += 1
                total_time += elapsed
                all_class_locations[str(vol_id)] = class_locs
                tqdm.write(f"  {vol_id}: {msg}")
            else:
                failed += 1
                tqdm.write(f"FAILED {vol_id}: {msg}")

    wall_time = time.perf_counter() - t_start

    # 保存 class_locations
    with open(class_loc_path, 'wb') as f:
        pickle.dump(all_class_locations, f)

    # 统计 class_locations
    total_fg = sum(len(v['foreground']) for v in all_class_locations.values())
    total_ann = sum(len(v['annotated']) for v in all_class_locations.values())

    # 打印结果
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Total samples:     {success}")
    print(f"  Failed:            {failed}")
    print(f"  Wall time:         {wall_time:.1f}s ({wall_time/60:.1f}min)")
    print(f"  Avg per sample:    {total_time/max(1,success):.2f}s")
    print("-" * 70)
    print(f"  class_locations:   {len(all_class_locations)} volumes")
    print(f"  Total foreground:  {total_fg:,} samples")
    print(f"  Total annotated:   {total_ann:,} samples")
    print("=" * 70)
    print(f"Output: {output_dir}")
    print(f"  - images/*.npy")
    print(f"  - labels/*.npy")
    print(f"  - class_locations.pkl")


if __name__ == "__main__":
    main()
