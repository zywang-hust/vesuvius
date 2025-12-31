#!/usr/bin/env python3
"""
预处理数据到指定尺寸

- 图像：anti-aliased resize（skimage 默认 sigma）
- 标签：Block Average + 阈值 0.3（保持连通性，避免断裂）

输出目录结构:
  npy_160/
    images/     # 160³ float16, shape (1, D, H, W)
    labels/     # 160³ uint8, shape (1, D, H, W)
    train.csv
"""

# ==================== 硬编码配置 ====================
DATA_DIR = "../data/raw"
OUTPUT_DIR = "../data/npy_160_nearest"
TARGET_SIZE = 160
LABEL_METHOD = "nearest"  # "nearest" or "block_avg"
LABEL_THRESHOLD = 0.3  # Block Average 阈值（仅block_avg模式使用）
OVERWRITE = True  # 重新生成
# ====================================================

import os
import time
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
from tqdm import tqdm

# 必须在 import scipy/skimage 之前设置，避免多线程争用
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from skimage.transform import resize
from skimage.measure import block_reduce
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


def worker_init():
    """每个 worker 进程初始化时设置线程数"""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'


def downsample_image(vol: np.ndarray, target_size: int) -> np.ndarray:
    """
    图像下采样：cubic spline (order=3)

    nnUNet标准做法，保留边缘细节
    """
    from scipy.ndimage import zoom
    scale = target_size / vol.shape[0]
    return zoom(vol, scale, order=3).astype(np.float32)


def downsample_label(label: np.ndarray, target_size: int, method: str = LABEL_METHOD, threshold: float = LABEL_THRESHOLD) -> np.ndarray:
    """
    标签下采样

    method="nearest": 直接nearest插值（标准做法）
    method="block_avg": Block Average + 阈值（保持连通性）
    """
    if method == "nearest":
        # Nearest插值（标准做法）
        return resize(
            label,
            (target_size, target_size, target_size),
            order=0,  # nearest
            anti_aliasing=False,
            preserve_range=True,
        ).astype(np.uint8)

    # Block Average + 阈值
    orig_size = label.shape[0]

    fg_mask = (label == 1).astype(np.float32)
    ig_mask = (label == 2).astype(np.float32)

    if orig_size % target_size == 0:
        scale = orig_size // target_size
        fg_soft = block_reduce(fg_mask, (scale, scale, scale), np.mean)
        ig_soft = block_reduce(ig_mask, (scale, scale, scale), np.mean)
    else:
        fg_soft = resize(fg_mask, (target_size,)*3, order=1, anti_aliasing=True, preserve_range=True)
        ig_soft = resize(ig_mask, (target_size,)*3, order=1, anti_aliasing=True, preserve_range=True)

    fg_down = (fg_soft > threshold).astype(np.uint8)
    ig_down = (ig_soft > threshold).astype(np.uint8)

    label_down = np.zeros_like(fg_down, dtype=np.uint8)
    label_down[fg_down == 1] = 1
    label_down[ig_down == 1] = 2

    return label_down


def process_single(args: tuple) -> tuple:
    """
    处理单个样本

    Returns:
        (vol_id, success, message, time_elapsed)
    """
    vol_id, img_path, lbl_path, out_img, out_lbl, target_size = args

    t0 = time.perf_counter()

    try:
        img_path = Path(img_path)

        # 读取数据
        t_read = time.perf_counter()
        if img_path.suffix == '.tif':
            image = tifffile.imread(img_path).astype(np.float32) / 255.0
            label = tifffile.imread(lbl_path).astype(np.uint8)
        else:
            image = np.load(img_path)
            label = np.load(lbl_path)
            if image.ndim == 4:
                image = image[0]
            if label.ndim == 4:
                label = label[0]
        t_read = time.perf_counter() - t_read

        orig_shape = image.shape

        # 下采样
        t_resize = time.perf_counter()
        image = downsample_image(image, target_size)
        label = downsample_label(label, target_size)
        t_resize = time.perf_counter() - t_resize

        # 添加 channel 维度: (D, H, W) -> (1, D, H, W)
        image = image[np.newaxis, ...].astype(np.float16)
        label = label[np.newaxis, ...].astype(np.uint8)

        # 保存
        t_save = time.perf_counter()
        np.save(out_img, image)
        np.save(out_lbl, label)
        t_save = time.perf_counter() - t_save

        t_total = time.perf_counter() - t0

        msg = f"{orig_shape[0]}³→{target_size}³ | read:{t_read:.2f}s resize:{t_resize:.2f}s save:{t_save:.2f}s"
        return (vol_id, True, msg, t_total)

    except Exception as e:
        t_total = time.perf_counter() - t0
        return (vol_id, False, str(e), t_total)


def main():
    data_dir = Path(DATA_DIR)
    output_dir = Path(OUTPUT_DIR)
    target_size = TARGET_SIZE

    # 创建输出目录
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)

    num_workers = get_effective_cpu_count()

    # 检测输入格式
    if (data_dir / "train_images").exists():
        input_format = "tif"
        img_dir = data_dir / "train_images"
        lbl_dir = data_dir / "train_labels"
        ext = ".tif"
        csv_path = data_dir / "train.csv"
    elif (data_dir / "images").exists():
        input_format = "npy"
        img_dir = data_dir / "images"
        lbl_dir = data_dir / "labels"
        ext = ".npy"
        csv_path = data_dir / "train.csv"
        if not csv_path.exists():
            csv_path = data_dir.parent / "raw" / "train.csv"
    else:
        raise FileNotFoundError(
            f"无法识别输入格式: {data_dir}\n"
            "期望 raw 格式 (train_images/, train_labels/) 或 npy 格式 (images/, labels/)"
        )

    if not csv_path.exists():
        raise FileNotFoundError(f"train.csv 未找到: {csv_path}")

    df = pd.read_csv(csv_path)

    # 复制 CSV 到输出目录
    df.to_csv(output_dir / "train.csv", index=False)

    # 准备任务
    tasks = []
    skipped = 0
    missing = 0

    for _, row in df.iterrows():
        vol_id = row["id"]
        img_path = img_dir / f"{vol_id}{ext}"
        lbl_path = lbl_dir / f"{vol_id}{ext}"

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
            target_size
        ))

    # 打印配置
    print("=" * 70)
    print(f"Preprocess to {target_size}³")
    print("=" * 70)
    print(f"Input:      {data_dir} ({input_format})")
    print(f"Output:     {output_dir}")
    print(f"Samples:    {len(df)} total, {len(tasks)} to process")
    print(f"            {skipped} skipped (exist), {missing} missing")
    print(f"Workers:    {num_workers}")
    print(f"Image:      cubic spline (order=3)")
    print(f"Label:      {LABEL_METHOD}" + (f" (threshold={LABEL_THRESHOLD})" if LABEL_METHOD == "block_avg" else ""))
    print("=" * 70)

    if not tasks:
        print("Nothing to do!")
        return

    # Profiling 统计
    times_by_size = {}  # {orig_size: [time1, time2, ...]}

    # 多进程处理
    success = 0
    failed = 0
    total_time = 0

    t_start = time.perf_counter()

    with mp.Pool(processes=num_workers, initializer=worker_init, maxtasksperchild=20) as pool:
        results = pool.imap_unordered(process_single, tasks, chunksize=1)

        for vol_id, ok, msg, elapsed in tqdm(results, total=len(tasks), desc="Processing"):
            if ok:
                success += 1
                total_time += elapsed
                # 解析原始尺寸
                orig_size = int(msg.split("³")[0])
                if orig_size not in times_by_size:
                    times_by_size[orig_size] = []
                times_by_size[orig_size].append(elapsed)
            else:
                failed += 1
                tqdm.write(f"FAILED {vol_id}: {msg}")

    wall_time = time.perf_counter() - t_start

    # 打印结果
    print("\n" + "=" * 70)
    print("Profiling Summary")
    print("=" * 70)

    for orig_size in sorted(times_by_size.keys()):
        times = times_by_size[orig_size]
        avg_time = np.mean(times)
        print(f"  {orig_size}³ → {target_size}³: {len(times):4d} samples, avg {avg_time:.2f}s/sample")

    print("-" * 70)
    print(f"  Total samples:     {success}")
    print(f"  Failed:            {failed}")
    print(f"  Wall time:         {wall_time:.1f}s ({wall_time/60:.1f}min)")
    print(f"  Throughput:        {success/wall_time:.2f} samples/s")
    print(f"  Avg per sample:    {total_time/success:.2f}s (CPU time)")
    print(f"  Parallelism:       {total_time/wall_time:.1f}x")
    print("=" * 70)
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
