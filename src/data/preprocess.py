#!/usr/bin/env python3
"""
预处理数据到指定尺寸

支持:
- raw (tif) -> npy: 从原始 tif 文件生成
- npy -> npy: 从已有 npy 文件 resize

输出目录结构:
  npy_256/
    images/     # 256³ float32, shape (1, D, H, W)
    labels/     # 256³ uint8, shape (1, D, H, W)
    train.csv

优化:
- 多进程并行 (默认 CPU 核数)
- OMP_NUM_THREADS=1 避免 scipy zoom 内部多线程争用
- maxtasksperchild=20 防止内存泄漏
"""

import os
import argparse
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
from tqdm import tqdm

# 必须在 import scipy 之前设置
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from scipy.ndimage import zoom
import tifffile


def get_effective_cpu_count() -> int:
    """获取实际可用 CPU 核心数 (考虑 cgroup 限制)"""
    import os

    # 尝试读取 cgroup v2 限制
    try:
        with open('/sys/fs/cgroup/cpu.max', 'r') as f:
            line = f.read().strip()
            if line != 'max':
                quota, period = line.split()
                if quota != 'max':
                    return max(1, int(int(quota) / int(period)))
    except:
        pass

    # 尝试读取 cgroup v1 限制
    try:
        with open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', 'r') as f:
            quota = int(f.read().strip())
        with open('/sys/fs/cgroup/cpu/cpu.cfs_period_us', 'r') as f:
            period = int(f.read().strip())
        if quota > 0:
            return max(1, quota // period)
    except:
        pass

    # 回退到 os.sched_getaffinity 或 cpu_count
    try:
        return len(os.sched_getaffinity(0))
    except:
        import multiprocessing
        return multiprocessing.cpu_count()


def worker_init():
    """每个 worker 进程初始化时设置线程数"""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'


def resize_volume(vol: np.ndarray, target_size: tuple, order: int = 1) -> np.ndarray:
    """
    Resize 3D volume to target size

    Args:
        vol: 输入 3D 数组
        target_size: 目标尺寸 (D, H, W)
        order: 插值阶数 (0=nearest, 1=trilinear)

    Returns:
        resize 后的数组
    """
    if vol.shape == target_size:
        return vol

    zoom_factors = tuple(t / s for t, s in zip(target_size, vol.shape))
    return zoom(vol, zoom_factors, order=order)


def process_single(args: tuple) -> tuple:
    """
    处理单个样本

    支持两种输入格式:
    - tif: 原始 uint8 [0, 255]，需要归一化
    - npy: 已处理的 float32 [0, 1]

    Returns:
        (vol_id, success, message)
    """
    vol_id, img_path, lbl_path, out_img, out_lbl, target_size = args

    try:
        img_path = Path(img_path)

        # 读取数据 (支持 tif 和 npy)
        if img_path.suffix == '.tif':
            image = tifffile.imread(img_path).astype(np.float32) / 255.0
            label = tifffile.imread(lbl_path).astype(np.uint8)
        else:
            image = np.load(img_path)
            label = np.load(lbl_path)
            # 去掉 channel 维度
            if image.ndim == 4:
                image = image[0]
            if label.ndim == 4:
                label = label[0]

        orig_shape = image.shape

        # Resize
        if image.shape != target_size:
            image = resize_volume(image, target_size, order=1)  # trilinear
            label = resize_volume(label.astype(np.float32), target_size, order=0)  # nearest
            label = label.astype(np.uint8)

        # 添加 channel 维度: (D, H, W) -> (1, D, H, W)
        # 使用 float16 存储 (GPU 计算也是 float16，无精度损失)
        image = image[np.newaxis, ...].astype(np.float16)
        label = label[np.newaxis, ...].astype(np.uint8)

        # 保存
        np.save(out_img, image)
        np.save(out_lbl, label)

        return (vol_id, True, f"{orig_shape} -> {target_size}")

    except Exception as e:
        return (vol_id, False, str(e))


def main():
    parser = argparse.ArgumentParser(
        description="预处理数据到指定尺寸 (支持 tif/npy 输入)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 从 raw tif 生成 256³
  python -m data.preprocess --size 256 --data_dir ../data/raw --output_dir ../data/npy_256

  # 从已有 npy 生成 160³
  python -m data.preprocess --size 160 --data_dir ../data/npy_256 --output_dir ../data/npy_160
        """
    )
    parser.add_argument("--data_dir", type=str, default="../data/raw",
                        help="输入目录 (raw 或 npy_xxx)")
    parser.add_argument("--output_dir", type=str, default="../data/npy_256",
                        help="输出目录")
    parser.add_argument("--size", type=int, default=256,
                        help="目标尺寸 (立方体边长)")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="并行进程数 (默认: min(CPU数, 32))")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的文件")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    target_size = (args.size, args.size, args.size)

    # 创建输出目录
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)

    num_workers = args.num_workers or get_effective_cpu_count()

    # 检测输入格式 (raw tif 或 npy)
    if (data_dir / "train_images").exists():
        # raw 格式: data_dir/train_images/*.tif, data_dir/train_labels/*.tif
        input_format = "tif"
        img_dir = data_dir / "train_images"
        lbl_dir = data_dir / "train_labels"
        ext = ".tif"
        csv_path = data_dir / "train.csv"
    elif (data_dir / "images").exists():
        # npy 格式: data_dir/images/*.npy, data_dir/labels/*.npy
        input_format = "npy"
        img_dir = data_dir / "images"
        lbl_dir = data_dir / "labels"
        ext = ".npy"
        # CSV 可能在 data_dir 或 raw 目录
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

        if out_img.exists() and out_lbl.exists() and not args.overwrite:
            skipped += 1
            continue

        tasks.append((
            vol_id,
            str(img_path), str(lbl_path),
            str(out_img), str(out_lbl),
            target_size
        ))

    # 打印配置
    print("=" * 60)
    print(f"Preprocess to {args.size}³")
    print("=" * 60)
    print(f"Input:   {data_dir} ({input_format})")
    print(f"Output:  {output_dir}")
    print(f"Samples: {len(df)} total, {len(tasks)} to process")
    print(f"         {skipped} skipped (exist), {missing} missing")
    print(f"Workers: {num_workers}")
    print("=" * 60)

    if not tasks:
        print("Nothing to do!")
        return

    # 多进程处理
    success = 0
    failed = 0

    with mp.Pool(processes=num_workers, initializer=worker_init, maxtasksperchild=20) as pool:
        results = pool.imap_unordered(process_single, tasks, chunksize=1)

        for vol_id, ok, msg in tqdm(results, total=len(tasks), desc="Processing"):
            if ok:
                success += 1
            else:
                failed += 1
                tqdm.write(f"FAILED {vol_id}: {msg}")

    print("=" * 60)
    print(f"Done! Success: {success}, Failed: {failed}")
    print(f"Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
