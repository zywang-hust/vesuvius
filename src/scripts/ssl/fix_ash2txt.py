#!/usr/bin/env python3
"""
ash2txt 后处理脚本

1. 清理 prepare_ash2txt.py 创建的软连接
2. 复制文件并修复缺失文件（处理 _0000 后缀问题）
3. 更新 train.csv
4. 验证
"""

import os
import re
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

# ==================== 配置 ====================
# 数据根目录
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# ash2txt 目录
ASH2TXT_DIR = DATA_DIR / "ash2txt"
ASH2TXT_IMAGES = ASH2TXT_DIR / "imagesTr"
ASH2TXT_LABELS = ASH2TXT_DIR / "labelsTr"

# 目标目录
RAW_DIR = DATA_DIR / "raw"
RAW_IMAGES = RAW_DIR / "train_images"
RAW_LABELS = RAW_DIR / "train_labels"
RAW_CSV = RAW_DIR / "train.csv"
RAW_CSV_BACKUP = RAW_DIR / "train_kaggle_only.csv"

# ID 分配
ASH2TXT_ID_START = 2_000_000_001

# 并行线程数
NUM_WORKERS = 16
# =============================================


def parse_ash2txt_name(filename: str) -> dict:
    """解析 ash2txt 文件名，支持带或不带 _0000 后缀"""
    match = re.match(r's(\d+)_z(\d+)_y(\d+)_x(\d+)(?:_0000)?\.tif', filename)
    if match:
        return {
            'scroll': int(match.group(1)),
            'z': int(match.group(2)),
            'y': int(match.group(3)),
            'x': int(match.group(4)),
        }
    return None


def get_base_name(filename: str) -> str:
    """获取不带 _0000 的基础名"""
    return re.sub(r'_0000\.tif$', '.tif', filename)


def step1_clean_symlinks():
    """清理 prepare_ash2txt.py 创建的软连接"""
    print("=" * 60)
    print("Step 1: 清理软连接")
    print("=" * 60)

    removed_img = 0
    removed_lbl = 0

    # 清理 train_images 中的软连接
    for f in RAW_IMAGES.iterdir():
        if f.is_symlink():
            f.unlink()
            removed_img += 1

    # 清理 train_labels 中的软连接
    for f in RAW_LABELS.iterdir():
        if f.is_symlink():
            f.unlink()
            removed_lbl += 1

    print(f"  删除 images 软连接: {removed_img}")
    print(f"  删除 labels 软连接: {removed_lbl}")

    # 恢复原始 CSV
    if RAW_CSV_BACKUP.exists():
        shutil.copy(RAW_CSV_BACKUP, RAW_CSV)
        df = pd.read_csv(RAW_CSV)
        print(f"  恢复原始 CSV: {len(df)} 条")


def step2_copy_and_fix():
    """复制文件并修复缺失（处理 _0000 后缀问题）"""
    print("=" * 60)
    print("Step 2: 复制文件")
    print("=" * 60)

    # 清理损坏文件 (.aria2)
    aria2_files = list(ASH2TXT_IMAGES.glob("*.aria2")) + list(ASH2TXT_LABELS.glob("*.aria2"))
    if aria2_files:
        print(f"  清理 .aria2 文件: {len(aria2_files)}")
        for f in aria2_files:
            # 删除 .aria2 和对应的不完整文件
            f.unlink()
            incomplete = f.with_suffix('')
            if incomplete.exists():
                incomplete.unlink()

    # 构建 image 文件索引（按 base_name）
    print("  构建文件索引...")
    img_index = {}  # base_name -> full_path
    for img_file in ASH2TXT_IMAGES.glob("*.tif"):
        base = get_base_name(img_file.name)
        img_index[base] = img_file

    # 扫描所有 label 文件
    label_files = sorted(ASH2TXT_LABELS.glob("*.tif"))
    print(f"  ash2txt labels: {len(label_files)}")
    print(f"  ash2txt images: {len(img_index)}")

    # 准备复制任务
    copy_tasks = []
    new_id = ASH2TXT_ID_START
    skipped = 0

    for lbl_file in label_files:
        coords = parse_ash2txt_name(lbl_file.name)
        if not coords:
            skipped += 1
            continue

        # 找对应的 image（通过 base_name 匹配）
        base_name = get_base_name(lbl_file.name)
        img_file = img_index.get(base_name)

        if not img_file:
            # 尝试带 _0000 的版本
            with_0000 = base_name.replace('.tif', '_0000.tif')
            img_file = img_index.get(with_0000)

        if not img_file:
            skipped += 1
            continue

        copy_tasks.append({
            'id': new_id,
            'scroll_id': coords['scroll'],
            'img_src': img_file,
            'lbl_src': lbl_file,
        })
        new_id += 1

    print(f"  有效样本: {len(copy_tasks)}, 跳过: {skipped}")

    # 多线程复制
    def copy_one(task):
        dst_img = RAW_IMAGES / f"{task['id']}.tif"
        dst_lbl = RAW_LABELS / f"{task['id']}.tif"
        shutil.copy2(task['img_src'], dst_img)
        shutil.copy2(task['lbl_src'], dst_lbl)
        return task['id'], task['scroll_id']

    print(f"  复制中 ({NUM_WORKERS} 线程)...")
    records = []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(copy_one, t): t for t in copy_tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="  复制"):
            vol_id, scroll_id = future.result()
            records.append({'id': vol_id, 'scroll_id': scroll_id})

    return records


def step3_update_csv(new_records):
    """更新 train.csv"""
    print("=" * 60)
    print("Step 3: 更新 train.csv")
    print("=" * 60)

    # 读取原始 Kaggle CSV
    if RAW_CSV_BACKUP.exists():
        kaggle_df = pd.read_csv(RAW_CSV_BACKUP)
    else:
        kaggle_df = pd.read_csv(RAW_CSV)

    print(f"  Kaggle 样本: {len(kaggle_df)}")
    print(f"  ash2txt 样本: {len(new_records)}")

    # 合并
    new_df = pd.DataFrame(new_records)
    merged_df = pd.concat([kaggle_df, new_df], ignore_index=True)
    merged_df.to_csv(RAW_CSV, index=False)
    print(f"  合并后总数: {len(merged_df)}")


def step4_verify():
    """验证"""
    print("=" * 60)
    print("Step 4: 验证")
    print("=" * 60)

    df = pd.read_csv(RAW_CSV)
    print(f"  CSV 记录: {len(df)}")

    # 统计
    kaggle_count = len(df[df['id'] < ASH2TXT_ID_START])
    ash_count = len(df[df['id'] >= ASH2TXT_ID_START])
    print(f"  - Kaggle: {kaggle_count}")
    print(f"  - ash2txt: {ash_count}")

    # 检查文件存在
    missing_img = 0
    missing_lbl = 0

    for vol_id in tqdm(df['id'], desc="  验证文件"):
        if not (RAW_IMAGES / f"{vol_id}.tif").exists():
            missing_img += 1
        if not (RAW_LABELS / f"{vol_id}.tif").exists():
            missing_lbl += 1

    if missing_img == 0 and missing_lbl == 0:
        print("  ✓ 全部验证通过!")
    else:
        print(f"  ✗ 缺失 images: {missing_img}")
        print(f"  ✗ 缺失 labels: {missing_lbl}")

    # 统计 scroll_id 分布
    print("\n  scroll_id 分布:")
    for sid, count in df['scroll_id'].value_counts().sort_index().items():
        print(f"    {sid}: {count}")


if __name__ == "__main__":
    print(f"DATA_DIR: {DATA_DIR}")
    print()

    step1_clean_symlinks()
    records = step2_copy_and_fix()
    step3_update_csv(records)
    step4_verify()

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
