#!/usr/bin/env python3
"""
ash2txt 后处理脚本 v3

1. 彻底清理 raw 目录（删除非原始 Kaggle 文件）
2. 重建 train.csv（从现有 Kaggle 文件扫描）
3. 复制 ash2txt 文件
4. 验证

注意：原始 Kaggle 文件 ID 范围在 100_000_000 以下
"""

import re
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

# ==================== 配置 ====================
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

# 原始 Kaggle 文件 ID 阈值（低于此值的是 Kaggle 原始数据）
KAGGLE_ID_THRESHOLD = 100_000_000

# ash2txt ID 起始
ASH2TXT_ID_START = 2_000_000_001

# 并行线程数
NUM_WORKERS = 16

# scroll_id 映射表（从原始 train.csv 提取，如果不存在则设为 0）
# 这个需要用户确认或从原始数据获取
# =============================================


def parse_ash2txt_name(filename: str) -> dict:
    """解析 ash2txt 文件名"""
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


def step1_clean():
    """彻底清理 raw 目录"""
    print("=" * 60)
    print("Step 1: 彻底清理")
    print("=" * 60)

    # 清理软连接
    removed_symlinks = 0
    removed_garbage = 0

    for f in list(RAW_IMAGES.glob("*.tif")):
        if f.is_symlink():
            f.unlink()
            removed_symlinks += 1
        else:
            # 删除非原始 Kaggle 文件（ID >= 阈值）
            try:
                vol_id = int(f.stem)
                if vol_id >= KAGGLE_ID_THRESHOLD:
                    f.unlink()
                    # 同时删除对应的 label
                    lbl = RAW_LABELS / f.name
                    if lbl.exists():
                        lbl.unlink()
                    removed_garbage += 1
            except ValueError:
                pass

    for f in list(RAW_LABELS.glob("*.tif")):
        if f.is_symlink():
            f.unlink()
            removed_symlinks += 1
        else:
            try:
                vol_id = int(f.stem)
                if vol_id >= KAGGLE_ID_THRESHOLD:
                    f.unlink()
                    removed_garbage += 1
            except ValueError:
                pass

    print(f"  删除软连接: {removed_symlinks}")
    print(f"  删除垃圾文件: {removed_garbage}")

    # 清理 ash2txt 中的 .aria2
    aria2_files = list(ASH2TXT_IMAGES.glob("*.aria2")) + list(ASH2TXT_LABELS.glob("*.aria2"))
    if aria2_files:
        print(f"  清理 .aria2: {len(aria2_files)}")
        for f in aria2_files:
            f.unlink()
            incomplete = f.with_suffix('')
            if incomplete.exists():
                incomplete.unlink()


def step2_scan_kaggle():
    """扫描剩余的 Kaggle 文件"""
    print("=" * 60)
    print("Step 2: 扫描 Kaggle 文件")
    print("=" * 60)

    # 扫描真实文件
    img_files = [f for f in RAW_IMAGES.glob("*.tif") if not f.is_symlink()]
    lbl_files = [f for f in RAW_LABELS.glob("*.tif") if not f.is_symlink()]

    img_ids = {int(f.stem) for f in img_files}
    lbl_ids = {int(f.stem) for f in lbl_files}

    # 只保留同时有 image 和 label 的
    valid_ids = img_ids & lbl_ids
    print(f"  images: {len(img_ids)}")
    print(f"  labels: {len(lbl_ids)}")
    print(f"  有效 (image+label): {len(valid_ids)}")

    # 尝试从现有 CSV 读取 scroll_id 映射
    scroll_map = {}
    if RAW_CSV.exists():
        try:
            old_df = pd.read_csv(RAW_CSV)
            for _, row in old_df.iterrows():
                vid = row['id']
                if vid in valid_ids and vid < KAGGLE_ID_THRESHOLD:
                    scroll_map[vid] = row.get('scroll_id', 0)
        except:
            pass

    print(f"  从旧 CSV 恢复 scroll_id: {len(scroll_map)}")

    # 构建 Kaggle DataFrame
    records = []
    for vid in sorted(valid_ids):
        if vid < KAGGLE_ID_THRESHOLD:
            records.append({
                'id': vid,
                'scroll_id': scroll_map.get(vid, 0)  # 默认 0
            })

    kaggle_df = pd.DataFrame(records)
    print(f"  Kaggle 样本: {len(kaggle_df)}")

    if len(kaggle_df) > 0:
        print("  scroll_id 分布:")
        for sid, count in kaggle_df['scroll_id'].value_counts().sort_index().items():
            print(f"    {sid}: {count}")

    return kaggle_df


def step3_copy_ash2txt():
    """复制 ash2txt 文件"""
    print("=" * 60)
    print("Step 3: 复制 ash2txt")
    print("=" * 60)

    # 构建 image 索引
    print("  构建文件索引...")
    img_index = {}
    for img_file in ASH2TXT_IMAGES.glob("*.tif"):
        base = get_base_name(img_file.name)
        img_index[base] = img_file

    # 扫描 label 文件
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

        # 找对应 image
        base_name = get_base_name(lbl_file.name)
        img_file = img_index.get(base_name)

        if not img_file:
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
        if not dst_img.exists():
            shutil.copy2(task['img_src'], dst_img)
        if not dst_lbl.exists():
            shutil.copy2(task['lbl_src'], dst_lbl)
        return task['id'], task['scroll_id']

    print(f"  复制中 ({NUM_WORKERS} 线程)...")
    records = []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(copy_one, t): t for t in copy_tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="  复制"):
            vol_id, scroll_id = future.result()
            records.append({'id': vol_id, 'scroll_id': scroll_id})

    return pd.DataFrame(records)


def step4_merge_csv(kaggle_df, ash2txt_df):
    """合并 CSV"""
    print("=" * 60)
    print("Step 4: 合并 CSV")
    print("=" * 60)

    merged_df = pd.concat([kaggle_df, ash2txt_df], ignore_index=True)
    merged_df.to_csv(RAW_CSV, index=False)

    print(f"  Kaggle: {len(kaggle_df)}")
    print(f"  ash2txt: {len(ash2txt_df)}")
    print(f"  总计: {len(merged_df)}")


def step5_verify():
    """验证"""
    print("=" * 60)
    print("Step 5: 验证")
    print("=" * 60)

    df = pd.read_csv(RAW_CSV)
    print(f"  CSV 记录: {len(df)}")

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

    # scroll_id 分布
    print("\n  scroll_id 分布:")
    for sid, count in df['scroll_id'].value_counts().sort_index().items():
        print(f"    {sid}: {count}")


if __name__ == "__main__":
    print(f"DATA_DIR: {DATA_DIR}")
    print()

    step1_clean()
    kaggle_df = step2_scan_kaggle()
    ash2txt_df = step3_copy_ash2txt()
    step4_merge_csv(kaggle_df, ash2txt_df)
    step5_verify()

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
