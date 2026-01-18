#!/usr/bin/env python3
"""
ash2txt 后处理脚本 v2

1. 清理软连接和垃圾数据
2. 重建干净的 Kaggle CSV（从实际文件扫描）
3. 复制 ash2txt 文件
4. 合并 CSV
5. 验证
"""

import re
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import tifffile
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

# Kaggle scroll_ids (原始比赛数据)
KAGGLE_SCROLL_IDS = {26002, 26010, 34117, 35360, 44430, 53997}

# ash2txt ID 起始
ASH2TXT_ID_START = 2_000_000_001

# 并行线程数
NUM_WORKERS = 16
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


def get_scroll_id_from_tif(tif_path: Path) -> int:
    """从 tif 文件的 ImageDescription 读取 scroll_id"""
    try:
        with tifffile.TiffFile(tif_path) as tif:
            desc = tif.pages[0].description
            if desc:
                match = re.search(r'"scroll_id":\s*(\d+)', desc)
                if match:
                    return int(match.group(1))
    except:
        pass
    return None


def step1_clean():
    """清理软连接和垃圾文件"""
    print("=" * 60)
    print("Step 1: 清理")
    print("=" * 60)

    # 清理软连接
    removed_img = 0
    removed_lbl = 0

    for f in RAW_IMAGES.iterdir():
        if f.is_symlink():
            f.unlink()
            removed_img += 1

    for f in RAW_LABELS.iterdir():
        if f.is_symlink():
            f.unlink()
            removed_lbl += 1

    print(f"  删除 images 软连接: {removed_img}")
    print(f"  删除 labels 软连接: {removed_lbl}")

    # 清理 ash2txt 中的 .aria2 文件
    aria2_files = list(ASH2TXT_IMAGES.glob("*.aria2")) + list(ASH2TXT_LABELS.glob("*.aria2"))
    if aria2_files:
        print(f"  清理 .aria2 文件: {len(aria2_files)}")
        for f in aria2_files:
            f.unlink()
            incomplete = f.with_suffix('')
            if incomplete.exists():
                incomplete.unlink()


def step2_rebuild_kaggle_csv():
    """从实际文件重建 Kaggle CSV"""
    print("=" * 60)
    print("Step 2: 重建 Kaggle CSV")
    print("=" * 60)

    # 扫描 train_images 中的真实文件（非软连接）
    real_files = [f for f in RAW_IMAGES.glob("*.tif") if not f.is_symlink()]
    print(f"  扫描到真实文件: {len(real_files)}")

    # 读取每个文件的 scroll_id
    records = []
    for f in tqdm(real_files, desc="  读取 scroll_id"):
        vol_id = int(f.stem)
        scroll_id = get_scroll_id_from_tif(f)

        if scroll_id is None:
            print(f"    警告: {f.name} 无法读取 scroll_id")
            continue

        # 只保留 Kaggle scroll_id
        if scroll_id in KAGGLE_SCROLL_IDS:
            records.append({'id': vol_id, 'scroll_id': scroll_id})

    kaggle_df = pd.DataFrame(records)
    print(f"  Kaggle 样本: {len(kaggle_df)}")

    # 按 scroll_id 统计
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
    kaggle_df = step2_rebuild_kaggle_csv()
    ash2txt_df = step3_copy_ash2txt()
    step4_merge_csv(kaggle_df, ash2txt_df)
    step5_verify()

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
