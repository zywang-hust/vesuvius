"""
ash2txt 数据下载与合并到 raw/
- 下载 imagesTr + labelsTr 到 ash2txt/
- 符号链接到 raw/train_images/ 和 raw/train_labels/
- 更新 raw/train.csv
- 现有 preprocess.py 等脚本零修改
"""

import re
import subprocess
from pathlib import Path

import pandas as pd
import tifffile
from tqdm import tqdm

# ==================== 配置 ====================
# 执行步骤: "download", "merge", "verify", "all"
STEP = "all"

BASE_URL = "https://dl.ash2txt.org/datasets/seg-derived-recto-surfaces"

# 数据根目录: vesuvius/data/
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# ash2txt 下载目录
ASH2TXT_DIR = DATA_DIR / "ash2txt"
ASH2TXT_IMAGES = ASH2TXT_DIR / "imagesTr"
ASH2TXT_LABELS = ASH2TXT_DIR / "labelsTr"

# 目标目录 (现有 Kaggle 数据)
RAW_DIR = DATA_DIR / "raw"
RAW_IMAGES = RAW_DIR / "train_images"
RAW_LABELS = RAW_DIR / "train_labels"
RAW_CSV = RAW_DIR / "train.csv"

# 备份原始 CSV
RAW_CSV_BACKUP = RAW_DIR / "train_kaggle_only.csv"

# ID 分配：ash2txt 从 2_000_000_001 起
ASH2TXT_ID_START = 2_000_000_001
# =============================================


def parse_ash2txt_name(filename: str) -> dict:
    """解析 ash2txt 文件名: s1_z5760_y2112_x3456.tif"""
    match = re.match(r's(\d+)_z(\d+)_y(\d+)_x(\d+)(?:_0000)?\.tif', filename)
    if match:
        return {
            'scroll': int(match.group(1)),
            'z': int(match.group(2)),
            'y': int(match.group(3)),
            'x': int(match.group(4)),
        }
    return None


def get_file_list(subdir: str) -> list:
    """从网页获取文件列表"""
    import urllib.request
    url = f"{BASE_URL}/{subdir}/"
    with urllib.request.urlopen(url, timeout=60) as resp:
        html = resp.read().decode()

    if subdir == "imagesTr":
        pattern = r's\d+_z\d+_y\d+_x\d+_0000\.tif'
    else:
        pattern = r's\d+_z\d+_y\d+_x\d+\.tif'

    files = sorted(set(re.findall(pattern, html)))
    return files


def step_download():
    """下载 ash2txt imagesTr 和 labelsTr"""
    print("=" * 60)
    print("Step 1: 下载 ash2txt 数据")
    print("=" * 60)

    for subdir, target_dir in [("imagesTr", ASH2TXT_IMAGES), ("labelsTr", ASH2TXT_LABELS)]:
        print(f"\n[{subdir}]")
        target_dir.mkdir(parents=True, exist_ok=True)

        # 获取文件列表
        cache_file = ASH2TXT_DIR / f"{subdir}_files.txt"
        if cache_file.exists():
            with open(cache_file) as f:
                files = [l.strip() for l in f if l.strip()]
        else:
            print("  获取文件列表...")
            files = get_file_list(subdir)
            with open(cache_file, 'w') as f:
                f.write('\n'.join(files))

        print(f"  总文件数: {len(files)}")

        # 检查已下载
        existing = set(f.name for f in target_dir.glob("*.tif"))
        to_download = [f for f in files if f not in existing]
        print(f"  已存在: {len(existing)}, 需下载: {len(to_download)}")

        if not to_download:
            print("  全部已下载!")
            continue

        # 生成 URL 列表
        url_file = ASH2TXT_DIR / f"{subdir}_urls.txt"
        with open(url_file, 'w') as f:
            for filename in to_download:
                url = f"{BASE_URL}/{subdir}/{filename}"
                f.write(f"{url}\n  out={filename}\n")

        # aria2c 下载
        cmd = [
            "aria2c",
            "-i", str(url_file),
            "-d", str(target_dir),
            "-x", "8", "-s", "8", "-j", "8",
            "-k", "1M",
            "--continue=true",
            "--max-tries=5",
            "--retry-wait=3",
            "--console-log-level=warn",
        ]
        print(f"  下载中...")
        subprocess.run(cmd)


def step_merge():
    """合并 ash2txt 到 raw/"""
    print("=" * 60)
    print("Step 2: 合并到 raw/")
    print("=" * 60)

    # 备份原始 CSV
    if RAW_CSV.exists() and not RAW_CSV_BACKUP.exists():
        print(f"  备份原始 CSV: {RAW_CSV_BACKUP.name}")
        RAW_CSV_BACKUP.write_text(RAW_CSV.read_text())

    # 读取原始 Kaggle CSV
    if RAW_CSV_BACKUP.exists():
        kaggle_df = pd.read_csv(RAW_CSV_BACKUP)
    else:
        kaggle_df = pd.read_csv(RAW_CSV)

    kaggle_ids = set(kaggle_df['id'].astype(str))
    print(f"  Kaggle 样本: {len(kaggle_df)}")

    # 扫描 ash2txt labels
    label_files = sorted(ASH2TXT_LABELS.glob("*.tif"))
    print(f"  ash2txt labels: {len(label_files)}")

    # 创建符号链接和新记录
    new_records = []
    new_id = ASH2TXT_ID_START
    linked = 0
    skipped = 0

    for lbl_file in tqdm(label_files, desc="  合并"):
        coords = parse_ash2txt_name(lbl_file.name)
        if not coords:
            skipped += 1
            continue

        # 对应的 image 文件
        img_name = lbl_file.name.replace('.tif', '_0000.tif')
        img_file = ASH2TXT_IMAGES / img_name

        if not img_file.exists():
            skipped += 1
            continue

        # 检查是否已存在
        str_id = str(new_id)
        if str_id in kaggle_ids:
            new_id += 1
            continue

        # 符号链接
        dst_img = RAW_IMAGES / f"{new_id}.tif"
        dst_lbl = RAW_LABELS / f"{new_id}.tif"

        if not dst_img.exists():
            dst_img.symlink_to(img_file.resolve())
        if not dst_lbl.exists():
            dst_lbl.symlink_to(lbl_file.resolve())

        new_records.append({
            'id': new_id,
            'scroll_id': coords['scroll'],
        })

        linked += 1
        new_id += 1

    print(f"  新增链接: {linked}, 跳过: {skipped}")

    # 合并 CSV
    if new_records:
        new_df = pd.DataFrame(new_records)
        merged_df = pd.concat([kaggle_df, new_df], ignore_index=True)
        merged_df.to_csv(RAW_CSV, index=False)
        print(f"  更新 train.csv: {len(merged_df)} 条 (原 {len(kaggle_df)})")

    # 保存详细映射
    if new_records:
        detail_records = []
        new_id = ASH2TXT_ID_START
        for lbl_file in label_files:
            coords = parse_ash2txt_name(lbl_file.name)
            if coords and (ASH2TXT_IMAGES / lbl_file.name.replace('.tif', '_0000.tif')).exists():
                detail_records.append({
                    'id': new_id,
                    'scroll_id': coords['scroll'],
                    'original_name': lbl_file.name,
                    'z': coords['z'],
                    'y': coords['y'],
                    'x': coords['x'],
                })
                new_id += 1

        detail_df = pd.DataFrame(detail_records)
        detail_path = RAW_DIR / "train_ash2txt_mapping.csv"
        detail_df.to_csv(detail_path, index=False)
        print(f"  映射文件: {detail_path.name}")


def step_verify():
    """验证合并结果"""
    print("=" * 60)
    print("Step 3: 验证")
    print("=" * 60)

    df = pd.read_csv(RAW_CSV)
    print(f"  总样本数: {len(df)}")

    # 按来源统计
    kaggle_count = len(df[df['id'] < ASH2TXT_ID_START])
    ash_count = len(df[df['id'] >= ASH2TXT_ID_START])
    print(f"  - Kaggle: {kaggle_count}")
    print(f"  - ash2txt: {ash_count}")

    # 检查文件
    missing = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  检查文件"):
        vol_id = row['id']
        if not (RAW_IMAGES / f"{vol_id}.tif").exists():
            missing += 1
        if not (RAW_LABELS / f"{vol_id}.tif").exists():
            missing += 1

    if missing == 0:
        print("  ✓ 验证通过!")
    else:
        print(f"  ✗ 缺失文件: {missing}")


if __name__ == "__main__":
    print(f"DATA_DIR: {DATA_DIR}")
    print(f"ASH2TXT_DIR: {ASH2TXT_DIR}")
    print(f"RAW_DIR: {RAW_DIR}")
    print()

    if STEP in ("download", "all"):
        step_download()
    if STEP in ("merge", "all"):
        step_merge()
    if STEP in ("verify", "all"):
        step_verify()
