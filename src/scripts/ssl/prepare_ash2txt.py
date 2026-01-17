"""
ash2txt 数据下载与预处理
1. 下载 imagesTr + labelsTr
2. 转换格式：统一命名，合并到 Kaggle 数据结构
3. 生成合并的 train.csv
"""

import re
import shutil
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import tifffile
from tqdm import tqdm

# ==================== 配置 ====================
# 执行步骤: "download", "convert", "verify", "all"
STEP = "all"

BASE_URL = "https://dl.ash2txt.org/datasets/seg-derived-recto-surfaces"

# 数据根目录: vesuvius/data/
DATA_DIR = Path(__file__).resolve().parents[3] / "data"  # vesuvius/data/

# ash2txt 目录
ASH2TXT_DIR = DATA_DIR / "ash2txt"
ASH2TXT_IMAGES = ASH2TXT_DIR / "imagesTr"
ASH2TXT_LABELS = ASH2TXT_DIR / "labelsTr"

# Kaggle 数据目录 (原 raw/)
KAGGLE_DIR = DATA_DIR / "raw"

# 合并后的输出目录
OUTPUT_DIR = DATA_DIR / "combined"
OUTPUT_IMAGES = OUTPUT_DIR / "train_images"
OUTPUT_LABELS = OUTPUT_DIR / "train_labels"

# ID 分配：ash2txt 从 2_000_000_001 起
ASH2TXT_ID_START = 2_000_000_001

# 并行数
N_WORKERS = 8
# =============================================


def parse_ash2txt_name(filename: str) -> dict:
    """解析 ash2txt 文件名"""
    # s1_z5760_y2112_x3456.tif 或 s1_z5760_y2112_x3456_0000.tif
    match = re.match(r's(\d+)_z(\d+)_y(\d+)_x(\d+)(?:_0000)?\.tif', filename)
    if match:
        return {
            'scroll': int(match.group(1)),
            'z': int(match.group(2)),
            'y': int(match.group(3)),
            'x': int(match.group(4)),
        }
    return None


def step_download():
    """Step 1: 下载 ash2txt imagesTr"""
    print("=" * 60)
    print("Step 1: 下载 ash2txt imagesTr")
    print("=" * 60)

    # 创建目录
    ASH2TXT_IMAGES.mkdir(parents=True, exist_ok=True)

    # 读取文件列表 (从之前保存的)
    files_list = Path("/tmp/imagesTr_files.txt")
    if not files_list.exists():
        print("获取文件列表...")
        import urllib.request
        url = f"{BASE_URL}/imagesTr/"
        with urllib.request.urlopen(url, timeout=30) as resp:
            html = resp.read().decode()

        # 提取文件名
        files = re.findall(r's\d+_z\d+_y\d+_x\d+_0000\.tif', html)
        files = sorted(set(files))

        with open(files_list, 'w') as f:
            f.write('\n'.join(files))
        print(f"找到 {len(files)} 个文件")

    with open(files_list) as f:
        files = [line.strip() for line in f if line.strip()]

    print(f"待下载: {len(files)} 个文件")

    # 检查已下载
    existing = set(f.name for f in ASH2TXT_IMAGES.glob("*.tif"))
    to_download = [f for f in files if f not in existing]
    print(f"已存在: {len(existing)}, 需下载: {len(to_download)}")

    if not to_download:
        print("全部已下载!")
        return

    # 生成 URL 列表
    url_file = ASH2TXT_DIR / "download_urls.txt"
    with open(url_file, 'w') as f:
        for filename in to_download:
            url = f"{BASE_URL}/imagesTr/{filename}"
            out = ASH2TXT_IMAGES / filename
            f.write(f"{url}\n  out={filename}\n")

    print(f"\nURL 列表: {url_file}")
    print(f"下载目录: {ASH2TXT_IMAGES}")

    # 调用 aria2c
    cmd = [
        "aria2c",
        "-i", str(url_file),
        "-d", str(ASH2TXT_IMAGES),
        "-x", "8",
        "-s", "8",
        "-j", "8",
        "-k", "1M",
        "--continue=true",
        "--max-tries=5",
        "--retry-wait=3",
        "--console-log-level=notice",
    ]

    print(f"\n执行: {' '.join(cmd)}")
    subprocess.run(cmd)


def step_convert():
    """Step 2: 转换格式，合并数据"""
    print("=" * 60)
    print("Step 2: 转换格式，合并数据")
    print("=" * 60)

    # 创建输出目录
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    # === 处理 Kaggle 数据 ===
    print("\n[1/3] 复制 Kaggle 数据...")
    kaggle_csv = KAGGLE_DIR / "train.csv"
    kaggle_df = pd.read_csv(kaggle_csv)

    kaggle_records = []
    for _, row in tqdm(kaggle_df.iterrows(), total=len(kaggle_df), desc="Kaggle"):
        vol_id = row['id']
        scroll_id = row['scroll_id']

        src_img = KAGGLE_DIR / "train_images" / f"{vol_id}.tif"
        src_lbl = KAGGLE_DIR / "train_labels" / f"{vol_id}.tif"
        dst_img = OUTPUT_IMAGES / f"{vol_id}.tif"
        dst_lbl = OUTPUT_LABELS / f"{vol_id}.tif"

        # 创建符号链接 (节省空间)
        if not dst_img.exists() and src_img.exists():
            dst_img.symlink_to(src_img.resolve())
        if not dst_lbl.exists() and src_lbl.exists():
            dst_lbl.symlink_to(src_lbl.resolve())

        kaggle_records.append({
            'id': vol_id,
            'scroll_id': scroll_id,
            'source': 'kaggle',
            'original_name': f"{vol_id}.tif",
        })

    print(f"  Kaggle: {len(kaggle_records)} 个样本")

    # === 处理 ash2txt 数据 ===
    print("\n[2/3] 转换 ash2txt 数据...")

    # labelsTr 位置
    ash_labels_dir = ASH2TXT_LABELS

    label_files = sorted(ash_labels_dir.glob("*.tif"))
    print(f"  找到 {len(label_files)} 个 label 文件")

    ash_records = []
    new_id = ASH2TXT_ID_START

    for lbl_file in tqdm(label_files, desc="ash2txt"):
        # 解析原始文件名
        coords = parse_ash2txt_name(lbl_file.name)
        if not coords:
            print(f"  跳过: {lbl_file.name}")
            continue

        # 对应的 image 文件
        img_name = lbl_file.name.replace('.tif', '_0000.tif')
        img_file = ASH2TXT_IMAGES / img_name

        if not img_file.exists():
            # 可能还没下载
            continue

        # 新文件名
        dst_img = OUTPUT_IMAGES / f"{new_id}.tif"
        dst_lbl = OUTPUT_LABELS / f"{new_id}.tif"

        # 创建符号链接
        if not dst_img.exists():
            dst_img.symlink_to(img_file.resolve())
        if not dst_lbl.exists():
            dst_lbl.symlink_to(lbl_file.resolve())

        ash_records.append({
            'id': new_id,
            'scroll_id': coords['scroll'],  # 1, 4, 5
            'source': 'ash2txt',
            'original_name': lbl_file.name,
            'z': coords['z'],
            'y': coords['y'],
            'x': coords['x'],
        })

        new_id += 1

    print(f"  ash2txt: {len(ash_records)} 个样本")

    # === 生成合并的 CSV ===
    print("\n[3/3] 生成合并的 train.csv...")

    # 主 CSV: id, scroll_id (兼容现有代码)
    all_records = kaggle_records + ash_records
    main_df = pd.DataFrame(all_records)[['id', 'scroll_id']]
    main_df.to_csv(OUTPUT_DIR / "train.csv", index=False)

    # 详细 CSV: 包含所有元信息
    detail_df = pd.DataFrame(all_records)
    detail_df.to_csv(OUTPUT_DIR / "train_detail.csv", index=False)

    print(f"\n合并完成!")
    print(f"  总样本数: {len(all_records)}")
    print(f"  - Kaggle: {len(kaggle_records)}")
    print(f"  - ash2txt: {len(ash_records)}")
    print(f"\n输出目录: {OUTPUT_DIR}")
    print(f"  train.csv: {OUTPUT_DIR / 'train.csv'}")
    print(f"  train_detail.csv: {OUTPUT_DIR / 'train_detail.csv'}")


def step_verify():
    """验证转换结果"""
    print("=" * 60)
    print("验证转换结果")
    print("=" * 60)

    csv_path = OUTPUT_DIR / "train.csv"
    if not csv_path.exists():
        print("train.csv 不存在，请先运行 convert")
        return

    df = pd.read_csv(csv_path)
    print(f"总样本数: {len(df)}")

    # 检查文件存在性
    missing_img = 0
    missing_lbl = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="验证"):
        vol_id = row['id']
        if not (OUTPUT_IMAGES / f"{vol_id}.tif").exists():
            missing_img += 1
        if not (OUTPUT_LABELS / f"{vol_id}.tif").exists():
            missing_lbl += 1

    print(f"\n缺失 image: {missing_img}")
    print(f"缺失 label: {missing_lbl}")

    if missing_img == 0 and missing_lbl == 0:
        print("\n验证通过!")
    else:
        print("\n有缺失文件，请检查下载是否完成")


if __name__ == "__main__":
    if STEP == "download":
        step_download()
    elif STEP == "convert":
        step_convert()
    elif STEP == "verify":
        step_verify()
    elif STEP == "all":
        step_download()
        step_convert()
        step_verify()
