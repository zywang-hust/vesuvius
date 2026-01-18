#!/usr/bin/env python3
"""
数据准备一体化脚本

1. 清理 data 目录
2. 下载 Kaggle 数据 (aria2c)
3. 下载 ash2txt 数据 (123pan API)
4. 清理损坏文件
5. 合并（直接复制，不用软连接）
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

# ==================== 配置 ====================
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# Kaggle 下载链接
KAGGLE_URL = "https://storage.googleapis.com/kaggle-competitions-data/kaggle-v2/117682/15062069/bundle/archive.zip?GoogleAccessId=web-data@kaggle-161607.iam.gserviceaccount.com&Expires=1768801322&Signature=LR1%2FFjLxDTybAuOT4zFN9LFMowkY%2FUdUf6jE%2FbvkVBf8pCdfBJfHl4lDqQEHLUSMbqxEBZfFj7Rw2eItaULp704hZ9Jeb8K%2Bz%2FykSTa9tRCfTJv7yXA9eYhCsegu35yqiDE59H8nSafryyvP365gUiDGxUYCFGlBF6K0afBkvviv9ofUuqqlCBgxwkBwKBHaxcfJCqg8lU6SS1QCUp%2BGT5Z%2FFAMzRa9FZEbHcCxDNbIaEqvtwwNUp7Ch9EcYnhin3%2BvlggZLCuCDqxqhXH1Lpaxb0P8hbo53QWq0bPlP12Y7JUqy3lGGvjtS1w9J2%2Bbi1fQW9dwUb8lbSUbqI8ya2A%3D%3D&response-content-disposition=attachment%3B+filename%3Dvesuvius-challenge-surface-detection.zip"
KAGGLE_ZIP = DATA_DIR / "kaggle.zip"

# 123pan 配置
PAN123_CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
PAN123_CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"
PAN123_FILE_ID = 25551917  # ash2txt.tar
ASH2TXT_TAR = DATA_DIR / "ash2txt.tar"

# 目录
RAW_DIR = DATA_DIR / "raw"
ASH2TXT_DIR = DATA_DIR / "ash2txt"

# ash2txt ID 起始
ASH2TXT_ID_START = 2_000_000_001

# 并行线程数
NUM_WORKERS = 16
# =============================================


def get_pan123_download_url(file_id: int) -> str:
    """获取 123pan 下载链接"""
    # 获取 token
    resp = requests.post(
        "https://open-api.123pan.com/api/v1/access_token",
        headers={"Platform": "open_platform", "Content-Type": "application/json"},
        json={"clientID": PAN123_CLIENT_ID, "clientSecret": PAN123_CLIENT_SECRET},
    )
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 token 失败: {data}")
    token = data["data"]["accessToken"]

    # 获取下载链接
    resp = requests.get(
        "https://open-api.123pan.com/api/v1/file/download_info",
        headers={"Authorization": f"Bearer {token}", "Platform": "open_platform"},
        params={"fileId": file_id},
    )
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取下载链接失败: {data}")
    return data["data"]["downloadUrl"]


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
    """去掉 _0000 后缀"""
    return re.sub(r'_0000\.tif$', '.tif', filename)


def step1_clean():
    """清理 data 目录"""
    print("=" * 60)
    print("Step 1: 清理")
    print("=" * 60)

    # 要清理的目录和文件
    to_delete = [
        DATA_DIR / "raw",
        DATA_DIR / "ash2txt",
        DATA_DIR / "npy_160",
        DATA_DIR / "npy_160_nearest",
        DATA_DIR / "npy_320_nearest",
        DATA_DIR / "npy_fullres",
    ]

    for p in to_delete:
        if p.exists():
            if p.is_dir():
                shutil.rmtree(p)
                print(f"  删除目录: {p.name}")
            else:
                p.unlink()
                print(f"  删除文件: {p.name}")

    # 清理 tar 和 zip（可选，如果想保留就注释掉）
    for pattern in ["*.tar", "*.tar.part_*", "*.json"]:
        for f in DATA_DIR.glob(pattern):
            if f.name not in ["kaggle.zip"]:  # 保留下载的 zip
                f.unlink()
                print(f"  删除: {f.name}")


def step2_download_kaggle():
    """下载 Kaggle 数据"""
    print("=" * 60)
    print("Step 2: 下载 Kaggle 数据")
    print("=" * 60)

    if KAGGLE_ZIP.exists():
        print(f"  已存在: {KAGGLE_ZIP.name}")
    else:
        print(f"  下载中...")
        cmd = [
            "aria2c", KAGGLE_URL,
            "-d", str(DATA_DIR),
            "-o", "kaggle.zip",
            "-x", "16", "-s", "16",
            "-k", "1M",
            "--continue=true",
        ]
        subprocess.run(cmd, check=True)

    # 解压
    print(f"  解压中...")
    RAW_DIR.mkdir(exist_ok=True)
    subprocess.run(["unzip", "-o", str(KAGGLE_ZIP), "-d", str(RAW_DIR)], check=True)

    # 统计
    img_count = len(list((RAW_DIR / "train_images").glob("*.tif")))
    lbl_count = len(list((RAW_DIR / "train_labels").glob("*.tif")))
    print(f"  Kaggle: {img_count} images, {lbl_count} labels")


def step3_download_ash2txt():
    """下载 ash2txt 数据"""
    print("=" * 60)
    print("Step 3: 下载 ash2txt 数据")
    print("=" * 60)

    if ASH2TXT_TAR.exists():
        print(f"  已存在: {ASH2TXT_TAR.name}")
    else:
        print(f"  获取 123pan 下载链接...")
        url = get_pan123_download_url(PAN123_FILE_ID)
        print(f"  下载中...")
        cmd = [
            "aria2c", url,
            "-d", str(DATA_DIR),
            "-o", "ash2txt.tar",
            "-x", "16", "-s", "16",
            "-k", "1M",
            "--continue=true",
        ]
        subprocess.run(cmd, check=True)

    # 解压
    print(f"  解压中...")
    subprocess.run(["tar", "-xf", str(ASH2TXT_TAR), "-C", str(DATA_DIR)], check=True)

    # 统计
    img_count = len(list((ASH2TXT_DIR / "imagesTr").glob("*.tif")))
    lbl_count = len(list((ASH2TXT_DIR / "labelsTr").glob("*.tif")))
    print(f"  ash2txt: {img_count} images, {lbl_count} labels")


def step4_clean_corrupted():
    """清理损坏文件"""
    print("=" * 60)
    print("Step 4: 清理损坏文件")
    print("=" * 60)

    # 清理 .aria2 文件（不完整下载）
    aria2_count = 0
    for d in [ASH2TXT_DIR / "imagesTr", ASH2TXT_DIR / "labelsTr"]:
        if not d.exists():
            continue
        for f in d.glob("*.aria2"):
            f.unlink()
            incomplete = f.with_suffix('')
            if incomplete.exists():
                incomplete.unlink()
            aria2_count += 1

    print(f"  清理 .aria2: {aria2_count}")


def step5_merge():
    """合并数据（直接复制）"""
    print("=" * 60)
    print("Step 5: 合并")
    print("=" * 60)

    raw_images = RAW_DIR / "train_images"
    raw_labels = RAW_DIR / "train_labels"
    raw_csv = RAW_DIR / "train.csv"

    ash_images = ASH2TXT_DIR / "imagesTr"
    ash_labels = ASH2TXT_DIR / "labelsTr"

    # 读取 Kaggle CSV
    kaggle_df = pd.read_csv(raw_csv)
    print(f"  Kaggle 样本: {len(kaggle_df)}")

    # 构建 ash2txt image 索引
    img_index = {}
    for f in ash_images.glob("*.tif"):
        base = get_base_name(f.name)
        img_index[base] = f

    # 扫描 ash2txt labels
    label_files = sorted(ash_labels.glob("*.tif"))
    print(f"  ash2txt labels: {len(label_files)}")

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

    print(f"  有效 ash2txt: {len(copy_tasks)}, 跳过: {skipped}")

    # 多线程复制
    def copy_one(task):
        shutil.copy2(task['img_src'], raw_images / f"{task['id']}.tif")
        shutil.copy2(task['lbl_src'], raw_labels / f"{task['id']}.tif")
        return task['id'], task['scroll_id']

    print(f"  复制中 ({NUM_WORKERS} 线程)...")
    ash_records = []
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(copy_one, t): t for t in copy_tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="  复制"):
            vid, sid = future.result()
            ash_records.append({'id': vid, 'scroll_id': sid})

    # 合并 CSV
    ash_df = pd.DataFrame(ash_records)
    merged_df = pd.concat([kaggle_df, ash_df], ignore_index=True)
    merged_df.to_csv(raw_csv, index=False)
    print(f"  合并 CSV: {len(merged_df)} (Kaggle {len(kaggle_df)} + ash2txt {len(ash_df)})")


def step6_verify():
    """验证"""
    print("=" * 60)
    print("Step 6: 验证")
    print("=" * 60)

    raw_images = RAW_DIR / "train_images"
    raw_labels = RAW_DIR / "train_labels"
    raw_csv = RAW_DIR / "train.csv"

    df = pd.read_csv(raw_csv)
    print(f"  CSV 记录: {len(df)}")

    missing = 0
    for vid in tqdm(df['id'], desc="  验证"):
        if not (raw_images / f"{vid}.tif").exists():
            missing += 1
        if not (raw_labels / f"{vid}.tif").exists():
            missing += 1

    if missing == 0:
        print("  ✓ 验证通过!")
    else:
        print(f"  ✗ 缺失: {missing}")

    print("\n  scroll_id 分布:")
    for sid, count in df['scroll_id'].value_counts().sort_index().items():
        print(f"    {sid}: {count}")


if __name__ == "__main__":
    print(f"DATA_DIR: {DATA_DIR}")
    print()

    step1_clean()
    step2_download_kaggle()
    step3_download_ash2txt()
    step4_clean_corrupted()
    step5_merge()
    step6_verify()

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
