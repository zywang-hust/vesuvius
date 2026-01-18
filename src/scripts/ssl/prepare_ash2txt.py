"""
ash2txt 数据下载与合并到 raw/
- 从 123 网盘下载 ash2txt.tar (通过 OpenAPI 获取动态下载链接)
- 解压到 ash2txt/
- 软连接到 raw/train_images/ 和 raw/train_labels/
- 更新 raw/train.csv
- 现有 preprocess.py 等脚本零修改
"""

import re
import subprocess
from pathlib import Path

import pandas as pd
import requests
import tifffile
from tqdm import tqdm

# ==================== 配置 ====================
# 执行步骤: "download", "merge", "verify", "all"
STEP = "all"

# 123pan OpenAPI 配置
PAN123_CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
PAN123_CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"
PAN123_FILE_ID = 25551917  # ash2txt.tar 的文件 ID

# 数据根目录: vesuvius/data/
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# ash2txt 目录
ASH2TXT_DIR = DATA_DIR / "ash2txt"
ASH2TXT_IMAGES = ASH2TXT_DIR / "imagesTr"
ASH2TXT_LABELS = ASH2TXT_DIR / "labelsTr"
ASH2TXT_TAR = DATA_DIR / "ash2txt.tar"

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


def get_pan123_access_token() -> str:
    """获取 123pan 访问令牌"""
    resp = requests.post(
        "https://open-api.123pan.com/api/v1/access_token",
        headers={"Platform": "open_platform", "Content-Type": "application/json"},
        json={"clientID": PAN123_CLIENT_ID, "clientSecret": PAN123_CLIENT_SECRET},
    )
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 access_token 失败: {data}")
    return data["data"]["accessToken"]


def get_pan123_download_url(file_id: int) -> str:
    """获取 123pan 文件下载链接"""
    token = get_pan123_access_token()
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


def step_download():
    """从 123 网盘下载 ash2txt.tar 并解压"""
    print("=" * 60)
    print("Step 1: 下载并解压 ash2txt")
    print("=" * 60)

    # 检查是否已解压
    if ASH2TXT_IMAGES.exists() and ASH2TXT_LABELS.exists():
        img_count = len(list(ASH2TXT_IMAGES.glob("*.tif")))
        lbl_count = len(list(ASH2TXT_LABELS.glob("*.tif")))
        if img_count > 0 and lbl_count > 0:
            print(f"  已存在: {img_count} images, {lbl_count} labels")
            print("  跳过下载")
            return

    # 下载
    if not ASH2TXT_TAR.exists():
        print(f"  获取 123pan 下载链接...")
        download_url = get_pan123_download_url(PAN123_FILE_ID)
        print(f"  下载到: {ASH2TXT_TAR}")
        cmd = [
            "aria2c",
            download_url,
            "-d", str(DATA_DIR),
            "-o", "ash2txt.tar",
            "-x", "16", "-s", "16", "-j", "1",
            "-k", "1M",
            "--continue=true",
            "--max-tries=5",
            "--console-log-level=notice",
        ]
        subprocess.run(cmd)
    else:
        print(f"  tar 已存在: {ASH2TXT_TAR}")

    # 解压
    print(f"\n  解压中...")
    subprocess.run(["tar", "-xf", str(ASH2TXT_TAR), "-C", str(DATA_DIR)])

    # 验证
    img_count = len(list(ASH2TXT_IMAGES.glob("*.tif")))
    lbl_count = len(list(ASH2TXT_LABELS.glob("*.tif")))
    print(f"  解压完成: {img_count} images, {lbl_count} labels")

    # 可选：删除 tar
    # ASH2TXT_TAR.unlink()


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
