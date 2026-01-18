#!/usr/bin/env python3
"""
从 123pan 下载并解压 raw 数据

1. 下载 raw_merged_2485.tar.part_aa ~ ae
2. 合并成 raw_merged_2485.tar
3. 解压到 raw/
"""

import subprocess
from pathlib import Path

import requests

# ==================== 配置 ====================
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

PAN123_CLIENT_ID = "6386a924c02c4bbdb8d6c3544906297e"
PAN123_CLIENT_SECRET = "ae6433fce0694947b82edc0272c8891e"

# 文件 ID 列表
FILE_IDS = {
    "raw_merged_2485.tar.part_aa": 25553033,
    "raw_merged_2485.tar.part_ab": 25553485,
    "raw_merged_2485.tar.part_ac": 25553528,
    "raw_merged_2485.tar.part_ad": 25553596,
    "raw_merged_2485.tar.part_ae": 25553658,
}
# =============================================


def get_token() -> str:
    r = requests.post(
        "https://open-api.123pan.com/api/v1/access_token",
        headers={"Platform": "open_platform", "Content-Type": "application/json"},
        json={"clientID": PAN123_CLIENT_ID, "clientSecret": PAN123_CLIENT_SECRET},
    )
    return r.json()["data"]["accessToken"]


def get_download_url(token: str, file_id: int) -> str:
    r = requests.get(
        "https://open-api.123pan.com/api/v1/file/download_info",
        headers={"Authorization": f"Bearer {token}", "Platform": "open_platform"},
        params={"fileId": file_id},
    )
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取下载链接失败: {data}")
    return data["data"]["downloadUrl"]


def download_file(url: str, output: Path):
    print(f"下载: {output.name}")
    cmd = [
        "aria2c", url,
        "-d", str(output.parent),
        "-o", output.name,
        "-x", "16", "-s", "16",
        "-k", "1M",
        "--continue=true",
    ]
    subprocess.run(cmd, check=True)


def main():
    print(f"DATA_DIR: {DATA_DIR}")
    DATA_DIR.mkdir(exist_ok=True)

    # 获取 token
    print("获取 token...")
    token = get_token()

    # 下载所有 part 文件
    print("\n" + "=" * 60)
    print("下载分片文件")
    print("=" * 60)

    for filename, file_id in FILE_IDS.items():
        output = DATA_DIR / filename
        if output.exists():
            print(f"已存在: {filename}")
            continue
        url = get_download_url(token, file_id)
        download_file(url, output)

    # 合并
    print("\n" + "=" * 60)
    print("合并分片")
    print("=" * 60)

    tar_file = DATA_DIR / "raw_merged_2485.tar"
    if tar_file.exists():
        print(f"已存在: {tar_file.name}")
    else:
        parts = sorted(DATA_DIR.glob("raw_merged_2485.tar.part_*"))
        print(f"合并 {len(parts)} 个分片...")
        cmd = f"cat {' '.join(str(p) for p in parts)} > {tar_file}"
        subprocess.run(cmd, shell=True, check=True)
        print(f"合并完成: {tar_file.name}")

    # 解压
    print("\n" + "=" * 60)
    print("解压")
    print("=" * 60)

    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(exist_ok=True)

    if (raw_dir / "train_images").exists():
        img_count = len(list((raw_dir / "train_images").glob("*.tif")))
        if img_count > 2000:
            print(f"已存在: {img_count} 个文件")
        else:
            print("解压中...")
            subprocess.run(["tar", "-xf", str(tar_file), "-C", str(raw_dir)], check=True)
    else:
        print("解压中...")
        subprocess.run(["tar", "-xf", str(tar_file), "-C", str(raw_dir)], check=True)

    # 验证
    print("\n" + "=" * 60)
    print("验证")
    print("=" * 60)

    img_count = len(list((raw_dir / "train_images").glob("*.tif")))
    lbl_count = len(list((raw_dir / "train_labels").glob("*.tif")))
    print(f"images: {img_count}")
    print(f"labels: {lbl_count}")

    if img_count == lbl_count == 2485:
        print("✓ 验证通过!")
    else:
        print("✗ 数量不对，请检查")

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
