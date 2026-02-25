#!/usr/bin/env python3
"""
生成 K-Fold 交叉验证划分文件

输出: data/kfold_splits.json

策略: 分层连续块划分 (Stratified Block K-Fold)
- 按 scroll_id 分层
- 每个 scroll 内按 ID 排序切连续块
- 无空间泄漏，完全确定性
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.kfold import generate_kfold_splits, save_kfold_splits, print_fold_summary


# ==================== 配置 ====================
N_FOLDS = 10

SCRIPT_DIR = Path(__file__).parent
DATA_ROOT = SCRIPT_DIR.parent.parent / "data"

# train.csv 位置（优先 raw/，其次各数据目录）
CSV_PATH = DATA_ROOT / "raw" / "train.csv"

# 输出路径
OUTPUT_PATH = DATA_ROOT / "kfold_splits.json"

# 参考数据目录（用于过滤实际存在的 vol_id）
REF_DATA_DIR = DATA_ROOT / "npy_fullres"
# ================================================


def main():
    # 确定 csv 路径
    csv_path = CSV_PATH
    if not csv_path.exists():
        # 尝试其他位置
        for alt in [
            DATA_ROOT / "npy_fullres" / "train.csv",
            DATA_ROOT / "npy_160_nearest" / "train.csv",
        ]:
            if alt.exists():
                csv_path = alt
                break

    if not csv_path.exists():
        print(f"train.csv not found at {CSV_PATH}")
        return

    print(f"Using CSV: {csv_path}")

    # 获取实际存在的 vol_id
    existing_ids = None
    img_dir = REF_DATA_DIR / "images"
    if img_dir.exists():
        existing_ids = [
            int(f.replace(".npy", ""))
            for f in os.listdir(img_dir)
            if f.endswith(".npy")
        ]
        print(f"Found {len(existing_ids)} existing volumes in {img_dir}")
    else:
        # 尝试 npy_160_nearest
        alt_img_dir = DATA_ROOT / "npy_160_nearest" / "images"
        if alt_img_dir.exists():
            existing_ids = [
                int(f.replace(".npy", ""))
                for f in os.listdir(alt_img_dir)
                if f.endswith(".npy")
            ]
            print(f"Found {len(existing_ids)} existing volumes in {alt_img_dir}")

    # 生成 fold 划分
    splits = generate_kfold_splits(
        csv_path=str(csv_path),
        existing_vol_ids=existing_ids,
        n_folds=N_FOLDS,
    )

    # 打印摘要
    print()
    print_fold_summary(splits)

    # 保存
    print()
    save_kfold_splits(splits, str(OUTPUT_PATH))


if __name__ == "__main__":
    main()
