"""
分层连续块 K-Fold 划分 (Stratified Block K-Fold)

策略:
1. 按 scroll_id 分层：保证每个 fold 中各 scroll 比例一致
2. 每个 scroll 内按 ID 排序（空间顺序）→ 切成 K 个连续块
3. 每次取 1 块做验证，其余 K-1 块做训练

优点:
- 分层：各 scroll 比例均匀
- 空间分离：验证块是连续 ID 区间，无空间泄漏
- 确定性：只依赖排序后的 ID，完全可复现
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def generate_kfold_splits(
    csv_path: str,
    existing_vol_ids: Optional[List] = None,
    n_folds: int = 5,
) -> dict:
    """
    生成分层连续块 K-Fold 划分

    Args:
        csv_path: train.csv 路径 (含 id, scroll_id 列)
        existing_vol_ids: 实际存在的 vol_id 列表（过滤用）。
                          如果为 None，使用 csv 中的所有 id。
        n_folds: fold 数量

    Returns:
        划分字典，含 folds 和统计信息
    """
    df = pd.read_csv(csv_path)

    # 过滤出实际存在的文件
    if existing_vol_ids is not None:
        existing_set = set(int(v) for v in existing_vol_ids)
        df = df[df["id"].isin(existing_set)].copy()

    # 初始化每个 fold 的 train/val 列表
    folds = {str(i): {"train": [], "val": []} for i in range(n_folds)}
    per_scroll = {}

    for scroll_id in sorted(df["scroll_id"].unique()):
        sub = df[df["scroll_id"] == scroll_id].sort_values("id")
        ids = sub["id"].tolist()
        n = len(ids)

        # 切成 n_folds 个连续块（np.array_split 自动处理不整除）
        blocks = np.array_split(ids, n_folds)
        block_sizes = [len(b) for b in blocks]

        per_scroll[str(scroll_id)] = {
            "total": n,
            "per_fold_val": block_sizes,
        }

        for fold_idx in range(n_folds):
            val_ids = blocks[fold_idx].tolist()
            train_ids = []
            for j in range(n_folds):
                if j != fold_idx:
                    train_ids.extend(blocks[j].tolist())

            folds[str(fold_idx)]["val"].extend(val_ids)
            folds[str(fold_idx)]["train"].extend(train_ids)

    # 排序保证确定性
    for fold_idx in range(n_folds):
        folds[str(fold_idx)]["train"].sort()
        folds[str(fold_idx)]["val"].sort()

    result = {
        "n_folds": n_folds,
        "total_volumes": len(df),
        "folds": folds,
        "per_scroll": per_scroll,
    }

    return result


def save_kfold_splits(splits: dict, output_path: str):
    """保存 fold 划分到 JSON 文件"""
    # 将 numpy int 转为 Python int
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(splits, f, indent=2, default=convert)

    print(f"Saved kfold splits to: {output_path}")


def load_fold_split(
    kfold_file: str,
    fold: int,
) -> Tuple[List[str], List[str]]:
    """
    加载指定 fold 的 train/val vol_id 列表

    Args:
        kfold_file: kfold_splits.json 路径
        fold: fold 索引 (0 ~ n_folds-1)

    Returns:
        (train_vol_ids, val_vol_ids) - 字符串列表
    """
    with open(kfold_file, "r") as f:
        splits = json.load(f)

    n_folds = splits["n_folds"]
    if fold < 0 or fold >= n_folds:
        raise ValueError(f"fold={fold} out of range [0, {n_folds})")

    fold_data = splits["folds"][str(fold)]

    # 转为字符串（vol_id 在不同地方可能是 int 或 str）
    train_ids = [str(v) for v in fold_data["train"]]
    val_ids = [str(v) for v in fold_data["val"]]

    return train_ids, val_ids


def print_fold_summary(splits: dict):
    """打印 fold 划分摘要"""
    n_folds = splits["n_folds"]
    total = splits["total_volumes"]

    print(f"K-Fold Summary: {n_folds} folds, {total} volumes")
    print()

    # Per-scroll 统计
    print("Per-scroll distribution:")
    for scroll_id, info in sorted(splits["per_scroll"].items()):
        sizes = info["per_fold_val"]
        print(f"  scroll {scroll_id}: {info['total']} total, "
              f"per-fold val = {sizes}")

    print()

    # Per-fold 统计
    for i in range(n_folds):
        fold = splits["folds"][str(i)]
        n_train = len(fold["train"])
        n_val = len(fold["val"])
        print(f"  Fold {i}: train={n_train}, val={n_val}")
