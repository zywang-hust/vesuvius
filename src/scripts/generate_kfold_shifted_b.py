#!/usr/bin/env python3
"""
基于固定 baseline(A=原始顺序 5-fold) 生成第二套 shifted 5-fold(B)。

说明:
- A 不落盘，不修改现有流程；A 由当前 deterministic contiguous 规则即时生成。
- 输出仅包含 B（用于第二轮 5-fold 训练）。
"""

from itertools import permutations
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.kfold import (
    generate_kfold_splits,
    save_kfold_splits,
)


# ==================== 配置 ====================
N_FOLDS = 5

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent.parent

# 你当前开发机只有这个文件
CSV_PATH = REPO_ROOT / "train.csv"

# 可选：若存在数据目录则用于过滤 id；否则不做过滤
REF_DATA_DIR = REPO_ROOT / "data" / "npy_fullres"

# 仅保存 B
OUTPUT_PATH = REPO_ROOT / "kfold_splits_shifted_B.json"
# ==============================================


def _get_existing_ids() -> list | None:
    img_dir = REF_DATA_DIR / "images"
    if not img_dir.exists():
        return None
    return [
        int(f.replace(".npy", ""))
        for f in os.listdir(img_dir)
        if f.endswith(".npy")
    ]


def _generate_halfblock_shifted_from_csv(
    csv_path: Path,
    n_folds: int,
    existing_ids: list | None,
) -> dict:
    df = pd.read_csv(csv_path)
    if existing_ids is not None:
        keep = set(int(v) for v in existing_ids)
        df = df[df["id"].isin(keep)].copy()

    folds = {str(i): {"train": [], "val": []} for i in range(n_folds)}
    per_scroll = {}

    for scroll_id in sorted(df["scroll_id"].unique()):
        sub = df[df["scroll_id"] == scroll_id].sort_values("id")
        ids = sub["id"].tolist()
        n = len(ids)
        if n <= 1:
            shift = 0
            shifted = ids
        else:
            approx_block = max(1, int(np.ceil(n / n_folds)))
            shift = max(1, int(round(approx_block * 0.5)))
            shift = min(shift, n - 1)
            shifted = ids[shift:] + ids[:shift]

        blocks = np.array_split(shifted, n_folds)
        per_scroll[str(scroll_id)] = {
            "total": n,
            "per_fold_val": [len(b) for b in blocks],
            "shift": int(shift),
        }

        for fold_idx in range(n_folds):
            val_ids = blocks[fold_idx].tolist()
            train_ids = []
            for j in range(n_folds):
                if j != fold_idx:
                    train_ids.extend(blocks[j].tolist())
            folds[str(fold_idx)]["val"].extend(val_ids)
            folds[str(fold_idx)]["train"].extend(train_ids)

    for i in range(n_folds):
        folds[str(i)]["train"].sort()
        folds[str(i)]["val"].sort()

    return {
        "n_folds": n_folds,
        "total_volumes": int(len(df)),
        "split_mode": "shifted_half_block",
        "folds": folds,
        "per_scroll": per_scroll,
    }


def _evaluate_difference(reference_splits: dict, candidate_splits: dict) -> dict:
    n = int(reference_splits["n_folds"])
    ref_sets = [set(reference_splits["folds"][str(i)]["val"]) for i in range(n)]
    cand_sets = [set(candidate_splits["folds"][str(i)]["val"]) for i in range(n)]

    def jaccard(a: set, b: set) -> float:
        union = len(a | b)
        return 1.0 if union == 0 else len(a & b) / union

    def overlap(a: set, b: set) -> float:
        return 0.0 if len(a) == 0 else len(a & b) / len(a)

    best = None
    for perm in permutations(range(n)):
        js = [jaccard(ref_sets[i], cand_sets[perm[i]]) for i in range(n)]
        ovs = [overlap(ref_sets[i], cand_sets[perm[i]]) for i in range(n)]
        mean_j = float(np.mean(js))
        mean_o = float(np.mean(ovs))
        min_j = float(np.min(js))
        if best is None or (mean_j, min_j, mean_o) > (best[0], best[2], best[1]):
            best = (mean_j, mean_o, min_j, perm, js, ovs)

    mean_j, mean_o, min_j, perm, js, ovs = best
    return {
        "aligned_mean_jaccard": mean_j,
        "aligned_mean_overlap_ratio": mean_o,
        "aligned_min_pair_jaccard": min_j,
        "difference_score": 1.0 - mean_j,
        "best_permutation": list(perm),
        "pair_jaccard": [float(v) for v in js],
        "pair_overlap_ratio": [float(v) for v in ovs],
    }


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"train.csv not found: {CSV_PATH}")

    existing_ids = _get_existing_ids()

    # A: 固定 baseline（原始顺序 5-fold）
    baseline_a = generate_kfold_splits(
        csv_path=str(CSV_PATH),
        existing_vol_ids=existing_ids,
        n_folds=N_FOLDS,
    )

    # B: 固定半块偏移（不搜索、不用 seed）
    shifted_b = _generate_halfblock_shifted_from_csv(
        csv_path=CSV_PATH,
        n_folds=N_FOLDS,
        existing_ids=existing_ids,
    )
    metrics = _evaluate_difference(baseline_a, shifted_b)
    shifted_b["reference_mode"] = "contiguous_5fold_baseline_A"
    shifted_b["reference_csv"] = str(CSV_PATH)
    shifted_b["generation"] = "half_block_shift_no_seed_no_search"
    shifted_b["difference_vs_A"] = metrics

    save_kfold_splits(shifted_b, str(OUTPUT_PATH))

    print()
    print("=" * 80)
    print("Shifted 5-Fold B (vs fixed baseline A)")
    print("=" * 80)
    print(f"CSV:          {CSV_PATH}")
    print(f"n_folds:      {N_FOLDS}")
    print("method:       half_block_shift_no_seed_no_search")
    print("-" * 80)
    print(
        f"aligned_mean_jaccard:  {metrics['aligned_mean_jaccard']:.6f} "
        "(越小越不同)"
    )
    print(
        f"aligned_min_pair_jaccard:{metrics['aligned_min_pair_jaccard']:.6f} "
        "(越小越不同)"
    )
    print(
        f"aligned_mean_overlap_ratio:{metrics['aligned_mean_overlap_ratio']:.6f} "
        "(越小越不同)"
    )
    print(f"difference_score:      {metrics['difference_score']:.6f}")
    print(f"best_permutation:      {metrics['best_permutation']}")
    print(f"output:       {OUTPUT_PATH}")
    print("=" * 80)

    # 自检：B 与 A 的一致性评估（应与写入的 metrics 一致）
    check = _evaluate_difference(baseline_a, shifted_b)
    if (
        abs(check["aligned_mean_jaccard"] - metrics["aligned_mean_jaccard"]) > 1e-12
        or abs(
            check["aligned_mean_overlap_ratio"]
            - metrics["aligned_mean_overlap_ratio"]
        )
        > 1e-12
    ):
        raise RuntimeError("Post-save verification mismatch for B vs A metrics.")


if __name__ == "__main__":
    main()
