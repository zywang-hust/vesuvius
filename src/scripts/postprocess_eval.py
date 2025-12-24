#!/usr/bin/env python3
"""
后处理评估脚本 - 测试不同后处理参数对拓扑指标的影响

后处理方案:
1. 移除小连通分量 (min_size)
2. 形态学开运算 (opening_iter)

基于 diagnose.py，复用其并行计算框架
"""

import sys
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy import ndimage
from scipy.ndimage import binary_opening, generate_binary_structure

sys.path.insert(0, str(Path(__file__).parent.parent))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from core.models import build_model
from data.dataset import split_sequential


# ==================== 配置 ====================
CHECKPOINT = "/root/lanyun-tmp/kaggle/src/logs/segresnetds_160_ds3_lr1e3_1217_0149/checkpoints/epoch_170_dice_0.7556.ckpt"
DATA_DIR = "/root/lanyun-tmp/kaggle/data/npy_160"
OUTPUT_DIR = Path("/root/lanyun-tmp/kaggle/outputs/postprocess_eval")
THRESHOLD = 0.5
NUM_WORKERS = 8
EDT_THREADS = 10

# 后处理参数搜索空间
POSTPROCESS_CONFIGS = [
    {"name": "baseline", "min_size": 0, "opening_iter": 0},
    # 只移除小分量
    {"name": "rm_small_100", "min_size": 100, "opening_iter": 0},
    {"name": "rm_small_500", "min_size": 500, "opening_iter": 0},

    # 只开运算
    {"name": "opening_1", "min_size": 0, "opening_iter": 1},
    # 组合
    {"name": "combo_100_1", "min_size": 100, "opening_iter": 1},
    {"name": "combo_500_1", "min_size": 500, "opening_iter": 1},
]
# ==============================================


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """移除小于 min_size 的连通分量"""
    if min_size <= 0:
        return mask

    struct = generate_binary_structure(3, 3)  # 26-连通
    labeled, n_components = ndimage.label(mask, structure=struct)

    if n_components == 0:
        return mask

    # 计算每个分量的大小
    component_sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))

    # 找出要保留的分量
    mask_clean = mask.copy()
    for i, size in enumerate(component_sizes):
        if size < min_size:
            mask_clean[labeled == (i + 1)] = 0

    return mask_clean


def apply_opening(mask: np.ndarray, iterations: int) -> np.ndarray:
    """形态学开运算（断开薄连接）"""
    if iterations <= 0:
        return mask

    struct = generate_binary_structure(3, 1)  # 6-连通（更激进地断开）
    return binary_opening(mask, structure=struct, iterations=iterations).astype(mask.dtype)


def postprocess(mask: np.ndarray, min_size: int = 0, opening_iter: int = 0) -> np.ndarray:
    """组合后处理"""
    # Step 1: 开运算（先断开薄连接）
    if opening_iter > 0:
        mask = apply_opening(mask, opening_iter)

    # Step 2: 移除小分量
    if min_size > 0:
        mask = remove_small_components(mask, min_size)

    return mask


def compute_metrics_with_postprocess(args):
    """计算单个样本的指标（带后处理）"""
    vol_id, pred_bin, label, pp_config = args

    # 预处理
    valid = (label != 2)
    label_bin = (label == 1)

    # 应用后处理
    pred_pp = postprocess(
        pred_bin,
        min_size=pp_config["min_size"],
        opening_iter=pp_config["opening_iter"]
    )
    pred_masked = (pred_pp > 0) & valid

    results = {
        "vol_id": vol_id,
        "config": pp_config["name"],
    }

    # 1. TopoScore
    try:
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except:
        results["topo"] = 0.0

    # 2. Surface Dice
    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except:
        results["surface"] = 0.0

    # 3. VOI
    try:
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8),
            label_bin.astype(np.uint8),
            connectivity=26,
            use_union_mask=True,
            score_transform="one_over_one_plus",
            alpha=0.3,
        )
        results["voi"] = voi_report.voi_score
        results["voi_merge"] = voi_report.voi_merge
        results["voi_split"] = voi_report.voi_split
    except:
        results["voi"] = 0.0
        results["voi_merge"] = np.nan
        results["voi_split"] = np.nan

    # 4. Dice
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    # 5. 连通分量数
    try:
        struct = generate_binary_structure(3, 3)
        _, n_cc_pred = ndimage.label(pred_masked, structure=struct)
        _, n_cc_gt = ndimage.label(label_bin, structure=struct)
        results["n_cc_pred"] = n_cc_pred
        results["n_cc_gt"] = n_cc_gt
    except:
        results["n_cc_pred"] = np.nan
        results["n_cc_gt"] = np.nan

    # 6. Final Score
    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]

    return results


def main():
    timestamp = datetime.now().strftime("%m%d_%H%M")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("后处理参数搜索 (Postprocess Evaluation)")
    print(f"{'='*60}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Threshold: {THRESHOLD}")
    print(f"测试配置数: {len(POSTPROCESS_CONFIGS)}")

    # 加载模型
    print("\nLoading model...")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', 32),
        dropout_prob=hparams.get('dropout_prob', 0.2),
    )

    state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval().cuda()

    # 加载数据
    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Validation samples: {len(val_images)}")

    # GPU 推理（只做一次）
    print("\nInference (one-time)...")
    raw_predictions = []
    with torch.no_grad():
        for img_path, lbl_path in tqdm(zip(val_images, val_labels), total=len(val_images), desc="Inference"):
            vol_id = Path(img_path).stem
            image = np.load(img_path).astype(np.float32)
            label = np.load(lbl_path).astype(np.uint8).squeeze()

            image_t = torch.from_numpy(image).unsqueeze(0).cuda()
            logits = model(image_t)
            # SegResNetDS 返回 list，取第一个（原分辨率输出）
            if isinstance(logits, list):
                logits = logits[0]
            prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
            pred_bin = (prob > THRESHOLD).astype(np.uint8)

            raw_predictions.append((vol_id, pred_bin, label))

    # 对每个配置评估
    all_results = []

    for pp_config in POSTPROCESS_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Testing: {pp_config['name']}")
        print(f"  min_size={pp_config['min_size']}, opening_iter={pp_config['opening_iter']}")

        # 准备任务
        tasks = [(vol_id, pred_bin, label, pp_config)
                 for vol_id, pred_bin, label in raw_predictions]

        results = []
        ctx = get_context('fork')
        with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:
            futures = {executor.submit(compute_metrics_with_postprocess, t): i
                      for i, t in enumerate(tasks)}

            for future in tqdm(as_completed(futures), total=len(futures),
                             desc=f"Eval {pp_config['name']}", leave=False):
                results.append(future.result())

        all_results.extend(results)

        # 打印该配置的汇总
        df_config = pd.DataFrame(results)
        print(f"  Results:")
        print(f"    Dice:         {df_config['dice'].mean():.4f}")
        print(f"    Surface Dice: {df_config['surface'].mean():.4f}")
        print(f"    VOI Score:    {df_config['voi'].mean():.4f}")
        print(f"    TopoScore:    {df_config['topo'].mean():.4f}")
        print(f"    Final Score:  {df_config['score'].mean():.4f}")
        print(f"    Avg CC pred:  {df_config['n_cc_pred'].mean():.1f}")

    # 保存所有结果
    df_all = pd.DataFrame(all_results)
    csv_path = OUTPUT_DIR / f"postprocess_search_{timestamp}.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"\nSaved all results to: {csv_path}")

    # 生成汇总表
    print(f"\n{'='*60}")
    print("汇总对比")
    print(f"{'='*60}")

    summary = df_all.groupby('config').agg({
        'dice': 'mean',
        'surface': 'mean',
        'voi': 'mean',
        'topo': 'mean',
        'score': 'mean',
        'n_cc_pred': 'mean',
        'voi_merge': 'mean',
        'voi_split': 'mean',
    }).round(4)

    # 按 score 排序
    summary = summary.sort_values('score', ascending=False)

    print(summary.to_string())

    # 保存汇总
    summary_path = OUTPUT_DIR / f"postprocess_summary_{timestamp}.csv"
    summary.to_csv(summary_path)
    print(f"\nSaved summary to: {summary_path}")

    # 找出最佳配置
    best_config = summary.index[0]
    best_score = summary.loc[best_config, 'score']
    baseline_score = summary.loc['baseline', 'score'] if 'baseline' in summary.index else 0

    print(f"\n{'='*60}")
    print(f"最佳配置: {best_config}")
    print(f"最佳分数: {best_score:.4f}")
    print(f"相比 baseline 提升: {(best_score - baseline_score)*100:.2f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
