#!/usr/bin/env python3
"""
Sheetness 后处理评估脚本

流程:
1. 随机抽取 20 个验证集样本
2. 对每个样本推理（无TTA）→ 保存 prob_map 到本地
3. 计算 baseline 分数 和 sheetness 后处理分数
4. 每完成一个样本立即输出对比

参考: inference_patch.py, postprocess_eval.py
"""

import sys
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.ndimage import generate_binary_structure

sys.path.insert(0, str(Path(__file__).parent.parent))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from core.models import build_model
from data.dataset import split_sequential
from postprocess.sheetness import compute_sheetness_multiscale

# ============================================================
# 配置
# ============================================================
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/segresnetds_patch160_f32_b4x8x1_0111_0624/checkpoints/last.ckpt"
DATA_DIR = "/root/lanyun-tmp/kaggle/data/npy_160_nearest"
OUTPUT_DIR = Path("/root/lanyun-tmp/kaggle/outputs/sheetness_eval")
PROB_CACHE_DIR = OUTPUT_DIR / "prob_cache"

# 评估配置
NUM_SAMPLES = 20          # 随机抽取样本数
RANDOM_SEED = 42          # 随机种子
THRESHOLD = 0.5           # 二值化阈值
EDT_THREADS = 8           # Surface Dice EDT 线程数

# ============================================================
# Sheetness 参数（待调优）
# ============================================================
SHEETNESS_CONFIGS = [
    # 配置名, sigmas, alpha, gamma, mode
    {"name": "baseline", "enabled": False},
    {"name": "sheet_s1.0_1.5_2.0_mul", "enabled": True,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5, "mode": "multiply"},
    {"name": "sheet_s0.5_1.0_1.5_mul", "enabled": True,
     "sigmas": [0.5, 1.0, 1.5], "alpha": 0.5, "gamma": 0.5, "mode": "multiply"},
    {"name": "sheet_s1.0_1.5_2.0_gate", "enabled": True,
     "sigmas": [1.0, 1.5, 2.0], "alpha": 0.5, "gamma": 0.5, "mode": "soft_gate"},
]


# ============================================================
# 工具函数
# ============================================================
def apply_sheetness(prob: np.ndarray, config: dict) -> np.ndarray:
    """应用 sheetness 后处理"""
    if not config.get("enabled", False):
        return prob

    # 计算多尺度 sheetness
    sheetness = compute_sheetness_multiscale(
        prob,
        sigmas=config["sigmas"],
        alpha=config["alpha"],
        gamma=config["gamma"],
        bright_on_dark=True,
    )

    # 归一化
    if sheetness.max() > 0:
        sheetness_norm = sheetness / sheetness.max()
    else:
        sheetness_norm = sheetness

    # 融合模式
    mode = config.get("mode", "multiply")
    if mode == "multiply":
        enhanced = prob * sheetness_norm
    elif mode == "soft_gate":
        gate = np.clip(sheetness_norm * 2, 0, 1)
        enhanced = prob * gate
    elif mode == "weighted":
        weight = config.get("weight", 0.5)
        enhanced = weight * sheetness_norm + (1 - weight) * prob
    else:
        enhanced = prob

    return enhanced


def compute_all_metrics(pred_bin: np.ndarray, label: np.ndarray) -> dict:
    """计算所有指标"""
    # 预处理
    valid = (label != 2)
    label_bin = (label == 1)
    pred_masked = pred_bin.astype(bool) & valid

    results = {}

    # 1. Dice
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    # 2. Surface Dice (加速版)
    try:
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except Exception as e:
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
    except Exception as e:
        results["voi"] = 0.0
        results["voi_merge"] = np.nan
        results["voi_split"] = np.nan

    # 4. TopoScore
    try:
        # TopoScore 需要反转（计算背景的拓扑）
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except Exception as e:
        results["topo"] = 0.0

    # 5. Final Score
    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]

    # 6. 前景比例
    results["fg_ratio"] = pred_masked.sum() / valid.sum() if valid.sum() > 0 else 0

    return results


def print_comparison(vol_id: str, baseline: dict, sheetness_results: dict):
    """打印单个样本的对比结果"""
    print(f"\n{'─'*70}")
    print(f"📊 {vol_id}")
    print(f"{'─'*70}")

    # 表头
    header = f"{'Config':<30} {'Score':>8} {'Topo':>8} {'Surface':>8} {'VOI':>8} {'Dice':>8}"
    print(header)
    print("─" * 70)

    # Baseline
    b = baseline
    print(f"{'baseline':<30} {b['score']:>8.4f} {b['topo']:>8.4f} {b['surface']:>8.4f} {b['voi']:>8.4f} {b['dice']:>8.4f}")

    # Sheetness configs
    for name, metrics in sheetness_results.items():
        m = metrics
        delta = m['score'] - b['score']
        delta_str = f"({delta:+.4f})" if delta != 0 else ""
        print(f"{name:<30} {m['score']:>8.4f} {m['topo']:>8.4f} {m['surface']:>8.4f} {m['voi']:>8.4f} {m['dice']:>8.4f} {delta_str}")


def main():
    timestamp = datetime.now().strftime("%m%d_%H%M")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("🔬 Sheetness Postprocessing Evaluation")
    print(f"{'='*70}")
    print(f"Checkpoint: {Path(CHECKPOINT).name}")
    print(f"Data: {DATA_DIR}")
    print(f"Samples: {NUM_SAMPLES} (random seed={RANDOM_SEED})")
    print(f"Threshold: {THRESHOLD}")
    print(f"Configs to test: {len(SHEETNESS_CONFIGS)}")

    # 加载模型
    print("\n📥 Loading model...")
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    hparams = checkpoint.get('hyper_parameters', {})

    model = build_model(
        name='segresnetds',
        in_channels=1,
        out_channels=2,
        init_filters=hparams.get('init_filters', 32),
        dropout_prob=hparams.get('dropout_prob', 0.0),
    )

    state_dict = {k.replace('model.', ''): v
                  for k, v in checkpoint['state_dict'].items()
                  if k.startswith('model.')}
    model.load_state_dict(state_dict)
    model.eval().cuda()
    print("✓ Model loaded")

    # 获取验证集并随机抽样
    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Total validation samples: {len(val_images)}")

    random.seed(RANDOM_SEED)
    indices = random.sample(range(len(val_images)), min(NUM_SAMPLES, len(val_images)))
    selected_images = [val_images[i] for i in indices]
    selected_labels = [val_labels[i] for i in indices]
    print(f"Selected {len(selected_images)} samples for evaluation")

    # 存储所有结果
    all_results = []

    print(f"\n{'='*70}")
    print("🚀 Starting evaluation...")
    print(f"{'='*70}")

    # 逐样本处理
    for idx, (img_path, lbl_path) in enumerate(zip(selected_images, selected_labels)):
        vol_id = Path(img_path).stem
        print(f"\n[{idx+1}/{len(selected_images)}] Processing {vol_id}...")

        # Step 1: 推理（或从缓存加载）
        prob_cache_path = PROB_CACHE_DIR / f"{vol_id}_prob.npy"

        if prob_cache_path.exists():
            print(f"  ⏩ Loading cached prob_map...")
            prob = np.load(prob_cache_path)
        else:
            print(f"  🔮 Running inference...")
            image = np.load(img_path).astype(np.float32)

            with torch.no_grad():
                image_t = torch.from_numpy(image).unsqueeze(0).cuda()
                logits = model(image_t)
                if isinstance(logits, list):
                    logits = logits[0]
                prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

            # 保存缓存
            np.save(prob_cache_path, prob.astype(np.float16))
            print(f"  💾 Saved prob_map to cache")

        # 加载 label
        label = np.load(lbl_path).astype(np.uint8)
        if label.ndim == 4:
            label = label[0]

        # Step 2: 计算 baseline 分数
        pred_baseline = (prob > THRESHOLD).astype(np.uint8)
        baseline_metrics = compute_all_metrics(pred_baseline, label)

        # Step 3: 计算各 sheetness 配置的分数
        sheetness_results = {}

        for config in SHEETNESS_CONFIGS:
            if not config.get("enabled", False):
                continue

            config_name = config["name"]

            # 应用 sheetness
            enhanced = apply_sheetness(prob, config)
            pred_sheet = (enhanced > THRESHOLD).astype(np.uint8)

            # 计算指标
            metrics = compute_all_metrics(pred_sheet, label)
            sheetness_results[config_name] = metrics

        # Step 4: 立即输出对比
        print_comparison(vol_id, baseline_metrics, sheetness_results)

        # 记录结果
        baseline_metrics["vol_id"] = vol_id
        baseline_metrics["config"] = "baseline"
        all_results.append(baseline_metrics)

        for config_name, metrics in sheetness_results.items():
            metrics["vol_id"] = vol_id
            metrics["config"] = config_name
            all_results.append(metrics)

        # 清理显存
        torch.cuda.empty_cache()

    # 汇总统计
    print(f"\n{'='*70}")
    print("📈 Summary Statistics")
    print(f"{'='*70}")

    df = pd.DataFrame(all_results)

    summary = df.groupby('config').agg({
        'score': ['mean', 'std'],
        'topo': 'mean',
        'surface': 'mean',
        'voi': 'mean',
        'dice': 'mean',
    }).round(4)

    # 展平列名
    summary.columns = ['_'.join(col).strip('_') for col in summary.columns]
    summary = summary.sort_values('score_mean', ascending=False)

    print("\nAverage metrics by config:")
    print(summary.to_string())

    # 保存结果
    csv_path = OUTPUT_DIR / f"sheetness_eval_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved detailed results to: {csv_path}")

    summary_path = OUTPUT_DIR / f"sheetness_summary_{timestamp}.csv"
    summary.to_csv(summary_path)
    print(f"💾 Saved summary to: {summary_path}")

    # 最佳配置
    best_config = summary.index[0]
    best_score = summary.loc[best_config, 'score_mean']
    baseline_score = summary.loc['baseline', 'score_mean'] if 'baseline' in summary.index else 0

    print(f"\n{'='*70}")
    print(f"🏆 Best config: {best_config}")
    print(f"   Score: {best_score:.4f} (baseline: {baseline_score:.4f}, Δ={best_score-baseline_score:+.4f})")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
