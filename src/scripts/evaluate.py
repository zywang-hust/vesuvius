#!/usr/bin/env python3
"""
评估脚本 - 上采样到320³原始分辨率评估

流程:
1. 加载160³模型输入
2. 推理得到160³预测
3. 上采样到320³
4. 与320³原始label对比评分
5. 串行评分，实时输出每个样本得分和累计平均
"""

import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from core.models import build_model
from data.dataset import split_sequential


# ==================== 配置 ====================
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/segresnetds_f32_nearest_1230_2049/checkpoints/epoch_203_dice_0.5297.ckpt"
DATA_DIR = "/root/lanyun-tmp/kaggle/data/npy_160_nearest"  # 160³模型输入
RAW_LABEL_DIR = "/root/lanyun-tmp/kaggle/data/raw/train_labels"  # 320³原始label
EVAL_SIZE = 320  # 上采样到320³评估
THRESHOLD = 0.5
NUM_SAMPLES = 50  # 随机评估的样本数
RANDOM_SEED = 42
EDT_THREADS = 8
# ==============================================


def compute_metrics(pred_bin: np.ndarray, label: np.ndarray, vol_id: str) -> dict:
    """计算单个样本的所有指标"""
    valid = (label != 2)
    pred_masked = (pred_bin > 0) & valid
    label_bin = (label == 1)

    results = {"vol_id": vol_id}

    try:
        # 1. TopoScore - 需要反转: FG=0, BG=1
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except Exception as e:
        results["topo"] = 0.0

    try:
        # 2. Surface Dice
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except Exception as e:
        results["surface"] = 0.0

    try:
        # 3. VOI
        voi_report = compute_voi_metrics(
            pred_masked.astype(np.uint8),
            label_bin.astype(np.uint8),
            connectivity=26,
            use_union_mask=True,
            score_transform="one_over_one_plus",
            alpha=0.3,
        )
        results["voi"] = voi_report.voi_score
    except Exception as e:
        results["voi"] = 0.0

    # 4. Dice
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    # 5. Score
    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]

    return results


def print_header():
    print("\n" + "=" * 120)
    print(f"{'#':<4} {'Vol ID':<20} {'Dice':>8} {'Topo':>8} {'Surface':>8} {'VOI':>8} {'Score':>8} | {'Avg Dice':>9} {'Avg Score':>10}")
    print("=" * 120)


def print_result(idx: int, r: dict, avg_dice: float, avg_score: float):
    print(f"{idx:<4} {r['vol_id']:<20} {r['dice']:8.4f} {r['topo']:8.4f} {r['surface']:8.4f} {r['voi']:8.4f} {r['score']:8.4f} | {avg_dice:9.4f} {avg_score:10.4f}")


def main():
    print(f"\n{'='*60}")
    print("Evaluation - Upsample to 320³")
    print(f"{'='*60}")
    print(f"Checkpoint:  {CHECKPOINT}")
    print(f"Model Input: {DATA_DIR} (160³)")
    print(f"Raw Labels:  {RAW_LABEL_DIR} (320³)")
    print(f"Eval Size:   {EVAL_SIZE}³")
    print(f"Threshold:   {THRESHOLD}")
    print(f"Samples:     {NUM_SAMPLES} (random)")
    print(f"Seed:        {RANDOM_SEED}")
    print(f"{'='*60}")

    # 设置随机种子
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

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
    print("Model loaded.")

    # 加载数据路径
    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Total validation samples: {len(val_images)}")

    # 随机抽取样本
    if NUM_SAMPLES < len(val_images):
        indices = random.sample(range(len(val_images)), NUM_SAMPLES)
        val_images = [val_images[i] for i in indices]
        val_labels = [val_labels[i] for i in indices]
    print(f"Evaluating {len(val_images)} samples...")

    # 串行评估
    print_header()

    all_results = []
    sum_dice = 0.0
    sum_score = 0.0

    with torch.no_grad():
        for idx, (img_path, _) in enumerate(zip(val_images, val_labels), start=1):
            vol_id = Path(img_path).stem

            # 1. 读取160³ image
            image = np.load(img_path).astype(np.float32)
            image_t = torch.from_numpy(image).unsqueeze(0).cuda()

            # 2. 推理得到160³预测
            logits = model(image_t)
            if isinstance(logits, list):
                logits = logits[0]

            prob = torch.softmax(logits, dim=1)[:, 1:2]  # (1, 1, 160, 160, 160)

            # 4. 读取原始label（尺寸可能是320³或256³）
            import tifffile
            raw_label_path = Path(RAW_LABEL_DIR) / f"{vol_id}.tif"
            label = tifffile.imread(raw_label_path).astype(np.uint8)

            # 3. 上采样到原始label的尺寸
            label_size = label.shape[0]
            prob_up = F.interpolate(prob, size=(label_size, label_size, label_size), mode='trilinear', align_corners=False)
            pred_bin = (prob_up[0, 0].cpu().numpy() > THRESHOLD).astype(np.uint8)

            # 5. 计算指标
            results = compute_metrics(pred_bin, label, vol_id)
            all_results.append(results)

            # 6. 更新累计
            sum_dice += results["dice"]
            sum_score += results["score"]
            avg_dice = sum_dice / idx
            avg_score = sum_score / idx

            # 7. 实时输出
            print_result(idx, results, avg_dice, avg_score)

    # 最终汇总
    print("=" * 120)
    print(f"\nFinal Results ({len(all_results)} samples):")
    print(f"  Avg Dice:         {np.mean([r['dice'] for r in all_results]):.4f}")
    print(f"  Avg TopoScore:    {np.mean([r['topo'] for r in all_results]):.4f}")
    print(f"  Avg Surface Dice: {np.mean([r['surface'] for r in all_results]):.4f}")
    print(f"  Avg VOI Score:    {np.mean([r['voi'] for r in all_results]):.4f}")
    print(f"  Avg Score:        {np.mean([r['score'] for r in all_results]):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
