#!/usr/bin/env python3
"""
评估脚本 - 混合加速方案

核心改进:
- 在 EVAL_SIZE 分辨率下评估，与 inference.py 保持一致
- 将模型预测上采样到评估尺寸，消除分辨率 bias

指标计算:
- TopoScore: 官方 topometrics
- Surface Dice: EDT 加速版 (edt 包 8线程)
- VOI: 官方 topometrics

并行策略:
- 8 进程并行处理样本
- 每个进程内 EDT 使用 8 线程
"""

import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count, get_context

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from topometrics import TopoScore, compute_voi_metrics
from core.metrics import compute_surface_dice_fast, compute_dice
from core.models import build_model
from data.dataset import split_sequential


# ==================== 配置 ====================
CHECKPOINT = "/root/lanyun-tmp/kaggle/src/logs/segresnetds_160_tversky03_ce_1226_0334/checkpoints/epoch_192_dice_0.5667.ckpt"
DATA_DIR = "/root/lanyun-tmp/kaggle/data/npy_160"  # SegResNetDS在160³训练
EVAL_SIZE = 160  # 160³分辨率评估
LABEL_DIR = "/root/lanyun-tmp/kaggle/data/npy_160"
THRESHOLD = 0.5  # 评测threshold
NUM_WORKERS = 8
EDT_THREADS = 8
# ==============================================


def compute_metrics_single(args):
    """
    计算单个样本的所有指标 (用于多进程)

    TopoScore + VOI: 官方 topometrics
    Surface Dice: EDT 加速版
    """
    vol_id, pred_bin, label = args

    # 预处理
    valid = (label != 2)
    pred_masked = (pred_bin > 0) & valid
    label_bin = (label == 1)

    results = {"vol_id": vol_id}

    try:
        # 1. TopoScore (官方) - 需要反转: FG=0, BG=1
        topo_pr = (~pred_masked).astype(np.uint8)
        topo_gt = (~label_bin).astype(np.uint8)
        topo_report = TopoScore.compute(topo_pr, topo_gt, dims=(0, 1, 2))
        results["topo"] = topo_report.toposcore
    except Exception as e:
        print(f"[{vol_id}] TopoScore error: {e}")
        results["topo"] = 0.0

    try:
        # 2. Surface Dice (EDT 加速)
        results["surface"] = compute_surface_dice_fast(
            pred_masked.astype(bool),
            label_bin.astype(bool),
            tolerance=2.0,
            edt_threads=EDT_THREADS,
        )
    except Exception as e:
        print(f"[{vol_id}] SurfaceDice error: {e}")
        results["surface"] = 0.0

    try:
        # 3. VOI (官方)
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
        print(f"[{vol_id}] VOI error: {e}")
        results["voi"] = 0.0

    # 4. Dice (简单计算)
    results["dice"] = compute_dice(pred_masked, label, ignore_label=2)

    # 5. Score
    results["score"] = 0.30 * results["topo"] + 0.35 * results["surface"] + 0.35 * results["voi"]

    return results


def main():
    print(f"\n{'='*60}")
    print("Evaluation (Hybrid Acceleration)")
    print(f"{'='*60}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Model Input: {DATA_DIR} (160³)")
    print(f"Eval Size: {EVAL_SIZE}³")
    print(f"Threshold: {THRESHOLD}")
    print(f"Workers: {NUM_WORKERS}, EDT threads: {EDT_THREADS}")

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

    # 加载数据路径
    _, _, val_images, val_labels = split_sequential(DATA_DIR, val_ratio=0.2)
    print(f"Validation samples: {len(val_images)}")

    # GPU 推理
    print(f"\nInference (160³)...")
    predictions = []

    with torch.no_grad():
        for img_path, _ in tqdm(zip(val_images, val_labels), total=len(val_images), desc="Inference"):
            vol_id = Path(img_path).stem

            # 读取 160³ image
            image = np.load(img_path).astype(np.float32)
            image_t = torch.from_numpy(image).unsqueeze(0).cuda()

            logits = model(image_t)
            if isinstance(logits, list):
                logits = logits[0]

            # 160³输入，直接计算prob（无需上采样）
            prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
            pred_bin = (prob > THRESHOLD).astype(np.uint8)

            # 读取 160³ label
            label_path = Path(LABEL_DIR) / "labels" / f"{vol_id}.npy"
            label = np.load(label_path).astype(np.uint8).squeeze()

            predictions.append((vol_id, pred_bin, label))

    # 多进程计算指标
    print(f"\nComputing metrics (parallel, {NUM_WORKERS} workers, {EDT_THREADS} EDT threads)...")
    results = []

    ctx = get_context('fork')
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as executor:
        futures = {executor.submit(compute_metrics_single, p): i for i, p in enumerate(predictions)}

        for future in tqdm(as_completed(futures), total=len(futures), desc="Metrics"):
            results.append(future.result())

    # 汇总
    topo_list = [r["topo"] for r in results]
    surface_list = [r["surface"] for r in results]
    voi_list = [r["voi"] for r in results]
    dice_list = [r["dice"] for r in results]
    score_list = [r["score"] for r in results]

    topo = np.mean(topo_list)
    surface = np.mean(surface_list)
    voi = np.mean(voi_list)
    dice = np.mean(dice_list)
    score = np.mean(score_list)

    # 输出结果
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Dice:         {dice:.4f}")
    print(f"TopoScore:    {topo:.4f}")
    print(f"Surface Dice: {surface:.4f}")
    print(f"VOI Score:    {voi:.4f}")
    print(f"{'-'*60}")
    print(f"Score = 0.30×{topo:.4f} + 0.35×{surface:.4f} + 0.35×{voi:.4f}")
    print(f"      = {score:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
