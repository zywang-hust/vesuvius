"""
导出验证集预测结果用于 3D 查看 - 后处理对比版
- 5 个样本
- 对比: baseline, rm500, rm500+closing
- 上采样到原始分辨率 (320³)
- 保存为 TIFF，打包成 zip
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import tifffile
from scipy.ndimage import zoom, label, binary_closing, generate_binary_structure
import zipfile
import shutil
import random

from monai.networks.nets import SegResNetDS
from data.dataset import split_sequential

# 配置
CHECKPOINT = "/root/lanyun-tmp/kaggle/logs/segresnetds_dicefocal_160_0102_1117/checkpoints/epoch_263_dice_0.5398.ckpt"
DATA_DIR = Path("/root/lanyun-tmp/kaggle/data/npy_160")
RAW_DIR = Path("/root/lanyun-tmp/kaggle/data/raw")
OUT_DIR = Path("/root/lanyun-tmp/kaggle/export_3d_view")
OUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
DEVICE = "cuda"
N_SAMPLES = 5
SEED = 42

# 后处理参数
RM_SMALL_SIZE = 500  # 移除小于此体素数的连通分量
CLOSING_ITER = 1     # 闭运算迭代次数


def load_model():
    model = SegResNetDS(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        init_filters=32,
        dsdepth=3,
    )
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model


def predict_single(model, image):
    """batch=1 推理"""
    with torch.no_grad():
        x = torch.from_numpy(image).float().unsqueeze(0).to(DEVICE)
        logits = model(x)
        if isinstance(logits, list):
            logits = logits[0]
        prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
    return prob


def remove_small_components(mask, min_size):
    """移除小于 min_size 体素的连通分量"""
    labeled, num_features = label(mask)
    if num_features == 0:
        return mask

    # 计算每个分量的大小
    component_sizes = np.bincount(labeled.ravel())
    # 创建过滤 mask (component_sizes[0] 是背景)
    too_small = component_sizes < min_size
    too_small[0] = False  # 不移除背景

    # 应用过滤
    remove_mask = too_small[labeled]
    result = mask.copy()
    result[remove_mask] = 0
    return result


def apply_closing(mask, iterations=1):
    """应用 3D 形态学闭运算"""
    struct = generate_binary_structure(3, 1)  # 6-连通
    return binary_closing(mask, structure=struct, iterations=iterations).astype(np.uint8)


def main():
    print("Loading model...")
    model = load_model()

    # 获取验证集
    _, _, val_imgs, val_lbls = split_sequential(str(DATA_DIR))
    val_ids = [Path(p).stem for p in val_imgs]

    # 随机选择 5 个样本
    random.seed(SEED)
    selected_ids = random.sample(val_ids, min(N_SAMPLES, len(val_ids)))
    print(f"Selected {len(selected_ids)} samples: {selected_ids}")

    # 创建临时目录
    tmp_dir = OUT_DIR / "tmp_export"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    for i, vol_id in enumerate(selected_ids):
        print(f"\n[{i+1}/{len(selected_ids)}] Processing {vol_id}...")

        # 创建样本目录
        sample_dir = tmp_dir / vol_id
        sample_dir.mkdir(parents=True)

        # 加载 160³ 数据
        image_160 = np.load(DATA_DIR / "images" / f"{vol_id}.npy")  # (1, 160, 160, 160)
        label_160 = np.load(DATA_DIR / "labels" / f"{vol_id}.npy")

        # 推理
        prob = predict_single(model, image_160)
        pred_baseline = (prob > THRESHOLD).astype(np.uint8)

        # 后处理变体 (在 160³ 分辨率做)
        pred_rm500 = remove_small_components(pred_baseline, RM_SMALL_SIZE)
        pred_rm500_closing = apply_closing(pred_rm500, CLOSING_ITER)

        # 统计
        print(f"  baseline:     {pred_baseline.sum():,} voxels")
        print(f"  rm500:        {pred_rm500.sum():,} voxels (removed {pred_baseline.sum() - pred_rm500.sum():,})")
        print(f"  rm500+close:  {pred_rm500_closing.sum():,} voxels")

        # 上采样到 320³
        scale = 320 / 160
        pred_baseline_320 = zoom(pred_baseline, scale, order=0)
        pred_rm500_320 = zoom(pred_rm500, scale, order=0)
        pred_rm500_closing_320 = zoom(pred_rm500_closing, scale, order=0)
        label_320 = zoom(label_160[0], scale, order=0)

        # 加载原始 raw image
        raw_img_path = RAW_DIR / "train_images" / f"{vol_id}.tif"
        raw_lbl_path = RAW_DIR / "train_masks" / f"{vol_id}.tif"

        if raw_img_path.exists():
            raw_img = tifffile.imread(raw_img_path)
            tifffile.imwrite(sample_dir / "image_raw.tif", raw_img)

        if raw_lbl_path.exists():
            raw_lbl = tifffile.imread(raw_lbl_path)
            tifffile.imwrite(sample_dir / "label_gt.tif", raw_lbl)

        # 保存 3 个预测变体
        tifffile.imwrite(sample_dir / "pred_baseline.tif", pred_baseline_320.astype(np.uint8))
        tifffile.imwrite(sample_dir / "pred_rm500.tif", pred_rm500_320.astype(np.uint8))
        tifffile.imwrite(sample_dir / "pred_rm500_closing.tif", pred_rm500_closing_320.astype(np.uint8))

        # 清理 GPU 显存
        torch.cuda.empty_cache()

    # 打包为 zip
    zip_path = OUT_DIR / "postprocess_comparison.zip"
    print(f"\nCreating zip: {zip_path}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for sample_dir in tmp_dir.iterdir():
            if sample_dir.is_dir():
                for f in sample_dir.iterdir():
                    arcname = f"{sample_dir.name}/{f.name}"
                    zf.write(f, arcname)

    # 清理临时目录
    shutil.rmtree(tmp_dir)

    print(f"\nDone! Zip saved to: {zip_path}")
    print(f"Size: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"\n每个样本包含:")
    print(f"  - image_raw.tif        : 原始 CT")
    print(f"  - label_gt.tif         : GT 标签")
    print(f"  - pred_baseline.tif    : 原始预测 (threshold={THRESHOLD})")
    print(f"  - pred_rm500.tif       : rm_small({RM_SMALL_SIZE})")
    print(f"  - pred_rm500_closing.tif : rm_small + closing(iter={CLOSING_ITER})")


if __name__ == "__main__":
    main()
