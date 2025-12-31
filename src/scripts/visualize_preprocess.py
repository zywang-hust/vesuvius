"""
可视化预处理结果

对比原始数据 vs 下采样后的数据（image + label）
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tifffile

# ==================== 配置 ====================
RAW_DIR = Path("../data/raw")
PROCESSED_DIR = Path("../data/npy_160_nearest")
OUTPUT_DIR = Path("../visualizations/preprocess")
NUM_SAMPLES = 3  # 可视化的样本数
SLICES = [80, 100, 120]  # 要可视化的切片位置（在160³中）
# =============================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw(vol_id):
    """加载原始TIF"""
    img = tifffile.imread(RAW_DIR / "train_images" / f"{vol_id}.tif").astype(np.float32) / 255.0
    lbl = tifffile.imread(RAW_DIR / "train_labels" / f"{vol_id}.tif").astype(np.uint8)
    return img, lbl

def load_processed(vol_id):
    """加载处理后的NPY"""
    img = np.load(PROCESSED_DIR / "images" / f"{vol_id}.npy")[0]  # 去掉channel维度
    lbl = np.load(PROCESSED_DIR / "labels" / f"{vol_id}.npy")[0]
    return img, lbl

def visualize_sample(vol_id, slice_idx=80):
    """可视化单个样本的对比"""
    # 加载数据
    raw_img, raw_lbl = load_raw(vol_id)
    proc_img, proc_lbl = load_processed(vol_id)

    raw_size = raw_img.shape[0]
    proc_size = proc_img.shape[0]

    # 计算原始数据对应的切片位置
    raw_slice = int(slice_idx * raw_size / proc_size)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(f"{vol_id} | Raw: {raw_size}³ → Processed: {proc_size}³ | Slice: raw[{raw_slice}] vs proc[{slice_idx}]", fontsize=12)

    # Row 1: 原始数据
    axes[0, 0].imshow(raw_img[raw_slice], cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title(f"Raw Image [{raw_slice}]")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(raw_lbl[raw_slice], cmap='tab10', vmin=0, vmax=2)
    axes[0, 1].set_title(f"Raw Label [{raw_slice}]")
    axes[0, 1].axis('off')

    # 原始数据直方图
    axes[0, 2].hist(raw_img.flatten(), bins=100, alpha=0.7)
    axes[0, 2].set_title("Raw Image Histogram")
    axes[0, 2].set_xlim(0, 1)

    # 原始标签分布
    unique, counts = np.unique(raw_lbl, return_counts=True)
    axes[0, 3].bar([str(u) for u in unique], counts)
    axes[0, 3].set_title("Raw Label Distribution")

    # Row 2: 处理后数据
    axes[1, 0].imshow(proc_img[slice_idx], cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title(f"Processed Image [{slice_idx}]")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(proc_lbl[slice_idx], cmap='tab10', vmin=0, vmax=2)
    axes[1, 1].set_title(f"Processed Label [{slice_idx}]")
    axes[1, 1].axis('off')

    # 处理后直方图
    axes[1, 2].hist(proc_img.flatten(), bins=100, alpha=0.7, color='orange')
    axes[1, 2].set_title("Processed Image Histogram")
    axes[1, 2].set_xlim(0, 1)

    # 处理后标签分布
    unique, counts = np.unique(proc_lbl, return_counts=True)
    axes[1, 3].bar([str(u) for u in unique], counts, color='orange')
    axes[1, 3].set_title("Processed Label Distribution")

    plt.tight_layout()

    out_path = OUTPUT_DIR / f"{vol_id}_slice{slice_idx}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")

def main():
    print("="*60)
    print("Visualize Preprocessing Results")
    print("="*60)
    print(f"Raw:       {RAW_DIR}")
    print(f"Processed: {PROCESSED_DIR}")
    print(f"Output:    {OUTPUT_DIR}")
    print("="*60)

    # 获取处理后的样本ID
    proc_files = sorted((PROCESSED_DIR / "images").glob("*.npy"))
    if not proc_files:
        print("No processed files found!")
        return

    vol_ids = [f.stem for f in proc_files[:NUM_SAMPLES]]
    print(f"Samples: {vol_ids}")

    for vol_id in vol_ids:
        for slice_idx in SLICES:
            try:
                visualize_sample(vol_id, slice_idx)
            except Exception as e:
                print(f"Error {vol_id} slice {slice_idx}: {e}")

    print(f"\nDone! Check: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
