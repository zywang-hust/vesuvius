#!/usr/bin/env python3
"""
Marching Ants - 检测方法验证

只验证 find_different_surface_seed() 检测是否有效

依赖:
    pip install connected-components-3d
"""

import numpy as np
import tifffile
from pathlib import Path

import cc3d

# ==================== 配置 ====================
SUBMISSION_DIR = Path("/Users/wzy/Desktop/vesuvius/submission")
OUTPUT_DIR = Path("/Users/wzy/Desktop/vesuvius/marching_ants_output")

# 参数 (完全复刻原作者)
RAYCAST_IOU = 0.1
SPLIT_RANGE = 20
MIN_POINT_LENGTH = 8
# =============================================


def compute_iou_1d(x1, x2):
    """计算两个 1D 数组的 IOU"""
    x1 = x1 != 0
    x2 = x2 != 0
    inter = (x1 & x2).sum()
    union = (x1 | x2).sum()
    return inter / (union + 1e-6)


def do_ray_casting(point1, point2, h, w):
    """
    Ray Casting IOU 测试

    计算两组点在 y/x 轴投影的 IOU
    高 IOU = 投影重叠 = 不同层（垂直叠加）
    """
    by1 = np.bincount(point1[:, 0], minlength=h)
    by2 = np.bincount(point2[:, 0], minlength=h)
    bx1 = np.bincount(point1[:, 1], minlength=w)
    bx2 = np.bincount(point2[:, 1], minlength=w)

    iou = compute_iou_1d(
        np.concatenate([by1, bx1]),
        np.concatenate([by2, bx2]),
    )
    return iou


def split_range(d, min_size=64):
    k = max(1, d // min_size)
    edges = np.linspace(0, d, k + 1, dtype=int)
    edges[-1] = d
    return [(edges[i], edges[i + 1]) for i in range(k)]


def find_different_surface_seed(problem, iou_threshold=0.1):
    """
    检测是否是多层，找到两组种子点
    """
    d, h, w = problem.shape
    split = split_range(d, min_size=SPLIT_RANGE)

    is_multi_surface = False
    found = None

    for z1, z2 in split:
        if is_multi_surface:
            break

        z = (z1 + z2) // 2
        ccz = cc3d.connected_components(problem[z])

        point = [None]
        for i in range(1, ccz.max() + 1):
            p = np.stack(np.where(ccz == i)).T
            if len(p) >= MIN_POINT_LENGTH:
                point.append(p)

        if len(point) <= 1:
            continue

        num = len(point)
        print(f'    z={z}: found {num} 2D components')

        for i1 in range(1, num):
            if is_multi_surface:
                break
            for i2 in range(i1 + 1, num):
                iou = do_ray_casting(point[i1], point[i2], h, w)
                print(f'      raycast iou ({i1}, {i2}): {iou:.4f}', end='')
                if iou >= iou_threshold:
                    print(' → MULTI-SURFACE')
                    is_multi_surface = True
                    found = {
                        'z': (z1, z2, z),
                        'point1_yx': point[i1],
                        'point2_yx': point[i2],
                    }
                    break
                else:
                    print()

    return is_multi_surface, found


def process_volume(vol_id):
    """处理单个样本"""
    print("=" * 60)
    print(f"Processing: {vol_id}")
    print("=" * 60)

    # 加载
    pred_path = SUBMISSION_DIR / f"{vol_id}.tif"
    pred = tifffile.imread(pred_path)
    pred_binary = (pred > 0).astype(bool)

    print(f"  Shape: {pred_binary.shape}")
    print(f"  Foreground: {pred_binary.sum():,} voxels")

    # 找 3D 连通组件
    cc = cc3d.connected_components(pred_binary)
    stats = cc3d.statistics(cc)
    voxel_counts = stats['voxel_counts']

    print(f"  3D Components: {cc.max()}")

    # 输出: 黏连组件标记为 1
    merged_mask = np.zeros_like(pred, dtype=np.uint8)
    merged_comp_ids = []

    for comp_id in range(1, cc.max() + 1):
        comp_size = voxel_counts[comp_id]
        if comp_size < 1000:
            continue

        # 提取并裁剪
        bbox = stats['bounding_boxes'][comp_id]
        zs, ys, xs = bbox
        z1, z2 = zs.start, zs.stop
        y1, y2 = ys.start, ys.stop
        x1, x2 = xs.start, xs.stop

        problem = (cc == comp_id)[z1:z2, y1:y2, x1:x2]

        # 检测
        is_multi, found = find_different_surface_seed(problem, iou_threshold=RAYCAST_IOU)

        if is_multi:
            merged_comp_ids.append(comp_id)
            merged_mask[cc == comp_id] = 1
            print(f"  Component {comp_id} ({comp_size:,} vx): ✗ MERGED")
        else:
            print(f"  Component {comp_id} ({comp_size:,} vx): ✓ OK")

    # 保存黏连组件 tif
    out_path = OUTPUT_DIR / f"{vol_id}_merged.tif"
    tifffile.imwrite(str(out_path), merged_mask)

    merged_pct = merged_mask.sum() / pred_binary.sum() * 100 if pred_binary.sum() > 0 else 0
    print(f"  → Merged: {len(merged_comp_ids)} components, {merged_mask.sum():,} voxels ({merged_pct:.1f}%)")

    return {
        'vol_id': vol_id,
        'n_merged': len(merged_comp_ids),
        'merged_voxels': merged_mask.sum(),
        'merged_pct': merged_pct,
    }


def main():
    print("=" * 70)
    print("Marching Ants - 批量检测")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 找所有样本
    tif_files = sorted(SUBMISSION_DIR.glob("*.tif"))
    print(f"Found {len(tif_files)} files\n")

    results = []
    for tif_path in tif_files:
        vol_id = tif_path.stem
        result = process_volume(vol_id)
        results.append(result)
        print()

    # 汇总
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for r in results:
        status = "⚠️ MERGED" if r['n_merged'] > 0 else "✓ Clean"
        print(f"  {r['vol_id']}: {status} ({r['n_merged']} comp, {r['merged_pct']:.1f}%)")

    n_with_merged = sum(1 for r in results if r['n_merged'] > 0)
    print(f"\nTotal: {n_with_merged}/{len(results)} volumes have merged components")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
