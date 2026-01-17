#!/usr/bin/env python3
"""
Marching Ants - 完整分离算法

完全对齐 hengck23 的实现:
1. find_different_surface_seed() - 检测多层
2. split_problem_to_two() - Dijkstra找桥+删除
3. split_all_surface() - 递归分离

依赖:
    pip install dijkstra3d connected-components-3d
"""

import numpy as np
import scipy.ndimage as ndi
import tifffile
from pathlib import Path

import cc3d
import dijkstra3d

# ==================== 配置 ====================
# 测试两个样本
TEST_VOL_IDS = ["1004283650", "1006462223"]

SUBMISSION_DIR = Path("/Users/wzy/Desktop/vesuvius/submission")
OUTPUT_DIR = Path("/Users/wzy/Desktop/vesuvius/marching_ants_output")

# 参数 (完全复刻原作者)
RAYCAST_IOU = 0.1
SPLIT_RANGE = 20
MIN_POINT_LENGTH = 8
SPLIT_2_MAX_TRIAL = 100
SPLIT_2_REMOVE_THR = 0.9
SPLIT_ALL_MAX_DEPTH = 50
# =============================================


def add_z(point_yx, z):
    """将 z 坐标添加到 yx 点集"""
    return np.concatenate([
        np.full((len(point_yx), 1), fill_value=z, dtype=point_yx.dtype),
        point_yx,
    ], -1)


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
    """将范围 [0, d) 分成多个区间"""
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

        point = [None]  # bg placeholder
        for i in range(1, ccz.max() + 1):
            p = np.stack(np.where(ccz == i)).T
            if len(p) >= MIN_POINT_LENGTH:
                point.append(p)

        if len(point) <= 1:
            continue

        num = len(point)
        print(f'        found num {num}')

        for i1 in range(1, num):
            if is_multi_surface:
                break
            for i2 in range(i1 + 1, num):
                iou = do_ray_casting(point[i1], point[i2], h, w)
                print(f'          raycast iou: {i1} {i2} {iou:.4f}')
                if iou >= iou_threshold:
                    is_multi_surface = True
                    found = {
                        'z': (z1, z2, z),
                        'point1_yx': point[i1],
                        'point2_yx': point[i2],
                    }
                    break

    return is_multi_surface, found


def split_problem_to_two(problem, point1_zyx, point2_zyx, is_dilate=True):
    """
    将黏连组件分成两部分

    完全对齐原作者实现:
    1. 从 point1 随机采样起点
    2. Dijkstra 计算父节点场
    3. 从 point2 随机采样终点
    4. 找所有路径
    5. 统计路径经过的公共点（桥）
    6. 如果路径经过背景 → 已断开
    7. 否则删除高频点，重试
    """
    success = False
    problem = problem.copy()

    for trial in range(SPLIT_2_MAX_TRIAL):
        path = []

        # 从 point1 随机采样 8 个起点
        k1 = np.arange(len(point1_zyx))
        np.random.shuffle(k1)
        startpoint = point1_zyx[k1[:8]]

        for (sz, sy, sx) in startpoint:
            # Dijkstra 父节点场
            # 前景权重=1，背景权重=1e6（相当于不可通行）
            parent = dijkstra3d.parental_field(
                np.where(problem, 1.0, 1e6).astype(np.float32),
                source=(sz, sy, sx),
                connectivity=26
            )

            # 从 point2 随机采样 8 个终点
            k2 = np.arange(len(point2_zyx))
            np.random.shuffle(k2)
            endpoint = point2_zyx[k2[:8]]

            # 找从每个终点到起点的路径
            path.extend([
                dijkstra3d.path_from_parents(parent, (ez, ey, ex))
                for (ez, ey, ex) in endpoint
            ])

        path_flat = np.concatenate(path)

        # 检查路径是否经过背景（已断开）
        jump = np.any(~problem[path_flat[:, 0], path_flat[:, 1], path_flat[:, 2]])

        if jump:
            # 已断开，用 cc3d 分离
            success = True
            separated = cc3d.connected_components(problem)
            return success, separated
        else:
            # 统计路径经过的公共点
            uniq, cnt = np.unique(path_flat, axis=0, return_counts=True)
            order = np.argsort(-cnt)  # 按频率降序
            uniq = uniq[order]
            cnt = cnt[order]
            print(f'        cnt {trial}', cnt[:5])

            # 删除高频点（桥）
            threshold = SPLIT_2_REMOVE_THR * cnt.max()
            u = uniq[cnt >= threshold]

            if not is_dilate:
                # 直接删除
                problem[u[:, 0], u[:, 1], u[:, 2]] = False
            else:
                # 膨胀后删除（加速断开）
                larger = np.zeros_like(problem, dtype=bool)
                larger[u[:, 0], u[:, 1], u[:, 2]] = True
                larger = ndi.morphology.binary_dilation(
                    larger,
                    structure=np.ones((3, 3, 3), dtype=bool),
                    iterations=1
                )
                problem[larger] = False

    return success, problem


def split_all_surface(problem, result, depth=0, max_depth=SPLIT_ALL_MAX_DEPTH):
    """
    递归分离所有层

    完全对齐原作者实现
    """
    def collecting_and_return():
        result.append(problem)
        return

    print(f'      spliting at depth {depth}')

    if depth >= max_depth:
        return collecting_and_return()

    # 检测是否多层
    is_multi_surface, found = find_different_surface_seed(
        problem,
        iou_threshold=RAYCAST_IOU,
    )

    if not is_multi_surface:
        return collecting_and_return()

    print(f'      is_multi_surface: True')
    print(f'        z: {found["z"]}')
    print(f'        point1_yx: {len(found["point1_yx"])}')
    print(f'        point2_yx: {len(found["point2_yx"])}')

    # 添加 z 坐标
    point1_zyx = add_z(found['point1_yx'], found['z'][2])
    point2_zyx = add_z(found['point2_yx'], found['z'][2])

    # 分离
    s, solved = split_problem_to_two(
        problem,
        point1_zyx,
        point2_zyx,
        is_dilate=True
    )

    if not s:
        return collecting_and_return()

    # 递归处理两部分
    split_all_surface(solved == 1, result, depth + 1, max_depth)
    split_all_surface(solved == 2, result, depth + 1, max_depth)


def process_volume(vol_id):
    """处理单个样本"""
    print("=" * 70)
    print(f"Processing: {vol_id}")
    print("=" * 70)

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
    print(f"  Sizes: {voxel_counts[1:6]}...")  # 前5个

    # 对每个较大的组件进行分离
    all_solved = []

    for comp_id in range(1, cc.max() + 1):
        comp_size = voxel_counts[comp_id]
        if comp_size < 1000:
            continue

        print(f"\n  === Component {comp_id}: {comp_size:,} voxels ===")

        # 提取并裁剪到 bounding box
        bbox = stats['bounding_boxes'][comp_id]
        zs, ys, xs = bbox
        z1, z2 = zs.start, zs.stop
        y1, y2 = ys.start, ys.stop
        x1, x2 = xs.start, xs.stop

        problem = (cc == comp_id)[z1:z2, y1:y2, x1:x2]
        print(f"    Bbox: z[{z1}:{z2}], y[{y1}:{y2}], x[{x1}:{x2}]")

        # 递归分离
        solved = []
        split_all_surface(problem, solved, depth=0, max_depth=SPLIT_ALL_MAX_DEPTH)

        print(f"\n    → Split into {len(solved)} surfaces")

        # 记录结果
        for i, s in enumerate(solved):
            print(f'      surface {i}: {s.sum():,} voxels')
            all_solved.append({
                'comp_id': comp_id,
                'surface_id': i,
                'mask': s,
                'offset': (z1, y1, x1),
            })

    # 保存结果: 每个 surface 不同标签
    output = np.zeros_like(pred, dtype=np.uint8)
    label = 1

    for item in all_solved:
        z1, y1, x1 = item['offset']
        mask = item['mask']
        dz, dy, dx = mask.shape

        output[z1:z1+dz, y1:y1+dy, x1:x1+dx][mask] = label
        label += 1

    out_path = OUTPUT_DIR / f"{vol_id}_split.tif"
    tifffile.imwrite(str(out_path), output)

    n_surfaces = label - 1
    print(f"\n  Total surfaces: {n_surfaces}")
    print(f"  Output: {out_path}")

    return n_surfaces


def main():
    print("=" * 70)
    print("Marching Ants - 完整分离算法")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for vol_id in TEST_VOL_IDS:
        process_volume(vol_id)
        print("\n")

    print("=" * 70)
    print("Done!")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
