#!/usr/bin/env python3
"""
Marching Ants - 优化版分离算法

优化:
1. Memory Hoisting - Dijkstra 代价场外提
2. Linear Indexing - 线性化索引统计
3. Projection Caching - 投影预计算
4. 4 核心并行 Dijkstra

依赖:
    pip install dijkstra3d connected-components-3d
"""

import numpy as np
import scipy.ndimage as ndi
import tifffile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import cc3d
import dijkstra3d

# ==================== 配置 ====================
SUBMISSION_DIR = Path("/Users/wzy/Desktop/vesuvius/submission")
OUTPUT_DIR = Path("/Users/wzy/Desktop/vesuvius/marching_ants_output")

# 参数 (完全复刻原作者)
RAYCAST_IOU = 0.1
SPLIT_RANGE = 20
MIN_POINT_LENGTH = 8
SPLIT_2_MAX_TRIAL = 100
SPLIT_2_REMOVE_THR = 0.9
SPLIT_ALL_MAX_DEPTH = 50

# 并行配置
N_WORKERS = 6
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


def split_range(d, min_size=64):
    """将范围 [0, d) 分成多个区间"""
    k = max(1, d // min_size)
    edges = np.linspace(0, d, k + 1, dtype=int)
    edges[-1] = d
    return [(edges[i], edges[i + 1]) for i in range(k)]


def find_different_surface_seed(problem, iou_threshold=0.1):
    """
    检测是否是多层，找到两组种子点

    优化 3: Projection Caching - 预计算所有组件的投影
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

        # 收集所有组件的点
        points = {}  # {comp_id: points_array}
        for i in range(1, ccz.max() + 1):
            p = np.stack(np.where(ccz == i)).T
            if len(p) >= MIN_POINT_LENGTH:
                points[i] = p

        if len(points) <= 1:
            continue

        num = len(points)
        comp_ids = list(points.keys())
        print(f'        found num {num}')

        # 优化 3: 预计算所有组件的投影
        projections = {}
        for cid in comp_ids:
            p = points[cid]
            by = np.bincount(p[:, 0], minlength=h)
            bx = np.bincount(p[:, 1], minlength=w)
            projections[cid] = np.concatenate([by, bx])

        # 遍历所有组件对
        for idx1, cid1 in enumerate(comp_ids):
            if is_multi_surface:
                break
            for cid2 in comp_ids[idx1 + 1:]:
                # 直接使用缓存的投影
                iou = compute_iou_1d(projections[cid1], projections[cid2])
                print(f'          raycast iou: {cid1} {cid2} {iou:.4f}')

                if iou >= iou_threshold:
                    is_multi_surface = True
                    found = {
                        'z': (z1, z2, z),
                        'point1_yx': points[cid1],
                        'point2_yx': points[cid2],
                    }
                    break

    return is_multi_surface, found


def _dijkstra_worker(args):
    """
    单个 Dijkstra 计算的 worker 函数

    Args:
        args: (cost_field, source, endpoints)

    Returns:
        list of paths
    """
    cost_field, source, endpoints = args
    sz, sy, sx = source

    # 计算父节点场
    parent = dijkstra3d.parental_field(
        cost_field,
        source=(sz, sy, sx),
        connectivity=26
    )

    # 找从每个终点到起点的路径
    paths = []
    for (ez, ey, ex) in endpoints:
        path = dijkstra3d.path_from_parents(parent, (ez, ey, ex))
        paths.append(path)

    return paths


def split_problem_to_two(problem, point1_zyx, point2_zyx, is_dilate=True):
    """
    将黏连组件分成两部分

    优化:
    1. Memory Hoisting - cost_field 外提
    2. Linear Indexing - 线性化索引统计
    4. 4 核心并行 Dijkstra
    """
    success = False
    problem = problem.copy()

    D, H, W = problem.shape

    for trial in range(SPLIT_2_MAX_TRIAL):
        # 优化 1: Memory Hoisting - cost_field 只构建一次
        cost_field = np.where(problem, 1.0, 1e6).astype(np.float32)

        # 从 point1 随机采样 8 个起点
        k1 = np.arange(len(point1_zyx))
        np.random.shuffle(k1)
        startpoints = point1_zyx[k1[:8]]

        # 从 point2 随机采样 8 个终点
        k2 = np.arange(len(point2_zyx))
        np.random.shuffle(k2)
        endpoints = point2_zyx[k2[:8]]

        # 优化 4: 4 核心并行 Dijkstra
        # 准备 worker 参数
        worker_args = [
            (cost_field, tuple(sp), endpoints)
            for sp in startpoints
        ]

        all_paths = []

        # 使用进程池并行计算
        # 注意: 对于小任务，进程开销可能超过收益，这里 8 个任务分给 4 核心
        with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
            futures = [executor.submit(_dijkstra_worker, args) for args in worker_args]
            for future in as_completed(futures):
                paths = future.result()
                all_paths.extend(paths)

        path_flat = np.concatenate(all_paths)

        # 检查路径是否经过背景（已断开）
        jump = np.any(~problem[path_flat[:, 0], path_flat[:, 1], path_flat[:, 2]])

        if jump:
            success = True
            separated = cc3d.connected_components(problem)
            return success, separated
        else:
            # 优化 2: Linear Indexing - 使用线性索引 + bincount
            # 将 3D 坐标转为 1D 线性索引
            linear_idx = (path_flat[:, 0].astype(np.int64) * H * W +
                          path_flat[:, 1].astype(np.int64) * W +
                          path_flat[:, 2].astype(np.int64))

            # 统计每个位置出现次数
            cnt_full = np.bincount(linear_idx, minlength=D * H * W)

            # 找出现次数最高的位置
            nonzero_mask = cnt_full > 0
            nonzero_indices = np.where(nonzero_mask)[0]
            nonzero_counts = cnt_full[nonzero_indices]

            # 按频率降序排序
            order = np.argsort(-nonzero_counts)
            sorted_indices = nonzero_indices[order]
            sorted_counts = nonzero_counts[order]

            # 每 10 次输出一次
            if trial % 10 == 0:
                print(f'        cnt {trial}', sorted_counts[:5])

            # 删除高频点（桥）
            threshold = SPLIT_2_REMOVE_THR * sorted_counts[0]
            high_freq_linear = sorted_indices[sorted_counts >= threshold]

            # 转回 3D 坐标
            hz = high_freq_linear // (H * W)
            hy = (high_freq_linear % (H * W)) // W
            hx = high_freq_linear % W

            if not is_dilate:
                problem[hz, hy, hx] = False
            else:
                # 膨胀后删除
                larger = np.zeros_like(problem, dtype=bool)
                larger[hz, hy, hx] = True
                larger = ndi.binary_dilation(
                    larger,
                    structure=np.ones((3, 3, 3), dtype=bool),
                    iterations=1
                )
                problem[larger] = False

    return success, problem


def split_all_surface(problem, result, depth=0, max_depth=SPLIT_ALL_MAX_DEPTH):
    """
    递归分离所有层
    """
    def collecting_and_return():
        result.append(problem)
        return

    print(f'      spliting at depth {depth}')

    if depth >= max_depth:
        return collecting_and_return()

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

    point1_zyx = add_z(found['point1_yx'], found['z'][2])
    point2_zyx = add_z(found['point2_yx'], found['z'][2])

    s, solved = split_problem_to_two(
        problem,
        point1_zyx,
        point2_zyx,
        is_dilate=True
    )

    if not s:
        return collecting_and_return()

    split_all_surface(solved == 1, result, depth + 1, max_depth)
    split_all_surface(solved == 2, result, depth + 1, max_depth)


def process_volume(vol_id):
    """处理单个样本"""
    print("=" * 70)
    print(f"Processing: {vol_id}")
    print("=" * 70)

    pred_path = SUBMISSION_DIR / f"{vol_id}.tif"
    pred = tifffile.imread(pred_path)
    pred_binary = (pred > 0).astype(bool)

    print(f"  Shape: {pred_binary.shape}")
    print(f"  Foreground: {pred_binary.sum():,} voxels")

    cc = cc3d.connected_components(pred_binary)
    stats = cc3d.statistics(cc)
    voxel_counts = stats['voxel_counts']

    print(f"  3D Components: {cc.max()}")
    print(f"  Sizes: {voxel_counts[1:6]}...")

    all_solved = []

    for comp_id in range(1, cc.max() + 1):
        comp_size = voxel_counts[comp_id]
        if comp_size < 1000:
            continue

        print(f"\n  === Component {comp_id}: {comp_size:,} voxels ===")

        bbox = stats['bounding_boxes'][comp_id]
        zs, ys, xs = bbox
        z1, z2 = zs.start, zs.stop
        y1, y2 = ys.start, ys.stop
        x1, x2 = xs.start, xs.stop

        problem = (cc == comp_id)[z1:z2, y1:y2, x1:x2]
        print(f"    Bbox: z[{z1}:{z2}], y[{y1}:{y2}], x[{x1}:{x2}]")

        solved = []
        split_all_surface(problem, solved, depth=0, max_depth=SPLIT_ALL_MAX_DEPTH)

        print(f"\n    → Split into {len(solved)} surfaces")

        for i, s in enumerate(solved):
            print(f'      surface {i}: {s.sum():,} voxels')
            all_solved.append({
                'comp_id': comp_id,
                'surface_id': i,
                'mask': s,
                'offset': (z1, y1, x1),
            })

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
    print(f"Marching Ants - 优化版 ({N_WORKERS}核并行)")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 自动获取全部样本
    tif_files = sorted(SUBMISSION_DIR.glob("*.tif"))
    vol_ids = [f.stem for f in tif_files]
    print(f"Found {len(vol_ids)} samples\n")

    results = []
    for vol_id in vol_ids:
        n = process_volume(vol_id)
        results.append((vol_id, n))

    # 汇总
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for vol_id, n in results:
        print(f"  {vol_id}: {n} surfaces")
    print(f"\nOutput: {OUTPUT_DIR}")


if __name__ == "__main__":
    # Windows/macOS 需要这个保护
    mp.set_start_method('spawn', force=True)
    main()
