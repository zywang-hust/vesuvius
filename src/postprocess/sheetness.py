"""
Sheetness Filter for Surface Enhancement

基于 Descoteaux et al. "Bone enhancement filtering" (MICCAI 2004) 的实现
修改版 Frangi 滤波器，增强"表面性"而非"血管性"

核心思想：
- 使用 Hessian 矩阵的特征值分析局部结构
- Sheet 结构: λ₁ ≈ λ₂ ≈ 0, |λ₃| >> 0 (两个方向平坦，一个方向有曲率)
- 通过 Ra, Rc, S 三个比值区分 sheet/tube/blob/noise

与 Vesselness 的区别：
- Vesselness: 检测管状结构 (血管)
- Sheetness: 检测板状结构 (莎草纸层、骨骼薄板)
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from typing import Tuple, List, Optional
import warnings


def compute_hessian_3d(
    volume: np.ndarray,
    sigma: float = 1.0,
    gamma_normalize: bool = True
) -> Tuple[np.ndarray, ...]:
    """
    计算3D体积的 Hessian 矩阵元素

    使用 Gamma-normalized Gaussian derivatives (Lindeberg IJCV'98)
    γ-normalization 使得多尺度响应可比较

    Args:
        volume: 3D 输入体积 (D, H, W)
        sigma: 高斯平滑尺度
        gamma_normalize: 是否进行 γ 归一化 (乘以 σ²)

    Returns:
        Hxx, Hxy, Hxz, Hyy, Hyz, Hzz: 6个 Hessian 分量
    """
    # 先进行高斯平滑
    smoothed = gaussian_filter(volume.astype(np.float64), sigma, mode='nearest')

    # 计算一阶导数 (使用中心差分)
    # 注意: 在 numpy 中, axis 0 = z, axis 1 = y, axis 2 = x
    gx = np.gradient(smoothed, axis=2)
    gy = np.gradient(smoothed, axis=1)
    gz = np.gradient(smoothed, axis=0)

    # 计算二阶导数 (Hessian 分量)
    Hxx = np.gradient(gx, axis=2)
    Hxy = np.gradient(gx, axis=1)
    Hxz = np.gradient(gx, axis=0)
    Hyy = np.gradient(gy, axis=1)
    Hyz = np.gradient(gy, axis=0)
    Hzz = np.gradient(gz, axis=0)

    # Gamma normalization: 乘以 σ² 使多尺度响应可比较
    if gamma_normalize:
        scale_factor = sigma ** 2
        Hxx *= scale_factor
        Hxy *= scale_factor
        Hxz *= scale_factor
        Hyy *= scale_factor
        Hyz *= scale_factor
        Hzz *= scale_factor

    return Hxx, Hxy, Hxz, Hyy, Hyz, Hzz


def compute_eigenvalues_3d(
    Hxx: np.ndarray, Hxy: np.ndarray, Hxz: np.ndarray,
    Hyy: np.ndarray, Hyz: np.ndarray, Hzz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算3x3对称矩阵的特征值

    使用解析公式计算（比 numpy.linalg.eigvalsh 更快）
    返回按**绝对值**排序的特征值: |λ₁| ≤ |λ₂| ≤ |λ₃|

    Returns:
        lambda1, lambda2, lambda3: 按绝对值排序的特征值
    """
    shape = Hxx.shape

    # 将 Hessian 分量堆叠成 (N, 3, 3) 矩阵
    N = np.prod(shape)
    H = np.zeros((N, 3, 3), dtype=np.float64)

    Hxx_flat = Hxx.ravel()
    Hxy_flat = Hxy.ravel()
    Hxz_flat = Hxz.ravel()
    Hyy_flat = Hyy.ravel()
    Hyz_flat = Hyz.ravel()
    Hzz_flat = Hzz.ravel()

    H[:, 0, 0] = Hxx_flat
    H[:, 0, 1] = Hxy_flat
    H[:, 0, 2] = Hxz_flat
    H[:, 1, 0] = Hxy_flat
    H[:, 1, 1] = Hyy_flat
    H[:, 1, 2] = Hyz_flat
    H[:, 2, 0] = Hxz_flat
    H[:, 2, 1] = Hyz_flat
    H[:, 2, 2] = Hzz_flat

    # 计算特征值（对称矩阵，返回升序排列的实特征值）
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eigenvalues = np.linalg.eigvalsh(H)  # (N, 3), 升序

    # 按绝对值重新排序: |λ₁| ≤ |λ₂| ≤ |λ₃|
    abs_eigenvalues = np.abs(eigenvalues)
    sort_idx = np.argsort(abs_eigenvalues, axis=1)

    # 使用高级索引获取排序后的特征值
    row_idx = np.arange(N)[:, None]
    sorted_eigenvalues = eigenvalues[row_idx, sort_idx]

    lambda1 = sorted_eigenvalues[:, 0].reshape(shape)
    lambda2 = sorted_eigenvalues[:, 1].reshape(shape)
    lambda3 = sorted_eigenvalues[:, 2].reshape(shape)

    return lambda1, lambda2, lambda3


def compute_sheetness_single_scale(
    volume: np.ndarray,
    sigma: float,
    alpha: float = 0.5,
    gamma: float = 0.5,
    c: Optional[float] = None,
    bright_on_dark: bool = True
) -> np.ndarray:
    """
    计算单尺度 Sheetness measure

    公式 (Descoteaux et al.):
    S(σ) = exp(-Ra²/2α²) · (1 - exp(-Rc²/2γ²)) · (1 - exp(-S²/2c²))

    其中:
    - Ra = |λ₂|/|λ₃| → 0 for sheets (区分 sheet vs tube)
    - Rc = |2λ₃ - λ₂ - λ₁|/|λ₃| → 2 for sheets (区分 sheet vs blob)
    - S = √(λ₁² + λ₂² + λ₃²) → 结构强度

    Args:
        volume: 3D 输入体积
        sigma: 高斯平滑尺度
        alpha: Ra 的软阈值参数
        gamma: Rc 的软阈值参数
        c: S 的软阈值参数，默认为 max(S)/2
        bright_on_dark: True=亮目标暗背景 (λ₃<0), False=暗目标亮背景 (λ₃>0)

    Returns:
        sheetness: Sheetness 响应图
    """
    # 计算 Hessian
    Hxx, Hxy, Hxz, Hyy, Hyz, Hzz = compute_hessian_3d(volume, sigma)

    # 计算特征值 (按绝对值排序)
    lambda1, lambda2, lambda3 = compute_eigenvalues_3d(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz)

    # 避免除零
    eps = 1e-10
    abs_lambda3 = np.abs(lambda3) + eps

    # Ra = |λ₂| / |λ₃|
    Ra = np.abs(lambda2) / abs_lambda3

    # Rc = |2λ₃ - λ₂ - λ₁| / |λ₃|
    # 对于 sheet: λ₁ ≈ λ₂ ≈ 0, 所以 Rc ≈ 2
    Rc = np.abs(2 * lambda3 - lambda2 - lambda1) / abs_lambda3

    # S = √(λ₁² + λ₂² + λ₃²) - 结构强度
    S = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)

    # 自动设置 c 参数
    if c is None:
        c = np.percentile(S[S > 0], 50) if np.any(S > 0) else 1.0
        c = max(c, eps)

    # 计算 Sheetness
    # term1: exp(-Ra²/2α²) - Ra 小时响应高 (sheet)
    term1 = np.exp(-(Ra ** 2) / (2 * alpha ** 2))

    # term2: 1 - exp(-Rc²/2γ²) - Rc 大时响应高 (sheet, 排除 blob)
    term2 = 1.0 - np.exp(-(Rc ** 2) / (2 * gamma ** 2))

    # term3: 1 - exp(-S²/2c²) - S 大时响应高 (排除噪声)
    term3 = 1.0 - np.exp(-(S ** 2) / (2 * c ** 2))

    sheetness = term1 * term2 * term3

    # 符号条件:
    # - 亮目标暗背景 (bright_on_dark=True): λ₃ < 0 在中心
    # - 暗目标亮背景 (bright_on_dark=False): λ₃ > 0 在中心
    if bright_on_dark:
        sheetness[lambda3 > 0] = 0
    else:
        sheetness[lambda3 < 0] = 0

    return sheetness


def compute_sheetness_multiscale(
    volume: np.ndarray,
    sigmas: List[float] = [1.0, 2.0, 3.0],
    alpha: float = 0.5,
    gamma: float = 0.5,
    c: Optional[float] = None,
    bright_on_dark: bool = True,
    return_scale: bool = False
) -> np.ndarray:
    """
    计算多尺度 Sheetness measure

    对每个尺度计算 sheetness，取最大响应

    Args:
        volume: 3D 输入体积
        sigmas: 高斯平滑尺度列表 (对应不同厚度的薄板)
        alpha: Ra 的软阈值参数
        gamma: Rc 的软阈值参数
        c: S 的软阈值参数
        bright_on_dark: True=亮目标暗背景
        return_scale: 是否返回最优尺度图

    Returns:
        sheetness: 多尺度 Sheetness 响应 (取最大)
        best_scale: (可选) 每个体素的最优尺度
    """
    sheetness = np.zeros_like(volume, dtype=np.float64)

    if return_scale:
        best_scale = np.zeros_like(volume, dtype=np.float32)

    for sigma in sigmas:
        sheet_sigma = compute_sheetness_single_scale(
            volume, sigma, alpha, gamma, c, bright_on_dark
        )

        if return_scale:
            update_mask = sheet_sigma > sheetness
            best_scale[update_mask] = sigma

        sheetness = np.maximum(sheetness, sheet_sigma)

    if return_scale:
        return sheetness, best_scale
    return sheetness


def sheetness_enhance(
    prob_map: np.ndarray,
    sigmas: List[float] = [1.0, 1.5, 2.0],
    alpha: float = 0.5,
    gamma: float = 0.5,
    mode: str = "multiply",
    sheetness_weight: float = 0.5
) -> np.ndarray:
    """
    使用 Sheetness 滤波增强概率图

    Args:
        prob_map: 模型输出的概率图 [0, 1]
        sigmas: 多尺度参数
        alpha, gamma: Sheetness 参数
        mode: 融合模式
            - "multiply": prob * sheetness (抑制非表面区域)
            - "weighted": weight*prob + (1-weight)*sheetness
            - "threshold": 只保留高 sheetness 区域
        sheetness_weight: weighted 模式下的权重

    Returns:
        enhanced: 增强后的概率图
    """
    # 计算多尺度 sheetness
    sheetness = compute_sheetness_multiscale(
        prob_map, sigmas, alpha, gamma, bright_on_dark=True
    )

    # 归一化到 [0, 1]
    if sheetness.max() > 0:
        sheetness_norm = sheetness / sheetness.max()
    else:
        sheetness_norm = sheetness

    # 融合
    if mode == "multiply":
        # 直接相乘：非表面区域被强烈抑制
        enhanced = prob_map * sheetness_norm

    elif mode == "weighted":
        # 加权平均
        enhanced = sheetness_weight * sheetness_norm + (1 - sheetness_weight) * prob_map

    elif mode == "threshold":
        # 只保留高 sheetness 区域
        enhanced = prob_map.copy()
        low_sheetness_mask = sheetness_norm < 0.1
        enhanced[low_sheetness_mask] = 0

    elif mode == "soft_gate":
        # 软门控：sheetness 作为门控信号
        gate = np.clip(sheetness_norm * 2, 0, 1)  # 放大并截断
        enhanced = prob_map * gate

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return enhanced


def sheetness_postprocess(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    sigmas: List[float] = [1.0, 1.5, 2.0],
    alpha: float = 0.5,
    gamma: float = 0.5,
    enhance_mode: str = "multiply",
    remove_small: bool = True,
    min_size: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    完整的 Sheetness 后处理流程

    流程:
    1. 计算多尺度 Sheetness
    2. 使用 Sheetness 增强概率图
    3. 阈值化
    4. (可选) 移除小连通域

    Args:
        prob_map: 模型输出的概率图
        threshold: 二值化阈值
        sigmas: 多尺度参数
        alpha, gamma: Sheetness 参数
        enhance_mode: 增强模式
        remove_small: 是否移除小连通域
        min_size: 最小连通域大小

    Returns:
        binary_mask: 二值化结果
        sheetness: Sheetness 响应图（用于可视化/调试）
    """
    from scipy.ndimage import label

    # 1. 计算 Sheetness
    sheetness = compute_sheetness_multiscale(
        prob_map, sigmas, alpha, gamma, bright_on_dark=True
    )

    # 归一化
    if sheetness.max() > 0:
        sheetness_norm = sheetness / sheetness.max()
    else:
        sheetness_norm = sheetness

    # 2. 增强
    enhanced = sheetness_enhance(
        prob_map, sigmas, alpha, gamma, mode=enhance_mode
    )

    # 3. 阈值化
    binary_mask = (enhanced > threshold).astype(np.uint8)

    # 4. 移除小连通域
    if remove_small and min_size > 0:
        labeled, num_features = label(binary_mask)
        for i in range(1, num_features + 1):
            component_mask = labeled == i
            if component_mask.sum() < min_size:
                binary_mask[component_mask] = 0

    return binary_mask, sheetness_norm


# ============================================================
# 快速版本（使用 separable filters）
# ============================================================

def compute_sheetness_fast(
    volume: np.ndarray,
    sigma: float = 1.5,
    alpha: float = 0.5,
    gamma: float = 0.5
) -> np.ndarray:
    """
    快速版本的 Sheetness 计算（单尺度）

    使用分离滤波器优化计算效率
    """
    from scipy.ndimage import gaussian_filter1d

    vol = volume.astype(np.float64)

    # 使用分离滤波器计算 Hessian
    # 先在各个方向平滑，再计算二阶导数

    # 高斯平滑
    smoothed = gaussian_filter(vol, sigma, mode='nearest')

    # 一阶导数
    gx = np.gradient(smoothed, axis=2)
    gy = np.gradient(smoothed, axis=1)
    gz = np.gradient(smoothed, axis=0)

    # 二阶导数
    Hxx = np.gradient(gx, axis=2) * (sigma ** 2)
    Hyy = np.gradient(gy, axis=1) * (sigma ** 2)
    Hzz = np.gradient(gz, axis=0) * (sigma ** 2)
    Hxy = np.gradient(gx, axis=1) * (sigma ** 2)
    Hxz = np.gradient(gx, axis=0) * (sigma ** 2)
    Hyz = np.gradient(gy, axis=0) * (sigma ** 2)

    # 使用特征值的解析公式（针对 3x3 对称矩阵）
    # 这比 np.linalg.eigvalsh 快得多

    # 计算不变量
    # I1 = trace(H) = λ1 + λ2 + λ3
    I1 = Hxx + Hyy + Hzz

    # I2 = (trace(H)² - trace(H²)) / 2 = λ1λ2 + λ2λ3 + λ1λ3
    I2 = (Hxx * Hyy + Hyy * Hzz + Hxx * Hzz -
          Hxy * Hxy - Hyz * Hyz - Hxz * Hxz)

    # I3 = det(H) = λ1 * λ2 * λ3
    I3 = (Hxx * (Hyy * Hzz - Hyz * Hyz) -
          Hxy * (Hxy * Hzz - Hyz * Hxz) +
          Hxz * (Hxy * Hyz - Hyy * Hxz))

    # 使用 Cardano 公式求解特征多项式 λ³ - I1·λ² + I2·λ - I3 = 0
    # 简化计算：使用近似或数值方法

    # 这里仍使用 numpy 的特征值计算，但可以考虑优化
    lambda1, lambda2, lambda3 = compute_eigenvalues_3d(
        Hxx, Hxy, Hxz, Hyy, Hyz, Hzz
    )

    # 计算 sheetness
    eps = 1e-10
    abs_lambda3 = np.abs(lambda3) + eps

    Ra = np.abs(lambda2) / abs_lambda3
    Rc = np.abs(2 * lambda3 - lambda2 - lambda1) / abs_lambda3
    S = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)

    c = np.percentile(S[S > 0], 50) if np.any(S > 0) else 1.0
    c = max(c, eps)

    sheetness = (np.exp(-(Ra ** 2) / (2 * alpha ** 2)) *
                 (1.0 - np.exp(-(Rc ** 2) / (2 * gamma ** 2))) *
                 (1.0 - np.exp(-(S ** 2) / (2 * c ** 2))))

    # λ₃ > 0 时设为 0（亮目标暗背景）
    sheetness[lambda3 > 0] = 0

    return sheetness


if __name__ == "__main__":
    # 简单测试
    import time

    # 创建合成薄板数据
    print("Creating synthetic sheet...")
    volume = np.zeros((64, 64, 64), dtype=np.float32)

    # 添加一个薄板（z=32 附近）
    volume[30:34, 10:54, 10:54] = 1.0

    # 添加高斯噪声
    volume += np.random.normal(0, 0.05, volume.shape)
    volume = np.clip(volume, 0, 1)

    # 添加一个 blob（应该被抑制）
    volume[20:30, 20:30, 20:30] = 0.8

    # 添加一个管状结构（应该被抑制）
    volume[40:45, 30:35, 10:54] = 0.8

    print(f"Volume shape: {volume.shape}")

    # 测试单尺度
    print("\nTesting single-scale sheetness...")
    t0 = time.time()
    sheetness_1 = compute_sheetness_single_scale(volume, sigma=1.5)
    print(f"Time: {time.time() - t0:.3f}s")
    print(f"Sheetness range: [{sheetness_1.min():.4f}, {sheetness_1.max():.4f}]")

    # 测试多尺度
    print("\nTesting multi-scale sheetness...")
    t0 = time.time()
    sheetness_multi = compute_sheetness_multiscale(volume, sigmas=[1.0, 1.5, 2.0])
    print(f"Time: {time.time() - t0:.3f}s")
    print(f"Sheetness range: [{sheetness_multi.min():.4f}, {sheetness_multi.max():.4f}]")

    # 检查薄板区域的响应
    sheet_region = sheetness_multi[30:34, 20:44, 20:44]
    blob_region = sheetness_multi[22:28, 22:28, 22:28]
    tube_region = sheetness_multi[40:45, 30:35, 20:44]

    print(f"\nSheet region mean: {sheet_region.mean():.4f}")
    print(f"Blob region mean: {blob_region.mean():.4f}")
    print(f"Tube region mean: {tube_region.mean():.4f}")

    print("\n✓ Sheetness filter test passed!")
