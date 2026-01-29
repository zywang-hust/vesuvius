"""
Postprocessing module for Vesuvius scroll segmentation

评估脚本:
- evaluate_clear3_hyst90_50_zclose1_rm100.py: 当前最佳 (Score=0.5607)
  流程: clear3(prob) → hyst(0.90/0.50) → z_close(1) → rm(100)
- evaluate_frangi.py: Frangi Surfaceness 后处理评估

核心代码:
- sheetness.py: Hessian 矩阵 / 特征值计算
- frangi_surf.py: Frangi Surfaceness 滤波器
"""

from .sheetness import (
    compute_hessian_3d,
    compute_eigenvalues_3d,
    compute_sheetness_single_scale,
    compute_sheetness_multiscale,
)
from .frangi_surf import (
    compute_frangi_surf_single_scale,
    compute_frangi_surf_multiscale,
    frangi_surf_postprocess,
)

__all__ = [
    # Hessian / eigenvalues
    "compute_hessian_3d",
    "compute_eigenvalues_3d",
    # Sheetness
    "compute_sheetness_single_scale",
    "compute_sheetness_multiscale",
    # Frangi Surfaceness
    "compute_frangi_surf_single_scale",
    "compute_frangi_surf_multiscale",
    "frangi_surf_postprocess",
]
