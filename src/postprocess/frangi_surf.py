"""
Frangi-like Surfaceness Filter

Modified Frangi formulation to enhance plate-like (surface) structures.
"""

from typing import List, Optional, Tuple

import numpy as np

from .sheetness import compute_hessian_3d, compute_eigenvalues_3d


def compute_frangi_surf_single_scale(
    volume: np.ndarray,
    sigma: float,
    alpha: float = 0.5,
    beta: float = 0.5,
    c: Optional[float] = None,
    bright_on_dark: bool = True,
    require_lambda2_negative: bool = False,
) -> np.ndarray:
    """
    Compute surfaceness response at a single scale.

    Plate-like structure: |λ1| ≈ 0, |λ2| ≈ 0, |λ3| >> 0
    Modified Frangi (for surfaces):
        R_sheet = |λ2| / |λ3|  (small for plates, ~1 for tubes)
        R_blob  = |λ1| / sqrt(|λ2 λ3|)  (small for plates/tubes, large for blobs)
        S       = sqrt(λ1^2 + λ2^2 + λ3^2)  (structureness)

    Response = exp(-R_sheet^2 / 2α^2) * exp(-R_blob^2 / 2β^2) * (1 - exp(-S^2 / 2c^2))
    """
    Hxx, Hxy, Hxz, Hyy, Hyz, Hzz = compute_hessian_3d(volume, sigma, gamma_normalize=True)
    lambda1, lambda2, lambda3 = compute_eigenvalues_3d(Hxx, Hxy, Hxz, Hyy, Hyz, Hzz)

    eps = 1e-10
    abs_l1 = np.abs(lambda1)
    abs_l2 = np.abs(lambda2)
    abs_l3 = np.abs(lambda3)

    r_sheet = abs_l2 / (abs_l3 + eps)
    r_blob = abs_l1 / np.sqrt(abs_l2 * abs_l3 + eps)
    s = np.sqrt(lambda1 * lambda1 + lambda2 * lambda2 + lambda3 * lambda3)

    if c is None:
        c = np.percentile(s[s > 0], 50) if np.any(s > 0) else 1.0
        c = max(c, eps)

    response = (
        np.exp(-(r_sheet * r_sheet) / (2.0 * alpha * alpha))
        * np.exp(-(r_blob * r_blob) / (2.0 * beta * beta))
        * (1.0 - np.exp(-(s * s) / (2.0 * c * c)))
    )

    if bright_on_dark:
        mask = lambda3 < 0
        if require_lambda2_negative:
            mask &= lambda2 < 0
        response[~mask] = 0
    else:
        mask = lambda3 > 0
        if require_lambda2_negative:
            mask &= lambda2 > 0
        response[~mask] = 0

    return response


def compute_frangi_surf_multiscale(
    volume: np.ndarray,
    sigmas: List[float] = [1.0, 1.5, 2.0],
    alpha: float = 0.5,
    beta: float = 0.5,
    c: Optional[float] = None,
    bright_on_dark: bool = True,
    require_lambda2_negative: bool = False,
    return_scale: bool = False,
) -> np.ndarray:
    """Compute multiscale surfaceness by max response."""
    response = np.zeros_like(volume, dtype=np.float64)
    if return_scale:
        best_scale = np.zeros_like(volume, dtype=np.float32)

    for sigma in sigmas:
        resp_sigma = compute_frangi_surf_single_scale(
            volume,
            sigma,
            alpha,
            beta,
            c,
            bright_on_dark,
            require_lambda2_negative,
        )

        if return_scale:
            update_mask = resp_sigma > response
            best_scale[update_mask] = sigma

        response = np.maximum(response, resp_sigma)

    if return_scale:
        return response, best_scale
    return response


def frangi_surf_postprocess(
    prob_map: np.ndarray,
    pre_threshold: float = 0.75,
    final_threshold: float = 0.5,
    sigmas: List[float] = [1.0, 1.5, 2.0],
    alpha: float = 0.5,
    beta: float = 0.5,
    c: Optional[float] = None,
    bright_on_dark: bool = True,
    enhance_mode: str = "gate",
    enhance_weight: float = 0.5,
    use_prob_values: bool = True,
    require_lambda2_negative: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Postprocess pipeline:
    1) Pre-threshold prob map (default 0.75)
    2) Run Frangi-surface filter
    3) Normalize response and fuse with original prob
    4) Final threshold

    Returns:
        binary_mask, response_norm
    """
    if pre_threshold is not None:
        mask = prob_map > pre_threshold
        if use_prob_values:
            frangi_input = prob_map * mask.astype(prob_map.dtype)
        else:
            frangi_input = mask.astype(np.float32)
    else:
        frangi_input = prob_map

    response = compute_frangi_surf_multiscale(
        frangi_input,
        sigmas=sigmas,
        alpha=alpha,
        beta=beta,
        c=c,
        bright_on_dark=bright_on_dark,
        require_lambda2_negative=require_lambda2_negative,
    )

    if response.max() > 0:
        response_norm = response / response.max()
    else:
        response_norm = response

    if enhance_mode == "gate":
        enhanced = prob_map * response_norm
    elif enhance_mode == "replace":
        enhanced = response_norm
    elif enhance_mode == "weighted":
        enhanced = enhance_weight * response_norm + (1.0 - enhance_weight) * prob_map
    else:
        raise ValueError(f"Unknown enhance_mode: {enhance_mode}")

    binary_mask = (enhanced > final_threshold).astype(np.uint8)
    return binary_mask, response_norm
