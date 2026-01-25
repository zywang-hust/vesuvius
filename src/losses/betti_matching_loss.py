from __future__ import annotations

import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_betti_build_dirs(repo_root: Path) -> List[Path]:
    return [
        repo_root
        / "topological-metrics-kaggle"
        / "external"
        / "Betti-Matching-3D"
        / "build",
        repo_root / "Betti-Matching-3D" / "build",
    ]


def _load_betti_matching_module() -> Any:
    """
    Best-effort loader for the compiled `betti_matching` pybind module.

    Search order:
      1) Already-importable `betti_matching`
      2) `topometrics._bm_loader.load_betti_matching()` (ships with this repo)
      3) Known local build dirs (repo-relative)
    """
    try:
        return importlib.import_module("betti_matching")
    except Exception:
        pass

    try:
        from topometrics._bm_loader import load_betti_matching  # type: ignore

        return load_betti_matching()
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    for build_dir in _default_betti_build_dirs(repo_root):
        if build_dir.exists():
            if str(build_dir) not in sys.path:
                sys.path.insert(0, str(build_dir))
            return importlib.import_module("betti_matching")

    raise ImportError(
        "Could not import 'betti_matching'. Build it first or ensure the compiled "
        "module is on PYTHONPATH. Expected build dirs:\n"
        + "\n".join(f"  - {p}" for p in _default_betti_build_dirs(repo_root))
    )


@dataclass
class BettiMatchingLossStats:
    matched_pairs: int
    unmatched_pairs_input1: int
    seconds_prepare_numpy: float
    seconds_compute_matching: float
    seconds_gather_and_reduce: float


def _safe_concat_coords(coords_by_dim: Sequence[np.ndarray], dims: Optional[Iterable[int]]) -> np.ndarray:
    if dims is None:
        arrays = list(coords_by_dim)
    else:
        arrays = []
        for k in dims:
            if 0 <= int(k) < len(coords_by_dim):
                arrays.append(coords_by_dim[int(k)])
    if not arrays:
        return np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(arrays, axis=0).astype(np.int64, copy=False)


def _linearize_coords(coords: torch.Tensor, shape_zyx: Tuple[int, int, int]) -> torch.Tensor:
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    d, h, w = shape_zyx
    return (z * (h * w) + y * w + x).to(torch.long)


def _block_id_2x2x2(coords_zyx: np.ndarray, block: int) -> np.ndarray:
    """
    Map (N,3) integer coordinates (z,y,x) into a 2×2×2 block id in [0,7],
    where the split plane is `coord >= block` on each axis.
    """
    if coords_zyx.size == 0:
        return np.zeros((0,), dtype=np.uint8)
    z_hi = coords_zyx[:, 0] >= block
    y_hi = coords_zyx[:, 1] >= block
    x_hi = coords_zyx[:, 2] >= block
    return (
        z_hi.astype(np.uint8, copy=False)
        | (y_hi.astype(np.uint8, copy=False) << 1)
        | (x_hi.astype(np.uint8, copy=False) << 2)
    )


def _count_cross_block_pairs(coords_birth: np.ndarray, coords_death: np.ndarray, block: int) -> Tuple[int, int]:
    """
    Count how many persistence pairs have birth and death in *different* 2×2×2 blocks.

    Returns: (cross_count, total_count)
    """
    if coords_birth.size == 0:
        return 0, 0
    if coords_birth.shape != coords_death.shape:
        raise ValueError(
            f"birth/death coord shape mismatch: {coords_birth.shape} vs {coords_death.shape}"
        )
    birth_block = _block_id_2x2x2(coords_birth, block)
    death_block = _block_id_2x2x2(coords_death, block)
    cross = int(np.count_nonzero(birth_block != death_block))
    total = int(birth_block.shape[0])
    return cross, total


class BettiMatchingLoss(nn.Module):
    """
    Betti Matching loss (topology-aware) for 3D segmentation.

    This wraps the C++/pybind `betti_matching.compute_matching` to obtain
    persistence pair coordinates and turns them into a differentiable loss by
    comparing *values at those coordinates* (see Betti-Matching-3D notebook).

    Notes:
      - The matcher runs on CPU (NumPy). The loss is computed in PyTorch so
        gradients flow into the network outputs.
      - The matching itself is non-differentiable; we treat the coordinates as
        constants for backprop (standard for persistence-based losses).
    """

    def __init__(
        self,
        *,
        ignore_index: int = 2,
        foreground_label: int = 1,
        use_background: bool = True,
        include_input1_unmatched_pairs: bool = True,
        include_input2_unmatched_pairs: bool = False,
        lambda_matched: float = 2.0,
        lambda_unmatched_input1: float = 1.0,
        downsample: int = 2,
        max_samples: Optional[int] = 2,
        randomize_samples: bool = False,
        dims: Optional[Tuple[int, ...]] = None,
        reduction: str = "mean",
    ):
        super().__init__()

        if downsample < 1:
            raise ValueError(f"downsample must be >= 1, got {downsample}")
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")

        self.ignore_index = int(ignore_index)
        self.foreground_label = int(foreground_label)
        self.use_background = bool(use_background)
        self.include_input1_unmatched_pairs = bool(include_input1_unmatched_pairs)
        self.include_input2_unmatched_pairs = bool(include_input2_unmatched_pairs)
        self.lambda_matched = float(lambda_matched)
        self.lambda_unmatched_input1 = float(lambda_unmatched_input1)
        self.downsample = int(downsample)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.randomize_samples = bool(randomize_samples)
        self.dims = dims
        self.reduction = reduction

        self._bm = None

    def _bm_module(self) -> Any:
        if self._bm is None:
            self._bm = _load_betti_matching_module()
        return self._bm

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        return_dict: bool = False,
        return_per_sample: bool = False,
        cross_block_size: Optional[int] = None,
    ):
        """
        Args:
            logits: (B, 2, D, H, W)
            targets: (B, D, H, W) or (B, 1, D, H, W), values in {0, 1, ignore_index}
        """
        if return_per_sample and not return_dict:
            raise ValueError("return_per_sample requires return_dict=True")
        if cross_block_size is not None and not return_dict:
            raise ValueError("cross_block_size requires return_dict=True")
        if targets.dim() == 5 and targets.size(1) == 1:
            targets = targets[:, 0]
        if targets.dim() != 4:
            raise ValueError(f"targets must be (B,D,H,W) or (B,1,D,H,W), got {targets.shape}")
        if logits.dim() != 5 or logits.size(1) != 2:
            raise ValueError(f"logits must be (B,2,D,H,W), got {logits.shape}")

        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1]  # (B, D, H, W)
        pred_bg = probs[:, 0]

        ignore_mask = targets == self.ignore_index
        if self.use_background:
            pred_field = pred_bg
            target_field = (targets != self.foreground_label).to(pred_field.dtype)
            ignore_fill = 1.0
        else:
            pred_field = pred_fg
            target_field = (targets == self.foreground_label).to(pred_field.dtype)
            ignore_fill = 0.0

        if ignore_mask.any():
            pred_field = pred_field.masked_fill(ignore_mask, float(ignore_fill))
            target_field = target_field.masked_fill(ignore_mask, float(ignore_fill))

        if self.downsample > 1:
            ds = self.downsample
            pred_field = pred_field[:, ::ds, ::ds, ::ds]
            target_field = target_field[:, ::ds, ::ds, ::ds]

        batch_size = pred_field.size(0)
        if batch_size == 0:
            out = torch.zeros((), device=logits.device, dtype=logits.dtype)
            return {"loss": out, "stats": None} if return_dict else out

        if self.max_samples is not None:
            num = min(batch_size, self.max_samples)
        else:
            num = batch_size
        if num >= batch_size:
            sample_indices = list(range(batch_size))
        else:
            if self.randomize_samples:
                perm = torch.randperm(batch_size, device=pred_field.device)[:num]
                sample_indices = [int(i) for i in perm.detach().to(device="cpu").tolist()]
            else:
                sample_indices = list(range(num))

        t_prepare0 = time.perf_counter()
        pred_np_list: List[np.ndarray] = []
        target_np_list: List[np.ndarray] = []
        for i in sample_indices:
            pred_cpu = pred_field[i].detach().to(device="cpu", dtype=torch.float64).contiguous()
            target_cpu = target_field[i].detach().to(device="cpu", dtype=torch.float64).contiguous()
            pred_np_list.append(pred_cpu.numpy())
            target_np_list.append(target_cpu.numpy())
        t_prepare1 = time.perf_counter()

        bm = self._bm_module()
        t_match0 = time.perf_counter()
        try:
            results = bm.compute_matching(
                pred_np_list,
                target_np_list,
                include_input1_unmatched_pairs=self.include_input1_unmatched_pairs,
                include_input2_unmatched_pairs=self.include_input2_unmatched_pairs,
            )
        except Exception as e:
            # Avoid crashing training if the matcher errors on a corner case.
            out = torch.zeros((), device=logits.device, dtype=logits.dtype)
            if return_dict:
                stats = BettiMatchingLossStats(
                    matched_pairs=0,
                    unmatched_pairs_input1=0,
                    seconds_prepare_numpy=t_prepare1 - t_prepare0,
                    seconds_compute_matching=time.perf_counter() - t_match0,
                    seconds_gather_and_reduce=0.0,
                )
                return {"loss": out, "stats": stats, "error": str(e)}
            return out
        t_match1 = time.perf_counter()

        t_gather0 = time.perf_counter()
        matched_sum = torch.zeros((), device=pred_field.device, dtype=pred_field.dtype)
        matched_count = 0
        unmatched_sum = torch.zeros((), device=pred_field.device, dtype=pred_field.dtype)
        unmatched_count = 0
        cross_block: Optional[Dict[str, int]] = None
        cross_block_boundary = None
        if cross_block_size is not None:
            cross_block_boundary = int(cross_block_size)
            if cross_block_boundary <= 0:
                raise ValueError(f"cross_block_size must be >= 1, got {cross_block_size}")
            cross_block = {
                "block_size": cross_block_boundary,
                "input1_matched_total": 0,
                "input1_matched_cross": 0,
                "input1_unmatched_total": 0,
                "input1_unmatched_cross": 0,
                "input2_matched_total": 0,
                "input2_matched_cross": 0,
                "input2_unmatched_total": 0,
                "input2_unmatched_cross": 0,
            }
        matched_sum_per_sample = None
        unmatched_sum_per_sample = None
        matched_count_per_sample: List[int] | None = None
        unmatched_count_per_sample: List[int] | None = None
        if return_per_sample:
            matched_sum_per_sample = torch.zeros(
                (num,), device=pred_field.device, dtype=pred_field.dtype
            )
            unmatched_sum_per_sample = torch.zeros(
                (num,), device=pred_field.device, dtype=pred_field.dtype
            )
            matched_count_per_sample = [0 for _ in range(num)]
            unmatched_count_per_sample = [0 for _ in range(num)]

        for local_i, result in enumerate(results):
            i = sample_indices[local_i]
            pred_i = pred_field[i]
            target_i = target_field[i]
            d, h, w = int(pred_i.size(0)), int(pred_i.size(1)), int(pred_i.size(2))
            if cross_block_boundary is not None:
                if cross_block_boundary >= d or cross_block_boundary >= h or cross_block_boundary >= w:
                    raise ValueError(
                        "cross_block_size must be smaller than each spatial dim, got "
                        f"cross_block_size={cross_block_boundary} for shape={(d, h, w)}"
                    )
            pred_flat = pred_i.reshape(-1)
            target_flat = target_i.reshape(-1)

            # ----- Matched pairs (input1 vs input2) -----
            coords_p_birth = _safe_concat_coords(result.input1_matched_birth_coordinates, self.dims)
            coords_p_death = _safe_concat_coords(result.input1_matched_death_coordinates, self.dims)
            coords_t_birth = _safe_concat_coords(result.input2_matched_birth_coordinates, self.dims)
            coords_t_death = _safe_concat_coords(result.input2_matched_death_coordinates, self.dims)
            num_pairs = int(coords_p_birth.shape[0])
            if cross_block is not None and num_pairs > 0:
                cross, total = _count_cross_block_pairs(coords_p_birth, coords_p_death, cross_block_boundary)
                cross_block["input1_matched_cross"] += cross
                cross_block["input1_matched_total"] += total
                cross_t, total_t = _count_cross_block_pairs(coords_t_birth, coords_t_death, cross_block_boundary)
                cross_block["input2_matched_cross"] += cross_t
                cross_block["input2_matched_total"] += total_t
            if num_pairs > 0:
                p_birth = torch.from_numpy(coords_p_birth).to(pred_flat.device, dtype=torch.long)
                p_death = torch.from_numpy(coords_p_death).to(pred_flat.device, dtype=torch.long)
                t_birth = torch.from_numpy(coords_t_birth).to(pred_flat.device, dtype=torch.long)
                t_death = torch.from_numpy(coords_t_death).to(pred_flat.device, dtype=torch.long)

                idx_p_birth = _linearize_coords(p_birth, (d, h, w))
                idx_p_death = _linearize_coords(p_death, (d, h, w))
                idx_t_birth = _linearize_coords(t_birth, (d, h, w))
                idx_t_death = _linearize_coords(t_death, (d, h, w))

                pred_birth_vals = pred_flat[idx_p_birth]
                pred_death_vals = pred_flat[idx_p_death]
                target_birth_vals = target_flat[idx_t_birth]
                target_death_vals = target_flat[idx_t_death]

                term = (pred_birth_vals - target_birth_vals).pow(2) + (
                    pred_death_vals - target_death_vals
                ).pow(2)
                matched_sum = matched_sum + term.sum()
                matched_count += int(term.numel())
                if return_per_sample:
                    assert matched_sum_per_sample is not None
                    assert matched_count_per_sample is not None
                    matched_sum_per_sample[local_i] = matched_sum_per_sample[local_i] + term.sum()
                    matched_count_per_sample[local_i] += int(term.numel())

            # ----- Unmatched pairs in input1 -----
            if self.include_input1_unmatched_pairs:
                coords_u_birth = _safe_concat_coords(result.input1_unmatched_birth_coordinates, self.dims)
                coords_u_death = _safe_concat_coords(result.input1_unmatched_death_coordinates, self.dims)
                num_un = int(coords_u_birth.shape[0])
                if cross_block is not None and num_un > 0:
                    cross, total = _count_cross_block_pairs(
                        coords_u_birth, coords_u_death, cross_block_boundary
                    )
                    cross_block["input1_unmatched_cross"] += cross
                    cross_block["input1_unmatched_total"] += total
                if num_un > 0:
                    u_birth = torch.from_numpy(coords_u_birth).to(pred_flat.device, dtype=torch.long)
                    u_death = torch.from_numpy(coords_u_death).to(pred_flat.device, dtype=torch.long)
                    idx_u_birth = _linearize_coords(u_birth, (d, h, w))
                    idx_u_death = _linearize_coords(u_death, (d, h, w))
                    birth_vals = pred_flat[idx_u_birth]
                    death_vals = pred_flat[idx_u_death]
                    term = (birth_vals - death_vals).pow(2)
                    unmatched_sum = unmatched_sum + term.sum()
                    unmatched_count += int(term.numel())
                    if return_per_sample:
                        assert unmatched_sum_per_sample is not None
                        assert unmatched_count_per_sample is not None
                        unmatched_sum_per_sample[local_i] = (
                            unmatched_sum_per_sample[local_i] + term.sum()
                        )
                        unmatched_count_per_sample[local_i] += int(term.numel())

            # ----- Unmatched pairs in input2 (optional; not used in training loss) -----
            if cross_block is not None and self.include_input2_unmatched_pairs:
                coords_u2_birth = _safe_concat_coords(
                    result.input2_unmatched_birth_coordinates, self.dims
                )
                coords_u2_death = _safe_concat_coords(
                    result.input2_unmatched_death_coordinates, self.dims
                )
                num_un2 = int(coords_u2_birth.shape[0])
                if num_un2 > 0:
                    cross, total = _count_cross_block_pairs(
                        coords_u2_birth, coords_u2_death, cross_block_boundary
                    )
                    cross_block["input2_unmatched_cross"] += cross
                    cross_block["input2_unmatched_total"] += total

        if matched_count == 0:
            matched_loss = torch.zeros((), device=pred_field.device, dtype=pred_field.dtype)
        else:
            matched_loss = matched_sum if self.reduction == "sum" else matched_sum / float(matched_count)

        if unmatched_count == 0:
            unmatched_loss = torch.zeros((), device=pred_field.device, dtype=pred_field.dtype)
        else:
            unmatched_loss = (
                unmatched_sum if self.reduction == "sum" else unmatched_sum / float(unmatched_count)
            )

        loss = self.lambda_matched * matched_loss + self.lambda_unmatched_input1 * unmatched_loss
        t_gather1 = time.perf_counter()

        if return_dict:
            stats = BettiMatchingLossStats(
                matched_pairs=matched_count,
                unmatched_pairs_input1=unmatched_count,
                seconds_prepare_numpy=t_prepare1 - t_prepare0,
                seconds_compute_matching=t_match1 - t_match0,
                seconds_gather_and_reduce=t_gather1 - t_gather0,
            )
            out: Dict[str, Any] = {"loss": loss, "stats": stats}
            if cross_block is not None:
                out["cross_block"] = cross_block
            if return_per_sample:
                assert matched_sum_per_sample is not None
                assert unmatched_sum_per_sample is not None
                assert matched_count_per_sample is not None
                assert unmatched_count_per_sample is not None
                if self.reduction == "sum":
                    matched_loss_per = matched_sum_per_sample
                    unmatched_loss_per = unmatched_sum_per_sample
                else:
                    matched_count_t = torch.tensor(
                        matched_count_per_sample,
                        device=pred_field.device,
                        dtype=pred_field.dtype,
                    )
                    unmatched_count_t = torch.tensor(
                        unmatched_count_per_sample,
                        device=pred_field.device,
                        dtype=pred_field.dtype,
                    )
                    matched_loss_per = torch.where(
                        matched_count_t > 0,
                        matched_sum_per_sample / matched_count_t,
                        torch.zeros((), device=pred_field.device, dtype=pred_field.dtype),
                    )
                    unmatched_loss_per = torch.where(
                        unmatched_count_t > 0,
                        unmatched_sum_per_sample / unmatched_count_t,
                        torch.zeros((), device=pred_field.device, dtype=pred_field.dtype),
                    )
                per_sample_loss = (
                    self.lambda_matched * matched_loss_per
                    + self.lambda_unmatched_input1 * unmatched_loss_per
                )
                out["per_sample_loss"] = per_sample_loss
                out["per_sample_matched_pairs"] = matched_count_per_sample
                out["per_sample_unmatched_pairs_input1"] = unmatched_count_per_sample
                out["sample_indices"] = sample_indices
            return out
        return loss
