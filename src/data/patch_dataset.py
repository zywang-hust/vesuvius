"""
Patch采样Dataset - nnUNet风格

核心特点:
1. 有放回随机采样 (每次迭代都是新的随机patch)
2. 33% 前景过采样 (foreground oversampling)
3. 67% 从已标注区域采样 (避开 ignore=2)
4. 验证时可固定种子保证指标可比
5. 支持 DDP (每个rank使用不同随机种子)
"""

import time
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset


class PatchDataset(IterableDataset):
    """
    nnUNet 风格的 Patch 采样 Dataset (支持 DDP)

    Args:
        data_dir: 数据目录 (npy_fullres)
        vol_ids: volume ID列表
        class_locations: 前景/已标注区域坐标缓存
        patch_size: patch大小 (D, H, W)
        oversample_foreground_percent: 前景过采样比例 (default: 0.33)
        num_patches: 每epoch采样的patch总数
        batch_size: batch大小
        is_train: 是否训练模式
        transforms: MONAI transforms
        seed: 固定种子 (验证时使用)
        rank: DDP rank
        world_size: DDP world size
    """

    def __init__(
        self,
        data_dir: str,
        vol_ids: list,
        class_locations: dict,
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        oversample_foreground_percent: float = 0.33,
        num_patches: int = 250,
        batch_size: int = 2,
        is_train: bool = True,
        transforms=None,
        seed: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.data_dir = Path(data_dir)
        self.vol_ids = vol_ids
        self.class_locations = class_locations
        self.patch_size = np.array(patch_size)
        self.oversample = oversample_foreground_percent
        self.num_patches = num_patches
        self.batch_size = batch_size
        self.is_train = is_train
        self.transforms = transforms
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

        # 缓存已加载的 volumes (内存允许的话)
        self._cache = {}
        self._cache_enabled = False  # 默认关闭，太大了

    def _load_volume(self, vol_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """加载 volume，支持缓存"""
        if self._cache_enabled and vol_id in self._cache:
            return self._cache[vol_id]

        try:
            image = np.load(self.data_dir / "images" / f"{vol_id}.npy")
            label = np.load(self.data_dir / "labels" / f"{vol_id}.npy")
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Volume file not found for vol_id={vol_id}: {e}"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load volume vol_id={vol_id}: {e}"
            )

        if self._cache_enabled:
            self._cache[vol_id] = (image, label)

        return image, label

    def _get_patch_center(
        self, vol_id: str, force_fg: bool, rng: np.random.RandomState
    ) -> Optional[np.ndarray]:
        """
        选择 patch 中心

        Args:
            vol_id: volume ID
            force_fg: 是否强制包含前景
            rng: 随机数生成器

        Returns:
            center coordinates (D, H, W) 或 None (随机采样)
        """
        locs = self.class_locations.get(vol_id, {})

        if not locs:
            warnings.warn(
                f"Volume {vol_id} not in class_locations, using random sampling"
            )
            return None

        if force_fg:
            # 从前景采样
            coords = locs.get("foreground", np.array([]))
            if len(coords) > 0:
                idx = rng.randint(len(coords))
                return coords[idx]

        # 从已标注区域采样 (避开 ignore)
        coords = locs.get("annotated", np.array([]))
        if len(coords) > 0:
            idx = rng.randint(len(coords))
            return coords[idx]

        return None  # fallback 到随机

    def _crop_patch(
        self,
        image: np.ndarray,
        label: np.ndarray,
        center: Optional[np.ndarray],
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        裁剪 patch

        Args:
            image: (1, D, H, W)
            label: (1, D, H, W)
            center: 中心坐标 (D, H, W) 或 None

        Returns:
            patch_image, patch_label: (1, pD, pH, pW)
        """

        # image/label shape: (1, D, H, W)
        vol_shape = np.array(image.shape[1:])  # (D, H, W)

        if center is not None:
            # 以 center 为中心裁剪
            bbox_lbs = center - self.patch_size // 2
            bbox_ubs = bbox_lbs + self.patch_size

            # 确保在边界内
            for d in range(3):
                # 如果 volume 维度小于等于 patch，取整个 volume
                if vol_shape[d] <= self.patch_size[d]:
                    bbox_lbs[d] = 0
                    bbox_ubs[d] = vol_shape[d]
                else:
                    if bbox_lbs[d] < 0:
                        bbox_lbs[d] = 0
                        bbox_ubs[d] = self.patch_size[d]
                    if bbox_ubs[d] > vol_shape[d]:
                        bbox_ubs[d] = vol_shape[d]
                        bbox_lbs[d] = vol_shape[d] - self.patch_size[d]
        else:
            # 随机裁剪
            bbox_lbs = np.array(
                [
                    rng.randint(0, max(1, vol_shape[d] - self.patch_size[d] + 1))
                    for d in range(3)
                ]
            )
            bbox_ubs = bbox_lbs + self.patch_size

        # 裁剪
        d0, d1 = bbox_lbs[0], bbox_ubs[0]
        h0, h1 = bbox_lbs[1], bbox_ubs[1]
        w0, w1 = bbox_lbs[2], bbox_ubs[2]

        patch_image = image[:, d0:d1, h0:h1, w0:w1].copy()
        patch_label = label[:, d0:d1, h0:h1, w0:w1].copy()

        # 处理边界情况：如果 patch 小于目标大小，进行 padding
        actual_shape = np.array(patch_image.shape[1:])  # (D, H, W)
        if not np.all(actual_shape == self.patch_size):
            # 计算需要 padding 的量
            pad_needed = self.patch_size - actual_shape
            pad_width = [(0, 0)]  # channel 维度不 pad
            for pad in pad_needed:
                if pad > 0:
                    # 对称 padding
                    pad_before = pad // 2
                    pad_after = pad - pad_before
                    pad_width.append((pad_before, pad_after))
                else:
                    pad_width.append((0, 0))

            # Padding (使用 edge mode 保持边界值)
            patch_image = np.pad(patch_image, pad_width, mode='edge')
            patch_label = np.pad(patch_label, pad_width, mode='edge')

        return patch_image, patch_label

    def __iter__(self):
        """生成器：每次迭代返回一个 batch"""
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        # 验证时固定种子，训练时每个 rank + worker 使用不同种子
        if self.seed is not None:
            base_seed = (self.seed + self.rank * 100000 + worker_id * 1000) % (2**31)
        else:
            base_seed = (
                int(time.time() * 1000) % (2**31)
                + self.rank * 100000
                + worker_id * 1000
            ) % (2**31)
        rng = np.random.RandomState(base_seed)

        num_iterations = (self.num_patches + self.batch_size - 1) // self.batch_size

        for _ in range(worker_id, num_iterations, num_workers):
            # 有放回随机选择 batch_size 个 volume
            selected_ids = rng.choice(self.vol_ids, self.batch_size, replace=True)

            batch_images = []
            batch_labels = []

            for idx, vol_id in enumerate(selected_ids):
                # 决定是否强制前景 (batch 后 33% 确定性选择，nnUNet 风格)
                force_fg = idx >= round(self.batch_size * (1 - self.oversample))

                # 选择 patch 中心（使用同一个 rng）
                center = self._get_patch_center(vol_id, force_fg, rng)

                # 加载并裁剪
                image, label = self._load_volume(vol_id)
                patch_img, patch_lbl = self._crop_patch(image, label, center, rng)

                if self.transforms is not None:
                    data = {"image": patch_img, "label": patch_lbl}
                    data = self.transforms(data)
                    patch_img = data["image"]
                    patch_lbl = data["label"]

                if isinstance(patch_img, np.ndarray):
                    patch_img = torch.from_numpy(patch_img)
                if isinstance(patch_lbl, np.ndarray):
                    patch_lbl = torch.from_numpy(patch_lbl)

                patch_img = patch_img.float()
                patch_lbl = patch_lbl.to(torch.uint8)

                batch_images.append(patch_img)
                batch_labels.append(patch_lbl)

            # Stack batch
            images = torch.stack(batch_images)  # (B, 1, D, H, W)
            labels = torch.stack(batch_labels)  # (B, 1, D, H, W)

            yield images, labels

    def __len__(self):
        return (self.num_patches + self.batch_size - 1) // self.batch_size
