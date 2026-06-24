# -*- coding: utf-8 -*-
"""Segmentation augmentation utilities used by the current U-Net pipeline."""

from __future__ import annotations

import random
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

__all__ = ["SegmentationAugmentor"]


class SegmentationAugmentor:
    """Paired image-mask augmentation for segmentation samples."""

    def __init__(
        self,
        img_size: int = 256,
        num_classes: int = 1,
        normalize: bool = True,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
        mask_threshold: Optional[int] = None,
    ):
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.normalize = bool(normalize)
        self.mean = list(mean if mean is not None else [0.5, 0.5, 0.5])
        self.std = list(std if std is not None else [0.5, 0.5, 0.5])
        self.mask_threshold = None if mask_threshold is None else float(mask_threshold)

    def _to_mask_array(self, mask: Image.Image) -> np.ndarray:
        """Convert a mask image into a single-channel array."""

        mask_array = np.asarray(mask)
        if mask_array.ndim == 3:
            color_channels = mask_array[..., :3]
            if self.num_classes <= 1:
                mask_array = color_channels.max(axis=2)
            else:
                if np.all(color_channels == color_channels[..., :1]):
                    mask_array = color_channels[..., 0]
                else:
                    raise ValueError(
                        "Multiclass segmentation expects single-channel class-index masks, "
                        "but got a color mask. Please convert the mask to label ids first."
                    )
        elif mask_array.ndim != 2:
            raise ValueError(f"Unsupported mask shape: {mask_array.shape}")
        return mask_array

    def _compute_otsu_threshold(self, mask_array: np.ndarray) -> float:
        """Estimate a binary threshold automatically from the mask histogram."""

        flat = mask_array.astype(np.float32).reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            return 0.0

        value_min = float(flat.min())
        value_max = float(flat.max())
        if value_max <= value_min:
            return 0.0 if value_max <= 0 else value_min / 2.0

        bin_count = 256
        if np.allclose(flat, np.round(flat)):
            value_span = int(round(value_max - value_min))
            if 1 < value_span < 256:
                bin_count = value_span + 1

        hist, bin_edges = np.histogram(flat, bins=bin_count, range=(value_min, value_max))
        hist = hist.astype(np.float64)
        if hist.sum() == 0:
            return (value_min + value_max) / 2.0

        probabilities = hist / hist.sum()
        cumulative_prob = np.cumsum(probabilities)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        cumulative_mean = np.cumsum(probabilities * bin_centers)
        global_mean = cumulative_mean[-1]

        between_class_var = np.zeros_like(cumulative_prob)
        valid = (cumulative_prob > 0.0) & (cumulative_prob < 1.0)
        between_class_var[valid] = (
            (global_mean * cumulative_prob[valid] - cumulative_mean[valid]) ** 2
        ) / (cumulative_prob[valid] * (1.0 - cumulative_prob[valid]))

        return float(bin_centers[int(np.argmax(between_class_var))])

    def _resolve_binary_threshold(self, mask_array: np.ndarray) -> float:
        """Pick a binary threshold automatically unless the user overrides it."""

        if self.mask_threshold is not None:
            return float(self.mask_threshold)

        unique_values = np.unique(mask_array)
        if unique_values.size <= 1:
            return 0.0
        if unique_values.size == 2:
            return float(unique_values.astype(np.float32).mean())
        return self._compute_otsu_threshold(mask_array)

    def _mask_to_tensor(self, mask: Image.Image) -> torch.Tensor:
        mask_array = self._to_mask_array(mask)

        if self.num_classes <= 1:
            threshold = self._resolve_binary_threshold(mask_array)
            binary = (mask_array > threshold).astype(np.float32)
            return torch.from_numpy(binary).unsqueeze(0)

        multiclass = mask_array.astype(np.int64)
        if multiclass.size > 0:
            min_label = int(multiclass.min())
            max_label = int(multiclass.max())
            if min_label < 0:
                raise ValueError(f"Mask labels must be >= 0, got {min_label}")
            if max_label >= self.num_classes:
                raise ValueError(
                    f"Mask label value {max_label} exceeds configured num_classes={self.num_classes}."
                )
        return torch.from_numpy(multiclass)

    def _finalize(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        image_tensor = TF.to_tensor(image)
        if self.normalize:
            image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)
        mask_tensor = self._mask_to_tensor(mask)
        return image_tensor, mask_tensor

    def _resize_pair(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        image = TF.resize(image, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.img_size, self.img_size], interpolation=InterpolationMode.NEAREST)
        return image, mask

    def _apply_train(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        # Keep requested order:
        # Resize -> HFlip -> VFlip -> Rotation(degrees=30) -> ToTensor -> Normalize.
        image, mask = self._resize_pair(image, mask)

        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        if random.random() < 0.5:
            angle = random.choice([-30.0, -15.0, 15.0, 30.0])
            image = TF.rotate(image, angle=angle, interpolation=InterpolationMode.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle=angle, interpolation=InterpolationMode.NEAREST, fill=0)

        return self._finalize(image, mask)

    def _apply_eval(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._resize_pair(image, mask)
        return self._finalize(image, mask)

    def get_train_transform(self) -> Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]:
        return self._apply_train

    def get_val_transform(self) -> Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]:
        return self._apply_eval

    def get_test_transform(self) -> Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]:
        return self._apply_eval

    def transform_image_only(self, image: Image.Image) -> torch.Tensor:
        """Resize and normalize an image for single-image inference."""

        image = TF.resize(image, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR)
        image_tensor = TF.to_tensor(image)
        if self.normalize:
            image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)
        return image_tensor
