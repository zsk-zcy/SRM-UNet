"""Segmentation-only data loading utilities."""

from __future__ import annotations

import os
import random
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from PIL import Image
from SkinDataAugmentor import SegmentationAugmentor
from torch.utils.data import DataLoader, Dataset


SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_MASK_SUFFIXES = ("", "_mask", "-mask", "_seg", "_segmentation", "_label", "_lesion")



def _normalize_path_key(value: str) -> str:
    return os.path.splitext(value.replace("\\", "/"))[0]


def _list_files(root_dir: str) -> List[str]:
    files: List[str] = []
    for current_root, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
                files.append(os.path.join(current_root, filename))
    files.sort()
    return files


def _build_mask_indices(mask_root: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    rel_index: Dict[str, str] = {}
    stem_index: Dict[str, List[str]] = {}

    for path in _list_files(mask_root):
        rel_key = _normalize_path_key(os.path.relpath(path, mask_root))
        rel_index[rel_key] = path

        stem = os.path.splitext(os.path.basename(path))[0]
        stem_index.setdefault(stem, []).append(path)

    return rel_index, stem_index


def _relative_candidate_keys(rel_key: str, suffixes: Sequence[str]) -> List[str]:
    dir_name = os.path.dirname(rel_key).replace("\\", "/").strip("/")
    stem = os.path.basename(rel_key)

    keys = [rel_key]
    for suffix in suffixes:
        suffix = str(suffix or "")
        if not suffix:
            continue
        new_stem = f"{stem}{suffix}"
        keys.append(f"{dir_name}/{new_stem}" if dir_name else new_stem)
    return keys


def _find_mask_for_image(
    image_path: str,
    image_root: str,
    rel_index: Dict[str, str],
    stem_index: Dict[str, List[str]],
    suffixes: Sequence[str],
) -> Optional[str]:
    rel_key = _normalize_path_key(os.path.relpath(image_path, image_root))
    stem = os.path.splitext(os.path.basename(image_path))[0]

    for candidate_key in _relative_candidate_keys(rel_key, suffixes):
        if candidate_key in rel_index:
            return rel_index[candidate_key]

    for candidate_stem in [stem] + [f"{stem}{suffix}" for suffix in suffixes if suffix]:
        matches = stem_index.get(candidate_stem, [])
        if len(matches) == 1:
            return matches[0]

    return None


def _read_mask_array(mask_path: str, num_classes: int) -> np.ndarray:
    """读取 mask，并在这里统一做颜色通道格式校验。"""

    with Image.open(mask_path) as mask:
        mask_array = np.asarray(mask)

    if mask_array.ndim == 3:
        color_channels = mask_array[..., :3]
        if num_classes <= 1:
            mask_array = color_channels.max(axis=2)
        else:
            if np.all(color_channels == color_channels[..., :1]):
                mask_array = color_channels[..., 0]
            else:
                raise ValueError(
                    f"Mask '{mask_path}' is color-coded. Multiclass segmentation expects single-channel class-index masks."
                )
    elif mask_array.ndim != 2:
        raise ValueError(f"Unsupported mask shape {mask_array.shape} for '{mask_path}'")

    return mask_array


def _looks_like_multiclass_labels(unique_values: np.ndarray) -> bool:
    """判断当前 mask 值是否更像多分类标签，而不是二分类前景/背景。"""

    if unique_values.size <= 2 or unique_values.size > 32:
        return False
    if not np.allclose(unique_values, np.round(unique_values)):
        return False

    label_set = {int(v) for v in np.round(unique_values).astype(np.int64).tolist()}
    return not label_set.issubset({0, 1, 255})


def _random_split(
    samples: List[Dict[str, str]],
    split: str,
    seed: int,
    val_split: float,
    test_split: float,
) -> List[Dict[str, str]]:
    if split == "all":
        return list(samples)

    if not samples:
        return []

    indices = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    total = len(indices)
    test_count = int(round(total * float(test_split)))
    val_count = int(round(total * float(val_split)))

    test_count = min(max(test_count, 0), total)
    val_count = min(max(val_count, 0), max(total - test_count, 0))

    test_indices = indices[:test_count]
    val_indices = indices[test_count:test_count + val_count]
    train_indices = indices[test_count + val_count:]

    split_map = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
        "trainval": train_indices + val_indices,
    }
    selected_indices = split_map.get(split, train_indices)
    return [samples[idx] for idx in selected_indices]


def _build_segmentation_class_names(config: Optional[Dict]) -> List[str]:
    cfg = config or {}
    num_classes = int(cfg.get("num_classes", 1))
    class_names = cfg.get("class_names")
    if class_names:
        names = list(class_names)
        expected_length = 2 if num_classes <= 1 else num_classes
        if len(names) != expected_length:
            raise ValueError(
                f"class_names length mismatch: expected {expected_length}, got {len(names)}"
            )
        return names

    if num_classes <= 1:
        return ["background", "foreground"]
    return [f"class_{idx}" for idx in range(num_classes)]


def _inspect_segmentation_dataset(
    samples: List[Dict[str, str]],
    requested_num_classes: int,
    config: Optional[Dict] = None,
) -> Dict[str, object]:
    """扫描数据集中的 mask，避免类别数或 mask 格式配置错误。"""

    if not samples:
        raise FileNotFoundError("No image-mask pairs were found for segmentation inspection.")

    if int(requested_num_classes) <= 1:
        suspicious_labels: Set[int] = set()
        for sample in samples:
            mask_array = _read_mask_array(sample["mask_path"], num_classes=1)
            if not np.isfinite(mask_array).all():
                raise ValueError(f"Mask contains non-finite values: {sample['mask_path']}")

            unique_values = np.unique(mask_array)
            if _looks_like_multiclass_labels(unique_values):
                suspicious_labels.update(int(v) for v in np.round(unique_values).astype(np.int64).tolist())

        if len(suspicious_labels) > 2:
            raise ValueError(
                "Current config uses num_classes=1, but masks look like multiclass labels "
                f"{sorted(suspicious_labels)}. Please set the correct num_classes."
            )

        class_config = dict(config or {})
        class_config["num_classes"] = 1
        return {
            "task_type": "binary",
            "num_classes": 1,
            "class_names": _build_segmentation_class_names(class_config),
        }

    observed_labels: Set[int] = set()
    for sample in samples:
        mask_array = _read_mask_array(sample["mask_path"], num_classes=requested_num_classes)
        if not np.isfinite(mask_array).all():
            raise ValueError(f"Mask contains non-finite values: {sample['mask_path']}")
        if not np.allclose(mask_array, np.round(mask_array)):
            raise ValueError(
                f"Mask '{sample['mask_path']}' contains non-integer values. Multiclass masks must store class ids."
            )

        unique_labels = np.unique(mask_array.astype(np.int64))
        observed_labels.update(int(v) for v in unique_labels.tolist())

    if not observed_labels:
        raise ValueError("No valid class ids were found in multiclass masks.")
    if min(observed_labels) < 0:
        raise ValueError(f"Mask labels must be >= 0, got {sorted(observed_labels)}")

    max_label = max(observed_labels)
    expected_labels = set(range(max_label + 1))
    if observed_labels != expected_labels:
        raise ValueError(
            "Multiclass masks must use contiguous class ids starting at 0. "
            f"Observed labels: {sorted(observed_labels)}"
        )

    inferred_num_classes = max_label + 1
    if int(requested_num_classes) != inferred_num_classes:
        raise ValueError(
            f"Configured num_classes={requested_num_classes}, but masks contain labels 0..{max_label}. "
            "Please keep them consistent."
        )

    class_config = dict(config or {})
    class_config["num_classes"] = inferred_num_classes
    return {
        "task_type": "multiclass",
        "num_classes": inferred_num_classes,
        "class_names": _build_segmentation_class_names(class_config),
    }


class SegmentationDataset(Dataset):
    """Dataset that returns aligned image-mask pairs for segmentation."""

    def __init__(
        self,
        image_folder: Optional[str] = None,
        mask_folder: Optional[str] = None,
        split: str = "train",
        transform: Optional[Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]] = None,
        seed: int = 42,
        val_split: float = 0.1,
        test_split: float = 0.1,
        config: Optional[Dict] = None,
        verbose: bool = True,
    ):
        self.split = str(split)
        self.transform = transform
        self.seed = int(seed)
        self.val_split = float(val_split)
        self.test_split = float(test_split)
        self.config = config or {}
        self.verbose = bool(verbose)

        self.num_classes = int(self.config.get("num_classes", 1))
        self.samples: List[Dict[str, str]] = []

        if image_folder and mask_folder:
            self.samples = self._load_from_explicit_dirs(image_dir=image_folder, mask_dir=mask_folder)
        else:
            raise ValueError("You must provide both image_folder and mask_folder for segmentation loading.")

        if self.verbose:
            print(f"[{self.split}] samples={len(self.samples)}")


    def _build_samples_from_dirs(self, image_dir: str, mask_dir: str) -> List[Dict[str, str]]:
        suffixes = self.config.get("mask_suffixes", list(DEFAULT_MASK_SUFFIXES))
        rel_index, stem_index = _build_mask_indices(mask_dir)

        samples: List[Dict[str, str]] = []
        for image_path in _list_files(image_dir):
            mask_path = _find_mask_for_image(
                image_path=image_path,
                image_root=image_dir,
                rel_index=rel_index,
                stem_index=stem_index,
                suffixes=suffixes,
            )
            if mask_path is None:
                continue

            sample_id = _normalize_path_key(os.path.relpath(image_path, image_dir))
            samples.append(
                {
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "sample_id": sample_id,
                }
            )

        if not samples:
            raise FileNotFoundError(
                f"No valid image-mask pairs were found under image_dir={image_dir} and mask_dir={mask_dir}."
            )
        return samples

    def _load_from_explicit_dirs(self, image_dir: str, mask_dir: str) -> List[Dict[str, str]]:
        split_image_dir = os.path.join(image_dir, self.split)
        split_mask_dir = os.path.join(mask_dir, self.split)
        if os.path.isdir(split_image_dir) and os.path.isdir(split_mask_dir):
            return self._build_samples_from_dirs(image_dir=split_image_dir, mask_dir=split_mask_dir)

        train_image_dir = os.path.join(image_dir, "train")
        train_mask_dir = os.path.join(mask_dir, "train")
        val_image_dir = os.path.join(image_dir, "val")
        val_mask_dir = os.path.join(mask_dir, "val")
        test_image_dir = os.path.join(image_dir, "test")
        test_mask_dir = os.path.join(mask_dir, "test")

        has_train_split = os.path.isdir(train_image_dir) and os.path.isdir(train_mask_dir)
        has_val_split = os.path.isdir(val_image_dir) and os.path.isdir(val_mask_dir)
        has_test_split = os.path.isdir(test_image_dir) and os.path.isdir(test_mask_dir)

        # 兼容官方只提供 train/test 的数据集（如 ISIC2016）：
        # train/val 从官方 train 里按 val_split 再切，test 直接使用官方 test。
        if has_train_split and has_test_split and not has_val_split and self.split in {"train", "val", "trainval"}:
            train_samples = self._build_samples_from_dirs(image_dir=train_image_dir, mask_dir=train_mask_dir)
            return _random_split(
                samples=train_samples,
                split=self.split,
                seed=self.seed,
                val_split=self.val_split,
                test_split=0.0,
            )

        all_samples = self._build_samples_from_dirs(image_dir=image_dir, mask_dir=mask_dir)
        return _random_split(
            samples=all_samples,
            split=self.split,
            seed=self.seed,
            val_split=self.val_split,
            test_split=self.test_split,
        )

    def set_transform(
        self,
        transform: Optional[Callable[[Image.Image, Image.Image], Tuple[torch.Tensor, torch.Tensor]]],
    ) -> None:
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image_path = sample["image_path"]
        mask_path = sample["mask_path"]
        sample_id = sample["sample_id"]

        with Image.open(image_path) as img:
            image = img.convert("RGB").copy()
        with Image.open(mask_path) as m:
            mask = m.copy()

        if self.transform is not None:
            image_tensor, mask_tensor = self.transform(image, mask)
        else:
            augmentor = SegmentationAugmentor(
                img_size=int(self.config.get("img_size", 256)),
                num_classes=self.num_classes,
                normalize=bool(self.config.get("normalize", True)),
                mean=self.config.get("mean"),
                std=self.config.get("std"),
                mask_threshold=self.config.get("mask_threshold"),
            )
            image_tensor, mask_tensor = augmentor.get_val_transform()(image, mask)

        return image_tensor, mask_tensor, sample_id, image_path


def create_segmentation_dataloaders(
    image_path: Optional[str] = None,
    mask_path: Optional[str] = None,
    normalize: bool = True,
    img_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
    val_split: float = 0.1,
    test_split: float = 0.1,
    config: Optional[Dict] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, object]]:
    cfg = dict(config or {})
    cfg["img_size"] = int(img_size)
    cfg["normalize"] = bool(normalize)
    cfg["num_classes"] = int(cfg.get("num_classes", 1))
    cfg["image_path"] = image_path or cfg.get("image_path")
    cfg["mask_path"] = mask_path or cfg.get("mask_path")

    if not cfg.get("image_path") or not cfg.get("mask_path"):
        raise ValueError("create_segmentation_dataloaders requires both image_path and mask_path.")

    inspection_kwargs = {
        "image_folder": cfg.get("image_path"),
        "mask_folder": cfg.get("mask_path"),
        "seed": seed,
        "val_split": val_split,
        "test_split": test_split,
        "config": cfg,
        "verbose": False,
    }
    inspection_dataset = SegmentationDataset(split="all", **inspection_kwargs)
    dataset_info = _inspect_segmentation_dataset(
        samples=inspection_dataset.samples,
        requested_num_classes=cfg["num_classes"],
        config=cfg,
    )

    cfg["num_classes"] = int(dataset_info["num_classes"])
    cfg["class_names"] = list(dataset_info["class_names"])

    augmentor = SegmentationAugmentor(
        img_size=img_size,
        num_classes=cfg["num_classes"],
        normalize=normalize,
        mean=cfg.get("mean"),
        std=cfg.get("std"),
        mask_threshold=cfg.get("mask_threshold"),
    )

    common_kwargs = {
        "image_folder": cfg.get("image_path"),
        "mask_folder": cfg.get("mask_path"),
        "seed": seed,
        "val_split": val_split,
        "test_split": test_split,
        "config": cfg,
    }

    verbose = bool(cfg.get("verbose", True))
    train_dataset = SegmentationDataset(split="train", verbose=verbose, **common_kwargs)
    val_dataset = SegmentationDataset(split="val", verbose=verbose, **common_kwargs)
    test_dataset = SegmentationDataset(split="test", verbose=verbose, **common_kwargs)

    train_dataset.set_transform(augmentor.get_train_transform())
    val_dataset.set_transform(augmentor.get_val_transform())
    test_dataset.set_transform(augmentor.get_test_transform())

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, dataset_info
