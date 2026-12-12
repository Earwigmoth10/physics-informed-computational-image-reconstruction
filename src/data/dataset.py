"""Split handling and PyTorch datasets.

Splits are made on ORIGINAL images before any patch extraction or degradation, so no patch of a
test image can ever appear in training (no data leakage).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import augment, center_crop, load_image, random_crop, to_tensor


def split_paths(paths, train_frac: float, val_frac: float, seed: int) -> dict[str, list[str]]:
    """Deterministic image-level split. Test gets the remainder; each split gets >= 1 image."""
    paths = sorted(str(p) for p in paths)
    n = len(paths)
    if n < 3:
        raise ValueError(f"need at least 3 images to make train/val/test splits, got {n}")
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("train and val fractions must be in (0,1) and sum to less than 1")
    order = np.random.default_rng(seed).permutation(n)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_train + n_val >= n:  # keep at least one test image
        n_train = n - n_val - 1
    idx_train, idx_val, idx_test = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
    return {
        "train": sorted(paths[i] for i in idx_train),
        "val": sorted(paths[i] for i in idx_val),
        "test": sorted(paths[i] for i in idx_test),
    }


def assert_no_leakage(splits: dict[str, list[str]]) -> None:
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(splits[names[i]]) & set(splits[names[j]])
            if overlap:
                raise AssertionError(f"Leakage: {len(overlap)} images in both {names[i]} and {names[j]}")


def save_splits(splits: dict, path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta or {}, "splits": splits}, f, indent=2)


def load_splits(path) -> dict[str, list[str]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py first.")
    with open(path, "r", encoding="utf-8") as f:
        splits = json.load(f)["splits"]
    assert_no_leakage(splits)
    return splits


class PatchDataset(Dataset):
    """Training data: random patches (+ optional augmentation) from the training images.

    Each epoch yields `len(paths) * patches_per_image` patches. Call `set_epoch(e)` once per epoch
    so patch positions differ between epochs but stay reproducible for a given seed.
    Returns the CLEAN patch only; the degradation is applied later on the whole batch.
    """

    def __init__(self, paths, patch_size: int, color: str = "grayscale",
                 patches_per_image: int = 8, do_augment: bool = True, seed: int = 0):
        if not paths:
            raise ValueError("PatchDataset needs at least one image path")
        if patch_size < 16:
            raise ValueError("patch_size should be at least 16")
        self.paths, self.patch_size, self.color = list(paths), patch_size, color
        self.patches_per_image, self.do_augment, self.seed, self.epoch = patches_per_image, do_augment, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.paths) * self.patches_per_image

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        arr = load_image(self.paths[idx % len(self.paths)], self.color)
        arr = random_crop(arr, self.patch_size, rng)
        if self.do_augment:
            arr = augment(arr, rng)
        return to_tensor(arr)


class FixedCropDataset(Dataset):
    """Validation/test data: one deterministic centre crop per image, no augmentation."""

    def __init__(self, paths, crop_size: int | None, color: str = "grayscale"):
        if not paths:
            raise ValueError("FixedCropDataset needs at least one image path")
        self.paths, self.crop_size, self.color = list(paths), crop_size, color

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return to_tensor(center_crop(load_image(self.paths[idx], self.color), self.crop_size))
