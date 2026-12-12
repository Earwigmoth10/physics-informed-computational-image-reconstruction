"""Image loading, cropping, augmentation and tensor conversion.

Normalisation choice: pixels are scaled to [0, 1] (uint8 / 255) and NOT mean/std standardised.
The degradation operator, noise level (sigma_n) and metrics (PSNR/SSIM with data range 1) are
all defined on the [0, 1] intensity scale, so keeping that scale avoids converting back and forth.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def load_image(path, color: str = "grayscale") -> np.ndarray:
    """Load an image as float32 array (H, W, C) in [0, 1]. C = 1 (grayscale) or 3 (rgb)."""
    if color not in ("grayscale", "rgb"):
        raise ValueError(f"color must be 'grayscale' or 'rgb', got {color!r}")
    with Image.open(path) as im:
        im = im.convert("L" if color == "grayscale" else "RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr[..., None] if arr.ndim == 2 else arr


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """(H, W, C) float array -> (C, H, W) float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def to_numpy_image(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) tensor -> (H, W, C) numpy array clipped to [0, 1]."""
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def random_crop(arr: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = arr.shape[:2]
    if h < size or w < size:
        raise ValueError(f"image {h}x{w} is smaller than the requested patch size {size}")
    top = int(rng.integers(0, h - size + 1))
    left = int(rng.integers(0, w - size + 1))
    return arr[top:top + size, left:left + size]


def center_crop(arr: np.ndarray, size: int | None) -> np.ndarray:
    """Centre crop to size x size (or the largest possible square if the image is smaller)."""
    if size is None:
        return arr
    h, w = arr.shape[:2]
    ch, cw = min(size, h), min(size, w)
    top, left = (h - ch) // 2, (w - cw) // 2
    return arr[top:top + ch, left:left + cw]


def augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random horizontal/vertical flip and a random multiple-of-90-degree rotation.

    These keep the image statistics (and the isotropic Gaussian blur model) intact. Used for
    training only; validation and test use fixed, non-augmented crops.
    """
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    if rng.random() < 0.5:
        arr = arr[::-1, :]
    arr = np.rot90(arr, k=int(rng.integers(0, 4)))
    return np.ascontiguousarray(arr)
