"""Image measurements that matter for blur/noise reconstruction (Phase 3).

Mean / std / histogram  -> brightness range and normalisation sanity check
Contrast (RMS = std)    -> how visible noise is against the signal
Gradient magnitude      -> how much edge detail there is for blur to destroy
Radial power spectrum   -> how much image energy lives at high spatial frequencies (cf. the OTF)
"""
from __future__ import annotations

import numpy as np


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude of a 2-D image in [0, 1]."""
    gy, gx = np.gradient(gray.astype(np.float64))
    return np.hypot(gx, gy)


def radial_power_spectrum(gray: np.ndarray, n_bins: int = 64):
    """Radially averaged power spectrum. Returns (frequency in cycles/pixel, mean power)."""
    g = gray.astype(np.float64) - gray.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))  # window reduces edge leakage
    power = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.hypot(fx, fy)
    edges = np.linspace(0, 0.5, n_bins + 1)
    which = np.digitize(r.ravel(), edges) - 1
    prof = np.zeros(n_bins)
    for b in range(n_bins):
        sel = which == b
        prof[b] = power.ravel()[sel].mean() if sel.any() else np.nan
    return 0.5 * (edges[:-1] + edges[1:]), prof


def image_statistics(arr: np.ndarray) -> dict:
    """Per-image summary from an (H, W, C) array in [0, 1] (computed on the luminance channel)."""
    gray = arr.mean(axis=2) if arr.shape[2] == 3 else arr[..., 0]
    gm = gradient_magnitude(gray)
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),                 # RMS contrast
        "min": float(gray.min()),
        "max": float(gray.max()),
        "mean_gradient": float(gm.mean()),
        "edge_fraction": float((gm > 0.05).mean()),  # fraction of pixels with a clear edge
        "height": int(arr.shape[0]),
        "width": int(arr.shape[1]),
    }
