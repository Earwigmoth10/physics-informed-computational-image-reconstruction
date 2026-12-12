"""Classical, training-free baselines with a KNOWN Gaussian PSF.

Wiener:   X_hat(f) = conj(H(f)) / (|H(f)|^2 + K) * Y(f)
          H = OTF (Fourier transform of the PSF); K ~ noise-to-signal power ratio (here tuned on validation data).
Richardson-Lucy: multiplicative iterative update, derived for Poisson noise (a model mismatch for our Gaussian noise).

Both assume a known, shift-invariant PSF. In evaluation they are even given the true blur sigma, which
favours them compared with a blind setting. Images: (B, C, H, W) tensors in [0, 1].
"""
from __future__ import annotations

import numpy as np
import torch

from src.degradation.optical_degradation import gaussian_blur, kernel_radius


def _psf_otf(sigma: float, shape: tuple[int, int]) -> np.ndarray:
    """Optical transfer function of a Gaussian PSF on an (H, W) grid (analytic, periodic)."""
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))


def wiener_deconvolve(y: torch.Tensor, sigma_b: float, K: float) -> torch.Tensor:
    """Wiener deconvolution of a batch with one blur sigma. Reflect-pads to limit boundary ringing."""
    if K <= 0:
        raise ValueError("K must be > 0")
    if sigma_b <= 1e-3:
        return y.clone()
    pad = kernel_radius(sigma_b) * 2
    arr = y.detach().cpu().numpy().astype(np.float64)
    out = np.empty_like(arr)
    for b in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            p = np.pad(arr[b, c], pad, mode="reflect")
            H = _psf_otf(sigma_b, p.shape)
            X = np.conj(H) / (np.abs(H) ** 2 + K) * np.fft.fft2(p)
            out[b, c] = np.real(np.fft.ifft2(X))[pad:-pad, pad:-pad]
    return torch.from_numpy(out).to(y.dtype).clamp(0, 1)


def richardson_lucy(y: torch.Tensor, sigma_b: float, n_iter: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Richardson-Lucy deconvolution. The Gaussian PSF is symmetric, so the adjoint equals the blur itself."""
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")
    if sigma_b <= 1e-3:
        return y.clone()
    yy = y.clamp(min=eps)
    est = yy.clone()
    for _ in range(n_iter):
        ratio = yy / gaussian_blur(est, sigma_b).clamp(min=eps)
        est = est * gaussian_blur(ratio, sigma_b)
    return est.clamp(0, 1)
