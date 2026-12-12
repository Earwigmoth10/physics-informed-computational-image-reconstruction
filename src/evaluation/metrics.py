"""Image-quality metrics, all per image (return shape (B,)). Inputs: (B, C, H, W) in [0, data_range].

MSE / MAE : average pixel error. PSNR = 10 log10(range^2 / MSE): log-scaled MSE; ignores image structure.
SSIM      : compares local mean (luminance), variance (contrast) and covariance (structure) in an
            11x11 Gaussian window (sigma 1.5). Closer to perception than PSNR but still a proxy.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _check(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError(f"expected two (B, C, H, W) tensors of equal shape, got {tuple(a.shape)} and {tuple(b.shape)}")


def mse(a, b):
    _check(a, b)
    return ((a - b) ** 2).flatten(1).mean(1)


def mae(a, b):
    _check(a, b)
    return (a - b).abs().flatten(1).mean(1)


def psnr(a, b, data_range: float = 1.0):
    err = mse(a, b).clamp(min=1e-10)  # avoids inf for identical images
    return 10.0 * torch.log10(data_range ** 2 / err)


def _window(size: int, sigma: float, channels: int, dtype, device):
    c = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2
    g = torch.exp(-0.5 * (c / sigma) ** 2)
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(a, b, data_range: float = 1.0, window_size: int = 11, sigma: float = 1.5):
    _check(a, b)
    if min(a.shape[-2:]) < window_size:
        raise ValueError(f"image smaller than the SSIM window ({window_size})")
    C = a.shape[1]
    w = _window(window_size, sigma, C, a.dtype, a.device)
    conv = lambda t: F.conv2d(t, w, groups=C)  # noqa: E731 ('valid' convolution: no border padding)
    mu_a, mu_b = conv(a), conv(b)
    var_a = conv(a * a) - mu_a ** 2
    var_b = conv(b * b) - mu_b ** 2
    cov = conv(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.flatten(1).mean(1)


def all_metrics(x_hat, x) -> dict[str, torch.Tensor]:
    x_hat = x_hat.clamp(0, 1)
    return {"psnr": psnr(x_hat, x), "ssim": ssim(x_hat, x), "mae": mae(x_hat, x), "mse": mse(x_hat, x)}
