"""Simplified optical degradation: y = D(x) + n.

D(x) = k * x    convolution with a Gaussian point-spread function (PSF) of std `sigma_b` pixels
n ~ N(0, sigma_n^2)    additive Gaussian noise, std on the [0, 1] intensity scale

Everything here is written in PyTorch and is differentiable with respect to x, so the SAME blur
operator is used (a) to create training data and (b) inside the physics-informed loss.
Images are tensors of shape (B, C, H, W) with values in [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_MIN_SIGMA = 1e-3  # below this the kernel is numerically a delta function (identity)


def gaussian_kernel_1d(sigma: torch.Tensor, radius: int) -> torch.Tensor:
    """Normalised 1-D Gaussian kernels, one per sample. sigma: (B,) -> (B, 2*radius+1)."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    sigma = sigma.clamp(min=_MIN_SIGMA)
    coords = torch.arange(-radius, radius + 1, dtype=sigma.dtype, device=sigma.device)
    k = torch.exp(-0.5 * (coords[None, :] / sigma[:, None]) ** 2)
    return k / k.sum(dim=1, keepdim=True)


def kernel_radius(max_sigma: float) -> int:
    """Kernel half-width that captures +-3 sigma of the Gaussian (at least 1 pixel)."""
    return max(1, int(math.ceil(3.0 * float(max_sigma))))


def gaussian_blur(x: torch.Tensor, sigma, radius: int | None = None) -> torch.Tensor:
    """Blur with a Gaussian PSF using separable convolution and reflect padding.

    A 2-D Gaussian is separable: k2d(u, v) = k1d(u) * k1d(v), so a 2-D convolution equals two 1-D
    ones (cheaper). `sigma` may be a float or a tensor of shape (B,) (one blur strength per image).
    """
    if x.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got shape {tuple(x.shape)}")
    B, C, H, W = x.shape
    sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1)
    if sigma.numel() == 1:
        sigma = sigma.expand(B)
    if sigma.numel() != B:
        raise ValueError(f"sigma must be a scalar or have {B} entries, got {sigma.numel()}")
    if radius is None:
        radius = kernel_radius(float(sigma.max()))
    if radius >= min(H, W):
        raise ValueError(f"kernel radius {radius} too large for image of size {H}x{W}")
    k = gaussian_kernel_1d(sigma, radius)                       # (B, K)
    K = 2 * radius + 1
    k = k.repeat_interleave(C, dim=0)                           # (B*C, K)
    z = x.reshape(1, B * C, H, W)
    z = F.pad(z, (radius, radius, 0, 0), mode="reflect")
    z = F.conv2d(z, k.view(B * C, 1, 1, K), groups=B * C)       # horizontal pass
    z = F.pad(z, (0, 0, radius, radius), mode="reflect")
    z = F.conv2d(z, k.view(B * C, 1, K, 1), groups=B * C)       # vertical pass
    return z.reshape(B, C, H, W)


def add_gaussian_noise(x: torch.Tensor, sigma_n, generator: torch.Generator | None = None) -> torch.Tensor:
    """Add N(0, sigma_n^2) noise. sigma_n: float or (B,). Noise is drawn on CPU for reproducibility."""
    sigma_n = torch.as_tensor(sigma_n, dtype=x.dtype, device=x.device).reshape(-1, 1, 1, 1)
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)
    return x + sigma_n * noise


def degrade(x: torch.Tensor, sigma_b, sigma_n, generator: torch.Generator | None = None,
            clip: bool = True, radius: int | None = None) -> torch.Tensor:
    """Full forward model y = D(x) + n (optionally clipped to the valid intensity range).

    Clipping mimics a sensor with limited range but makes the model slightly non-linear.
    """
    y = gaussian_blur(x, sigma_b, radius=radius)
    y = add_gaussian_noise(y, sigma_n, generator)
    return y.clamp(0.0, 1.0) if clip else y


@dataclass
class DegradationSampler:
    """Draws random (sigma_b, sigma_n) per training sample from configured ranges.

    With probability `p_skip_blur` a sample gets no blur (noise-only), with `p_skip_noise` no
    noise (blur-only), so the model also sees the single-degradation cases.
    """
    blur_sigma: tuple = (0.5, 3.0)
    noise_sigma: tuple = (0.01, 0.08)
    p_skip_blur: float = 0.15
    p_skip_noise: float = 0.15

    @classmethod
    def from_config(cls, cfg: dict) -> "DegradationSampler":
        d = cfg["degradation"]["train"]
        return cls(tuple(d["blur_sigma"]), tuple(d["noise_sigma"]), d["p_skip_blur"], d["p_skip_noise"])

    @property
    def max_radius(self) -> int:
        return kernel_radius(self.blur_sigma[1])

    def sample(self, batch_size: int, generator: torch.Generator | None = None):
        lo_b, hi_b = self.blur_sigma
        lo_n, hi_n = self.noise_sigma
        u = torch.rand(batch_size, 3, generator=generator)
        sigma_b = lo_b + (hi_b - lo_b) * u[:, 0]
        sigma_n = lo_n + (hi_n - lo_n) * u[:, 1]
        skip = torch.rand(batch_size, 2, generator=generator)
        # blur "skipped" -> sigma_b = 0 -> identity kernel
        sigma_b = torch.where(skip[:, 0] < self.p_skip_blur, torch.zeros_like(sigma_b), sigma_b)
        sigma_n = torch.where(skip[:, 1] < self.p_skip_noise, torch.zeros_like(sigma_n), sigma_n)
        return sigma_b, sigma_n

    def is_seen(self, sigma_b: float, sigma_n: float) -> bool:
        """True if a level lies inside the training ranges (0 counts as seen because of p_skip)."""
        b_ok = sigma_b == 0 or self.blur_sigma[0] <= sigma_b <= self.blur_sigma[1]
        n_ok = sigma_n == 0 or self.noise_sigma[0] <= sigma_n <= self.noise_sigma[1]
        return bool(b_ok and n_ok)
