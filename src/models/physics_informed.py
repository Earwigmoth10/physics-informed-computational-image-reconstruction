"""Model B: the SAME U-Net architecture as Model A, plus the known optical operator.

What makes it physics-informed is not the layers (they are identical to Model A, which keeps the
comparison fair) but that the training objective can call the degradation operator D on the network
output and compare D(x_hat) with the observation y. See src/losses/reconstruction_loss.py.
Because the operator is only used in the loss, inference cost and checkpoint format are the same as Model A.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.degradation.optical_degradation import gaussian_blur
from src.models.unet import UNet


class BlurOperator(nn.Module):
    """The known forward operator D (Gaussian PSF convolution). It has no learnable parameters."""

    def __init__(self, radius: int):
        super().__init__()
        self.radius = radius

    def forward(self, x: torch.Tensor, sigma_b) -> torch.Tensor:
        return gaussian_blur(x, sigma_b, radius=self.radius)


class PhysicsInformedUNet(UNet):
    """U-Net + access to D. `reblur` returns D(x_hat); gradients flow through it back to the network."""

    def __init__(self, *args, operator_radius: int = 9, **kwargs):
        super().__init__(*args, **kwargs)
        self.operator = BlurOperator(operator_radius)

    def reblur(self, x_hat: torch.Tensor, sigma_b) -> torch.Tensor:
        return self.operator(x_hat, sigma_b)


def build_model(cfg: dict, in_ch: int, mode: str, operator_radius: int) -> UNet:
    """mode 'unet' -> Model A, 'physics' -> Model B. Both share the architecture settings in cfg['model']."""
    m = cfg["model"]
    kw = dict(in_channels=in_ch, base_channels=m["base_channels"], depth=m["depth"], residual=m["residual"])
    if mode == "unet":
        return UNet(**kw)
    if mode == "physics":
        return PhysicsInformedUNet(operator_radius=operator_radius, **kw)
    raise ValueError(f"unknown mode {mode!r}; expected 'unet' or 'physics'")
