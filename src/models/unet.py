"""A small, standard U-Net for image reconstruction.

Encoder: [Conv-BN-ReLU] x2 then 2x2 max-pool, repeated `depth` times (halves resolution, doubles channels).
Bottleneck: one more double-conv block.
Decoder: 2x2 transposed conv (doubles resolution), concatenate the matching encoder feature map
(skip connection, which restores fine detail the pooling discarded), then a double-conv block.
Head: 1x1 conv to the output channels. With `residual=True` the network predicts a correction that
is added to its input: x_hat = y + net(y). Reconstruction is mostly "keep the image, fix what is
wrong", so this is easier to learn than predicting the whole image.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int | None = None,
                 base_channels: int = 32, depth: int = 3, residual: bool = True):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if residual and out_channels != in_channels:
            raise ValueError("residual=True needs out_channels == in_channels")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.base_channels, self.depth, self.residual = base_channels, depth, residual

        chans = [base_channels * 2 ** i for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chans[:-1]:
            self.encoders.append(DoubleConv(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chans[-2], chans[-1])
        self.upconvs, self.decoders = nn.ModuleList(), nn.ModuleList()
        for c_hi, c_lo in zip(chans[:0:-1], chans[-2::-1]):
            self.upconvs.append(nn.ConvTranspose2d(c_hi, c_lo, 2, stride=2))
            self.decoders.append(DoubleConv(2 * c_lo, c_lo))
        self.head = nn.Conv2d(chans[0], out_channels, 1)
        if residual:
            # Start as the identity map (x_hat = y) and learn only the correction. Without this the
            # untrained network adds large random values to the input and training starts far from a sensible output.
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def config(self) -> dict:
        return {"in_channels": self.in_channels, "out_channels": self.out_channels,
                "base_channels": self.base_channels, "depth": self.depth, "residual": self.residual}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected (B, {self.in_channels}, H, W), got {tuple(x.shape)}")
        H, W = x.shape[-2:]
        m = 2 ** self.depth  # spatial size must be divisible by 2^depth for pooling/upsampling to match
        ph, pw = (-H) % m, (-W) % m
        z = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        skips = []
        for enc in self.encoders:
            z = enc(z)
            skips.append(z)
            z = self.pool(z)
        z = self.bottleneck(z)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            z = dec(torch.cat([up(z), skip], dim=1))
        out = self.head(z)[..., :H, :W]
        return x + out if self.residual else out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
