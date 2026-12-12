"""Training objectives.

Model A:  L_A = L_rec(x_hat, x)
Model B:  L_B = L_rec(x_hat, x) + lambda * L_dc(D(x_hat), y)

L_rec   : distance between the reconstruction and the clean ground truth.
L_dc    : "data consistency": if x_hat were the true scene, re-applying the known optical operator
          should reproduce what the sensor recorded. D(x_hat) is compared with y (without noise
          modelling, see caveat below).

Caveat (documented in research/research_background.md): y contains noise n. Even for x_hat = x we have
D(x_hat) - y = -n != 0, so a large lambda pushes the network to reproduce the noise. This is why
lambda is tuned on the validation set and why lambda -> 0 (= Model A) is part of the ablation.
Note that subtracting an expected-noise constant from L_dc would NOT change its gradient, so no such
"noise-aware" variant is implemented.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _distance(kind: str):
    if kind == "l1":
        return F.l1_loss
    if kind == "l2":
        return F.mse_loss
    raise ValueError(f"unknown loss type {kind!r}; expected 'l1' or 'l2'")


class ReconstructionLoss(nn.Module):
    def __init__(self, kind: str = "l1"):
        super().__init__()
        self.fn = _distance(kind)

    def forward(self, x_hat, x):
        return self.fn(x_hat, x)


class DataConsistencyLoss(nn.Module):
    def __init__(self, kind: str = "l1"):
        super().__init__()
        self.fn = _distance(kind)

    def forward(self, reblurred, y):
        return self.fn(reblurred, y)


class CombinedLoss(nn.Module):
    """Wraps both objectives. With lam == 0 (or a model without `reblur`) it is exactly Model A's loss."""

    def __init__(self, rec_type: str = "l1", dc_type: str = "l1", lam: float = 0.0):
        super().__init__()
        if lam < 0:
            raise ValueError("lambda must be >= 0")
        self.rec, self.dc, self.lam = ReconstructionLoss(rec_type), DataConsistencyLoss(dc_type), float(lam)

    def forward(self, model, x_hat, x, y, sigma_b):
        l_rec = self.rec(x_hat, x)
        if self.lam == 0.0:
            return l_rec, {"rec": float(l_rec.detach()), "dc": 0.0}
        if not hasattr(model, "reblur"):
            raise TypeError("physics-informed loss needs a model with a `reblur` method (PhysicsInformedUNet)")
        l_dc = self.dc(model.reblur(x_hat, sigma_b.to(x_hat.device)), y)
        return l_rec + self.lam * l_dc, {"rec": float(l_rec.detach()), "dc": float(l_dc.detach())}
