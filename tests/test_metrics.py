import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from src.evaluation.metrics import mae, mse, psnr, ssim


def test_known_psnr_value():
    a = torch.zeros(1, 1, 8, 8); b = torch.full((1, 1, 8, 8), 0.1)
    assert float(psnr(a, b)) == pytest.approx(20.0, abs=1e-4)      # MSE 0.01 -> 20 dB


def test_identical_images():
    x = torch.rand(2, 1, 32, 32)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-5)
    assert float(mse(x, x).max()) == 0 and float(mae(x, x).max()) == 0
    assert torch.isfinite(psnr(x, x)).all()


def test_mae_mse_values():
    a = torch.zeros(1, 1, 4, 4); b = torch.zeros(1, 1, 4, 4); b[..., :2] = 1.0
    assert float(mae(a, b)) == pytest.approx(0.5) and float(mse(a, b)) == pytest.approx(0.5)


def test_ssim_matches_skimage():
    rng = np.random.default_rng(0)
    x = rng.random((64, 64)).astype(np.float64)
    y = np.clip(x + 0.1 * rng.standard_normal((64, 64)), 0, 1)
    ref = structural_similarity(x, y, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    ours = float(ssim(torch.tensor(x)[None, None], torch.tensor(y)[None, None]))
    assert ours == pytest.approx(ref, abs=2e-3)


def test_ssim_decreases_with_noise():
    x = torch.rand(1, 1, 48, 48)
    assert ssim(x, (x + 0.3 * torch.randn_like(x)).clamp(0, 1)) < ssim(x, (x + 0.05 * torch.randn_like(x)).clamp(0, 1))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 9))
