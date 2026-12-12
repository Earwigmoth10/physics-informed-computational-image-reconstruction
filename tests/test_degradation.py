import pytest
import torch

from src.degradation.optical_degradation import (DegradationSampler, add_gaussian_noise, degrade,
                                                 gaussian_blur, gaussian_kernel_1d)
from src.utils.reproducibility import make_generator


def test_kernel_is_normalised_and_symmetric():
    k = gaussian_kernel_1d(torch.tensor([0.7, 2.0]), radius=6)
    assert k.shape == (2, 13)
    assert torch.allclose(k.sum(1), torch.ones(2), atol=1e-6)
    assert torch.allclose(k, k.flip(1), atol=1e-7)


def test_zero_sigma_is_identity():
    x = torch.rand(2, 1, 32, 32)
    assert torch.allclose(gaussian_blur(x, 0.0, radius=3), x, atol=1e-5)


def test_blur_preserves_mean_and_reduces_variance():
    x = torch.rand(1, 1, 64, 64)
    y = gaussian_blur(x, 2.0)
    assert y.shape == x.shape
    assert abs(float(y.mean() - x.mean())) < 0.02
    assert y.var() < x.var()


def test_stronger_blur_removes_more_detail():
    x = torch.rand(1, 1, 64, 64)
    assert gaussian_blur(x, 3.0, radius=9).var() < gaussian_blur(x, 1.0, radius=9).var()


def test_per_sample_sigma_matches_single_sigma():
    x = torch.rand(2, 1, 40, 40)
    both = gaussian_blur(x, torch.tensor([1.0, 3.0]), radius=9)
    assert torch.allclose(both[0:1], gaussian_blur(x[0:1], 1.0, radius=9), atol=1e-5)
    assert torch.allclose(both[1:2], gaussian_blur(x[1:2], 3.0, radius=9), atol=1e-5)


def test_blur_matches_2d_gaussian_on_impulse():
    x = torch.zeros(1, 1, 31, 31); x[0, 0, 15, 15] = 1.0
    y = gaussian_blur(x, 2.0, radius=8)
    k = gaussian_kernel_1d(torch.tensor([2.0]), 8)[0]
    expected = k[:, None] * k[None, :]
    assert torch.allclose(y[0, 0, 7:24, 7:24], expected, atol=1e-6)


def test_noise_statistics_and_reproducibility():
    x = torch.full((1, 1, 200, 200), 0.5)
    n1 = add_gaussian_noise(x, 0.05, make_generator(3)) - x
    n2 = add_gaussian_noise(x, 0.05, make_generator(3)) - x
    assert torch.equal(n1, n2)
    assert abs(float(n1.std()) - 0.05) < 0.003
    assert abs(float(n1.mean())) < 0.003


def test_degrade_clips_and_is_differentiable():
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    y = degrade(x, 1.5, 0.2, generator=make_generator(0))
    assert y.min() >= 0 and y.max() <= 1
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_blur_input_validation():
    with pytest.raises(ValueError):
        gaussian_blur(torch.rand(1, 32, 32), 1.0)
    with pytest.raises(ValueError):
        gaussian_blur(torch.rand(1, 1, 8, 8), 5.0)        # kernel larger than the image
    with pytest.raises(ValueError):
        gaussian_blur(torch.rand(2, 1, 32, 32), torch.tensor([1.0, 2.0, 3.0]))


def test_sampler_ranges_and_seen_flag():
    s = DegradationSampler((0.5, 3.0), (0.01, 0.08), 0.2, 0.2)
    sb, sn = s.sample(2000, make_generator(0))
    assert ((sb == 0) | ((sb >= 0.5) & (sb <= 3.0))).all()
    assert ((sn == 0) | ((sn >= 0.01) & (sn <= 0.08))).all()
    assert 0.1 < float((sb == 0).float().mean()) < 0.3
    assert s.is_seen(2.0, 0.05) and s.is_seen(0.0, 0.02) and not s.is_seen(4.0, 0.0) and not s.is_seen(1.0, 0.12)
