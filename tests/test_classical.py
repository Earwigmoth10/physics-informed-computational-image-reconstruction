import torch

from src.classical.deconvolution import richardson_lucy, wiener_deconvolve
from src.degradation.optical_degradation import degrade
from src.evaluation.metrics import psnr
from src.utils.reproducibility import make_generator


def _smooth_image():
    torch.manual_seed(0)
    x = torch.zeros(1, 1, 96, 96)
    x[..., 20:60, 30:70] = 0.8
    x[..., 60:80, 10:50] = 0.4
    return x


def test_wiener_improves_over_blurred_input_when_noise_is_small():
    x = _smooth_image()
    y = degrade(x, 2.0, 0.005, generator=make_generator(0))
    assert float(psnr(wiener_deconvolve(y, 2.0, 1e-3), x)) > float(psnr(y, x)) + 1.0


def test_richardson_lucy_improves_over_blurred_input():
    x = _smooth_image()
    y = degrade(x, 2.0, 0.0, generator=make_generator(0))
    assert float(psnr(richardson_lucy(y, 2.0, 20), x)) > float(psnr(y, x))


def test_zero_blur_returns_input_and_outputs_are_in_range():
    y = torch.rand(1, 1, 32, 32)
    assert torch.equal(wiener_deconvolve(y, 0.0, 0.01), y) and torch.equal(richardson_lucy(y, 0.0), y)
    out = wiener_deconvolve(y, 1.0, 0.01)
    assert out.shape == y.shape and out.min() >= 0 and out.max() <= 1
