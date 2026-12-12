import pytest
import torch

from src.degradation.optical_degradation import gaussian_blur
from src.losses.reconstruction_loss import CombinedLoss
from src.models.physics_informed import PhysicsInformedUNet, build_model
from src.models.unet import UNet, count_parameters


@pytest.mark.parametrize("size", [(64, 64), (50, 70), (33, 31)])
@pytest.mark.parametrize("ch", [1, 3])
def test_unet_output_shape_any_size(size, ch):
    m = UNet(in_channels=ch, base_channels=4, depth=3).eval()
    x = torch.rand(2, ch, *size)
    assert m(x).shape == x.shape


def test_unet_rejects_wrong_channels():
    with pytest.raises(ValueError):
        UNet(in_channels=1, base_channels=4)(torch.rand(1, 3, 32, 32))


def test_residual_network_starts_as_identity():
    x = torch.rand(1, 1, 32, 32)
    assert torch.allclose(UNet(in_channels=1, base_channels=4, depth=2, residual=True).eval()(x), x)
    assert not torch.allclose(UNet(in_channels=1, base_channels=4, depth=2, residual=False).eval()(x), x)


def test_model_a_and_b_have_identical_architecture_and_checkpoints():
    cfg = {"model": {"base_channels": 4, "depth": 2, "residual": True}}
    a, b = build_model(cfg, 1, "unet", 9), build_model(cfg, 1, "physics", 9)
    assert isinstance(b, PhysicsInformedUNet) and count_parameters(a) == count_parameters(b)
    assert list(a.state_dict()) == list(b.state_dict())
    b.load_state_dict(a.state_dict())
    with pytest.raises(ValueError):
        build_model(cfg, 1, "other", 9)


def test_lambda_zero_equals_reconstruction_loss():
    m = build_model({"model": {"base_channels": 4, "depth": 2, "residual": True}}, 1, "physics", 9)
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32)
    x_hat = m(y)
    total, parts = CombinedLoss("l1", "l1", 0.0)(m, x_hat, x, y, torch.tensor([1.0, 2.0]))
    assert float(total.detach()) == pytest.approx(float((x_hat - x).abs().mean().detach()))
    assert parts["dc"] == 0.0


def test_data_consistency_term_is_zero_for_exact_reblur_and_adds_to_loss():
    m = build_model({"model": {"base_channels": 4, "depth": 2, "residual": True}}, 1, "physics", 9)
    x = torch.rand(2, 1, 32, 32)
    sb = torch.tensor([1.0, 2.0])
    y_clean = gaussian_blur(x, sb, radius=9)                   # noise-free observation
    _, parts = CombinedLoss("l1", "l1", 1.0)(m, x, x, y_clean, sb)   # pretend network output = ground truth
    assert parts["dc"] == pytest.approx(0.0, abs=1e-6)
    y_other = torch.rand_like(x)
    total, parts = CombinedLoss("l1", "l1", 0.5)(m, x, x, y_other, sb)
    assert parts["dc"] > 0 and float(total) == pytest.approx(0.5 * parts["dc"], rel=1e-4)


def test_physics_loss_sends_gradient_through_the_operator_to_the_network():
    m = build_model({"model": {"base_channels": 4, "depth": 2, "residual": False}}, 1, "physics", 9)
    y = torch.rand(2, 1, 32, 32)
    x_hat = m(y)
    # only the data-consistency term (zero reconstruction weight is emulated by using x_hat as the target)
    _, _ = CombinedLoss("l1", "l1", 1.0)(m, x_hat, x_hat.detach(), y, torch.tensor([1.5, 1.5]))
    loss = torch.nn.functional.l1_loss(m.reblur(x_hat, torch.tensor([1.5, 1.5])), y)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_physics_loss_requires_physics_model():
    plain = UNet(1, base_channels=4, depth=2)
    x = torch.rand(1, 1, 32, 32)
    with pytest.raises(TypeError):
        CombinedLoss("l1", "l1", 0.1)(plain, plain(x), x, x, torch.tensor([1.0]))
    with pytest.raises(ValueError):
        CombinedLoss("l1", "l1", -1.0)
    with pytest.raises(ValueError):
        CombinedLoss("huber")
