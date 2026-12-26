import math

import pytest
import torch
from torch.utils.data import DataLoader

from sgm.modules.autoencoding.losses import HaarWaveletLoss, discriminator_loss
from sgm.modules.autoencoding.losses.discriminator_loss import (
    GeneralLPIPSWithDiscriminator,
    build_pixel_loss,
)


class FrameMSE(torch.nn.Module):
    """Stand in for LPIPS with the same per-image output shape, without loading VGG."""

    def forward(self, x, y):
        assert x.ndim == 4 and x.shape == y.shape
        return (x - y).square().mean(dim=(1, 2, 3), keepdim=True)


@pytest.fixture(autouse=True)
def replace_lpips(monkeypatch):
    monkeypatch.setattr(discriminator_loss, "LPIPS", FrameMSE)


@pytest.mark.parametrize(
    "pixel_loss, expected",
    [
        ("l1", [2.0, 0.0, 0.5]),
        ("l2", [4.0, 0.0, 0.25]),
        ("charbonnier", [math.sqrt(4 + 1e-6), 1e-3, math.sqrt(0.25 + 1e-6)]),
        ({"l1": 0.5, "l2": 2.0}, [9.0, 0.0, 0.75]),
    ],
)
def test_pixel_loss(pixel_loss, expected):
    x = torch.tensor([-2.0, 0.0, 0.5])
    loss = build_pixel_loss(pixel_loss)(x, torch.zeros_like(x))
    torch.testing.assert_close(loss, torch.tensor(expected))


@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (2, 3, 5, 8, 8)])
@pytest.mark.parametrize("use_mean", [False, True])
def test_framewise_reconstruction_loss(shape, use_mean):
    criterion = GeneralLPIPSWithDiscriminator(
        disc_start=0,
        disc_weight=0,
        dims=len(shape) - 2,
        perceptual_weight=0.25,
        use_mean=use_mean,
    )
    x = torch.randn(shape)
    rec = torch.randn(shape, requires_grad=True)
    loss, log = criterion(
        x, rec, optimizer_idx=0, global_step=1, last_layer=rec, regularization_log={}
    )
    error = rec - x
    frame_mse = error.square().mean(dim=(1, -2, -1))
    metrics = criterion.get_metrics(x, rec)
    torch.testing.assert_close(metrics["lpips"].flatten(), frame_mse.flatten())
    expected = error.abs().mean() + 0.25 * frame_mse.mean()
    torch.testing.assert_close(log["train/loss/rec"], expected)
    if not use_mean:
        expected = expected * error.numel() / frame_mse.numel()
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("shape", [(2, 3, 16, 16), (2, 3, 5, 16, 16)])
def test_adversarial_start_and_detach(shape):
    criterion = GeneralLPIPSWithDiscriminator(
        disc_start=2,
        disc_ramp=2,
        disc_num_layers=1,
        dims=len(shape) - 2,
        perceptual_weight=0,
    )
    x = torch.randn(shape, requires_grad=True)
    rec = torch.randn(shape, requires_grad=True)
    kwargs = dict(last_layer=rec, regularization_log={})

    frames = shape[0] * (shape[2] if len(shape) == 5 else 1)
    l1_grad = (rec - x).sign() / frames
    for step, factor in [(1, 0.0), (2, 0.5), (3, 1.0)]:
        loss, log = criterion(x, rec, optimizer_idx=0, global_step=step, **kwargs)
        assert log["train/scalars/disc_factor"].item() == factor
        weight = log["train/scalars/d_weight"]
        (grad,) = torch.autograd.grad(loss, rec)
        assert torch.isfinite(grad).all()
        if step < 2:
            assert weight.item() == log["train/loss/g"].item() == 0
            torch.testing.assert_close(grad, l1_grad)
        else:
            assert torch.isfinite(weight) and weight > 0
            assert not torch.allclose(grad, l1_grad)
        expected = log["train/loss/nll"] + factor * weight * log["train/loss/g"]
        torch.testing.assert_close(loss, expected)

    before, _ = criterion(x, rec, optimizer_idx=1, global_step=1, **kwargs)
    assert before.item() == 0
    disc_loss, _ = criterion(x, rec, optimizer_idx=1, global_step=2, **kwargs)
    disc_loss.backward()
    assert x.grad is None and rec.grad is None
    grad = next(criterion.discriminator.parameters()).grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.filterwarnings("ignore:The .*dataloader.* does not have many workers")
@pytest.mark.parametrize("disc_weight", [0.0, 1.0])
def test_optimizer_gradient_isolation(tiny_vae, trainer, monkeypatch, disc_weight):
    tiny_vae.learning_rate = 1e-3
    tiny_vae.disc_start_iter = 2
    tiny_vae.loss = GeneralLPIPSWithDiscriminator(
        disc_start=2, disc_weight=disc_weight, disc_num_layers=1, perceptual_weight=0
    )
    monkeypatch.setattr(tiny_vae, "get_last_layer", lambda: tiny_vae.decoder.weight)
    monkeypatch.setattr(
        tiny_vae, "get_encoder_last_layer", lambda: tiny_vae.encoder.weight
    )

    # Hooks observe fresh gradients even if an inactive optimizer retains old ones.
    gradients = []
    tiny_vae.encoder.weight.register_hook(lambda grad: gradients.append("ae"))
    disc = tiny_vae.loss.discriminator
    if disc_weight:
        next(disc.parameters()).register_hook(lambda grad: gradients.append("disc"))
    else:
        assert disc is None

    data = DataLoader([{"jpg": torch.randn(3, 16, 16)} for _ in range(4)])
    trainer.fit(tiny_vae, train_dataloaders=data, val_dataloaders=data)
    assert len(trainer.optimizers) == (2 if disc_weight else 1)
    assert gradients == ["ae", "ae", "ae", "disc" if disc_weight else "ae"]


@pytest.mark.parametrize(
    "pattern, high_energy",
    [
        ([[3, 1], [3, 1]], 1 / 3),
        ([[[3, 1], [3, 1]]], 1 / 3),
        ([[[2, 2], [2, 2]], [[3, 3], [3, 3]], [[1, 1], [1, 1]]], 1 / 14),
    ],
    ids=["image", "single_frame", "odd_frames"],
)
def test_haar_wavelet_loss_and_gradient(pattern, high_energy):
    # Low-pass coefficients are 2. One detail coefficient is 1, the rest are zero.
    rec = torch.tensor(pattern, dtype=torch.float64)[None, None].requires_grad_()
    x = torch.zeros_like(rec)
    criterion = HaarWaveletLoss(
        levels=1, weight=0.5, low_freq_weight=0.25, high_freq_weight=1.0, pixel_loss="l2"
    )
    assert criterion(x, rec).item() == pytest.approx(0.5 * (1 + high_energy))
    assert torch.autograd.gradcheck(criterion, (x, rec))
