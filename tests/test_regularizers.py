import math

import pytest
import torch

from sgm.modules.autoencoding.regularizers import DiagonalGaussianRegularizer
from sgm.modules.autoencoding.regularizers.quantize import (
    FiniteScalarQuantizer,
    LookupFreeQuantizer,
    ResidualVectorQuantizer,
    SimVQ,
    VectorQuantizer,
)


@pytest.mark.parametrize("shape", [(2, 3, 4, 4), (2, 3, 5, 4, 4)])
def test_gaussian_posterior(shape):
    mean = torch.ones(shape)
    moments = torch.cat((mean, torch.zeros_like(mean)), dim=1).requires_grad_()
    mode, log = DiagonalGaussianRegularizer(sample=False)(moments)
    assert torch.equal(mode, mean)
    assert log["kl_loss"].item() == pytest.approx(mean[0].numel() / 2, abs=1e-6)

    with torch.random.fork_rng(devices=[]):
        noise = torch.randn_like(mean)
    sample, log = DiagonalGaussianRegularizer(sample=True)(moments)
    torch.testing.assert_close(sample, mean + noise, atol=1e-6, rtol=0)
    (sample.mean() + log["kl_loss"]).backward()
    for grad in moments.grad.chunk(2, dim=1):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("quantizer", [VectorQuantizer, SimVQ])
def test_quantizer_round_trip_and_gradients(quantizer):
    vq = quantizer(n_e=8, e_dim=3, sane_index_shape=True)
    x = torch.randn(2, 3, 4, 5, requires_grad=True)
    z, log = vq(x)
    indices = log["min_encoding_indices"]
    assert indices.shape == (2, 4, 5)
    assert 0 <= indices.min() and indices.max() < 8
    decoded = vq.get_codebook_entry(indices, shape=(2, 4, 5, 3))
    torch.testing.assert_close(decoded, z, atol=1e-6, rtol=0)

    loss = log["loss/vq"]
    assert torch.isfinite(loss)
    (z.mean() + loss).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    if quantizer is SimVQ:
        assert vq.embedding.weight.grad is None
        grad = vq.embedding_proj.weight.grad
    else:
        grad = vq.embedding.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("shared", [False, True])
def test_rvq_quantizes_residuals(shared):
    rvq = ResidualVectorQuantizer(
        n_e=3, e_dim=1, beta=0.25, num_quantizers=2, shared_codebook=shared
    )
    first, second = (book.embedding.weight for book in rvq.codebooks)
    assert (first is second) == shared
    with torch.no_grad():
        first[:, 0] = torch.tensor([-2.0, 0.0, 2.0])
        if not shared:
            second[:, 0] = torch.tensor([-0.5, 0.0, 0.5])

    x = torch.tensor([[[[-3.5, -1.5], [0.75, 3.5]]]], requires_grad=True)
    z, log = rvq(x)
    indices = log["min_encoding_indices"]
    second_indices = [0, 1, 1, 2] if shared else [0, 2, 2, 2]
    expected = torch.tensor([[0, 0, 1, 2], second_indices]).T
    torch.testing.assert_close(indices, expected)
    values = [-4.0, -2.0, 0.0, 4.0] if shared else [-2.5, -1.5, 0.5, 2.5]
    torch.testing.assert_close(z, torch.tensor(values).view_as(x))
    decoded = rvq.get_codebook_entry(indices, shape=(1, 2, 2, 1))
    torch.testing.assert_close(decoded, z)

    # Each stage contributes its codebook and commitment losses on the residual.
    residual = torch.tensor([-1.5, 0.5, 0.75, 1.5])
    mean_mse = (residual.square().mean() + (x - z).square().mean()) / 2
    loss = log["loss/vq"]
    torch.testing.assert_close(loss, 1.25 * mean_mse)

    z.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert first.grad is None and second.grad is None
    loss.backward()
    for grad in (first.grad, second.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize(
    "quantizer, kwargs, size",
    [
        (FiniteScalarQuantizer, {"levels": [3, 4, 5]}, 60),
        (LookupFreeQuantizer, {"codebook_size": 8, "spherical": True}, 8),
    ],
)
@pytest.mark.parametrize(
    "shape, num_codebooks", [((2, 3, 4, 5), 1), ((2, 5, 3, 4, 5), 2)]
)
def test_fsq_lfq_round_trip_and_gradients(quantizer, kwargs, size, shape, num_codebooks):
    vq = quantizer(dim=shape[1], num_codebooks=num_codebooks, **kwargs)
    x = torch.randn(shape, requires_grad=True)
    z, log = vq(x)
    indices = log["indices"]
    grid = (shape[0], *shape[2:])
    assert indices.shape == (grid if num_codebooks == 1 else (*grid, num_codebooks))
    assert 0 <= indices.min() and indices.max() < size
    torch.testing.assert_close(vq.get_codebook_entry(indices), z)
    decoded = vq.get_codebook_entry(indices.flatten(), shape=(*grid, shape[1]))
    torch.testing.assert_close(decoded, z)

    z.mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    if num_codebooks == 2:
        for projection in (vq.project_in, vq.project_out):
            grad = projection.weight.grad
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_fsq_mixed_radix_indices():
    fsq = FiniteScalarQuantizer(levels=[3, 4])
    x = torch.tensor([[[-10.0, -10.0], [0.0, 0.0], [10.0, 10.0], [10.0, -10.0]]])
    z, log = fsq(x)
    expected = torch.tensor([[[-1.0, -1.0], [0.0, 0.0], [1.0, 0.5], [1.0, -1.0]]])
    torch.testing.assert_close(z, expected)
    torch.testing.assert_close(log["indices"], torch.tensor([[0, 7, 11, 2]]))
    assert log["loss/vq"].item() == 0


def test_lfq_bits_and_training_loss():
    lfq = LookupFreeQuantizer(
        dim=2, inv_temperature=0.5, entropy_loss_weight=0.1, commitment_loss_weight=0.5
    )
    codes = torch.tensor([[[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]])
    x = (codes / 2).requires_grad_()
    z, log = lfq(x)
    torch.testing.assert_close(z, codes)
    torch.testing.assert_close(log["indices"], torch.arange(4).unsqueeze(0))

    # The logit gap is 1 per bit and the four codes are equally frequent.
    entropy = 2 * torch.distributions.Bernoulli(logits=1.0).entropy()
    expected = 0.1 * (entropy - math.log(4)) + 0.5 * 0.25
    torch.testing.assert_close(log["loss/vq"], expected)
    log["loss/vq"].backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

    z_eval, eval_log = lfq.eval()(x)
    torch.testing.assert_close(z_eval, z)
    torch.testing.assert_close(eval_log["indices"], log["indices"])
    assert eval_log["loss/vq"].item() == 0
