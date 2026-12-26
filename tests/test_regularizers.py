import pytest
import torch

from sgm.modules.autoencoding.regularizers import DiagonalGaussianRegularizer
from sgm.modules.autoencoding.regularizers.quantize import SimVQ, VectorQuantizer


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
