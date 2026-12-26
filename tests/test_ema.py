from contextlib import nullcontext

import pytest
import torch
from torch import nn

from sgm.modules.ema import LitEma


def test_ema_update():
    model = nn.Linear(2, 1, bias=False)
    ema = LitEma(model, decay=0.75, use_num_updates=False)
    original = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(4)
    ema(model)
    ema.copy_to(model)
    torch.testing.assert_close(model.weight, original + 1, rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_mixed_precision_ema_keeps_fp32_updates(dtype):
    model = nn.Linear(1, 1, bias=False)
    model.weight.fill_(1)
    ema = LitEma(model, decay=0.5, use_num_updates=False)
    model.to(dtype)
    eps = torch.finfo(dtype).eps
    model.weight.fill_(1 + eps)

    # The first update is smaller than one representable step in the model dtype.
    for fraction in (0.5, 0.75):
        ema(model)
        expected = torch.tensor([[1 + fraction * eps]], dtype=torch.float32)
        torch.testing.assert_close(ema.state_dict()["weight"], expected, rtol=0, atol=0)

    model.weight.zero_()
    ema.copy_to(model)
    torch.testing.assert_close(model.weight, expected.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_ema_scope_restores_weights_and_releases_backup(tiny_vae, fail):
    weight = tiny_vae.decoder.weight
    original = weight.detach().clone()
    with torch.no_grad():
        weight.add_(1)

    outcome = pytest.raises(RuntimeError, match="interrupted") if fail else nullcontext()
    with outcome, tiny_vae.ema_scope():
        torch.testing.assert_close(weight, original, rtol=0, atol=0)
        if fail:
            raise RuntimeError("interrupted")

    torch.testing.assert_close(weight, original + 1, rtol=0, atol=0)
    assert not tiny_vae.model_ema.collected_params
