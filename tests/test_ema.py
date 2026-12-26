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
