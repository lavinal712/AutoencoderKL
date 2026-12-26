import pytest
import torch

from sgm.models.autoencoder import AutoencodingEngine


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture
def tiny_vae():
    return AutoencodingEngine(
        encoder_config={
            "target": "torch.nn.Conv2d",
            "params": {"in_channels": 3, "out_channels": 4, "kernel_size": 1},
        },
        decoder_config={
            "target": "torch.nn.Conv2d",
            "params": {"in_channels": 2, "out_channels": 3, "kernel_size": 1},
        },
        regularizer_config={
            "target": "sgm.modules.autoencoding.regularizers.DiagonalGaussianRegularizer",
        },
        loss_config={"target": "torch.nn.MSELoss"},
        ema_decay=0.9,
    )
