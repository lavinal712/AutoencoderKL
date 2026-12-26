import pytest
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger

from sgm.models.autoencoder import AutoencodingEngine


@pytest.fixture(autouse=True)
def fixed_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture
def trainer(tmp_path):
    return Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=CSVLogger(tmp_path),
        log_every_n_steps=1,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )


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
