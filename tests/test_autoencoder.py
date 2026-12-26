import math

import pytest
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

# These in-memory batches intentionally use a single process.
pytestmark = pytest.mark.filterwarnings("ignore:The .*dataloader.* does not have many workers")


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


def test_validation_pairs_ema_samples(tiny_vae, trainer):
    # At initialization both sets of weights are identical.
    data = DataLoader([{"jpg": torch.rand(3, 16, 16)}] * 2)
    metrics = trainer.validate(tiny_vae, dataloaders=data, verbose=False)[0]
    for key in ("loss/rec", "metrics/psnr", "metrics/ssim"):
        value = metrics[f"val/{key}"]
        assert math.isfinite(value)
        assert metrics[f"val_ema/{key}"] == value


def test_decoder_finetuning_with_partial_accumulation(tiny_vae, trainer):
    tiny_vae.trainable_ae_params = [["decoder"]]
    tiny_vae.accumulate_grad_batches = 2
    tiny_vae.learning_rate = 1e-3
    encoder = tiny_vae.encoder.weight.detach().clone()
    decoder = tiny_vae.decoder.weight.detach().clone()

    data = DataLoader([{"jpg": torch.rand(3, 8, 8)} for _ in range(3)])
    trainer.fit(tiny_vae, train_dataloaders=data, val_dataloaders=data)

    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["loss"])
    assert torch.equal(tiny_vae.encoder.weight, encoder)
    assert torch.isfinite(tiny_vae.decoder.weight).all()
    assert not torch.equal(tiny_vae.decoder.weight, decoder)


def test_video_psnr_averages_frames_and_resets(tiny_vae):
    tiny_vae.on_test_epoch_start()
    # A normalized error of 0.5 for two frames, then 1.0 for one frame.
    x = torch.full((1, 3, 2, 16, 16), -1.0)
    y = x[:, :, :1]
    tiny_vae.update_metrics(tiny_vae.test_metrics, x, torch.zeros_like(x))
    tiny_vae.update_metrics(tiny_vae.test_metrics, y, torch.full_like(y, 2.0))
    psnr = tiny_vae.test_metrics.compute()["test/metrics/psnr"]
    assert psnr.item() == pytest.approx(2 * 20 * math.log10(2) / 3, abs=1e-5)

    tiny_vae.on_test_epoch_start()
    tiny_vae.update_metrics(tiny_vae.test_metrics, y, torch.ones_like(y))
    assert tiny_vae.test_metrics.compute()["test/metrics/psnr"].item() == 0.0
