from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers import AutoencoderKL
from torch.utils.data import DataLoader

from sgm.callback import SaveDiffusersCallback
from sgm.models.diffusers_autoencoder import DiffusersAutoencoderKLWrapper


@pytest.mark.filterwarnings("ignore:The .*dataloader.* does not have many workers")
def test_export_schedule_with_gradient_accumulation(trainer, tiny_vae, monkeypatch):
    tiny_vae.accumulate_grad_batches = 2
    tiny_vae.learning_rate = 1e-3
    callback = SaveDiffusersCallback(every_n_train_steps=2)
    trainer.callbacks.append(callback)
    exports = []

    def record_export(trainer, model, name):
        exports.append((trainer.global_step, name))

    monkeypatch.setattr(callback, "export", record_export)
    data = [{"jpg": torch.randn(3, 16, 16)} for _ in range(8)]
    trainer.fit(tiny_vae, DataLoader(data), DataLoader(data[:1]))

    assert exports == [
        (2, "step=000000002"),
        (4, "step=000000004"),
        (4, "epoch=000000"),
        (4, "last"),
    ]


def test_nonzero_rank_skips_export(tmp_path):
    trainer = SimpleNamespace(is_global_zero=False, default_root_dir=tmp_path)
    model = Mock()
    SaveDiffusersCallback().on_train_end(trainer, model)
    model.save_pretrained.assert_not_called()
    assert not (tmp_path / "diffusers").exists()


@pytest.fixture
def wrapper(tmp_path):
    source = tmp_path / "source"
    AutoencoderKL(block_out_channels=(8,), norm_num_groups=4).save_config(source)
    return DiffusersAutoencoderKLWrapper(
        model_config_name_or_path=str(source),
        loss_config={"target": "torch.nn.MSELoss"},
        ema_decay=0.9,
    )


@pytest.mark.parametrize("use_ema", [False, True])
def test_exported_weights_and_training_state(tmp_path, wrapper, use_ema):
    trainer = SimpleNamespace(is_global_zero=True, default_root_dir=tmp_path)
    layer = wrapper.get_last_layer()
    ema_weight = layer.detach().clone()
    with torch.no_grad():
        layer.add_(1)
    training_weight = layer.detach().clone()

    SaveDiffusersCallback(use_ema=use_ema).on_train_end(trainer, wrapper)
    reloaded = AutoencoderKL.from_pretrained(tmp_path / "diffusers" / "last")
    expected = ema_weight if use_ema else training_weight
    assert torch.equal(reloaded.decoder.conv_out.weight, expected)
    assert torch.equal(layer, training_weight)
    assert not wrapper.model_ema.collected_params


def test_failed_export_preserves_previous_model(tmp_path, wrapper, monkeypatch):
    trainer = SimpleNamespace(is_global_zero=True, default_root_dir=tmp_path)
    callback = SaveDiffusersCallback(use_ema=True)
    callback.on_train_end(trainer, wrapper)
    previous = wrapper.get_last_layer().detach().clone()
    with torch.no_grad():
        wrapper.get_last_layer().add_(1)

    def fail_save(directory, **kwargs):
        assert torch.equal(wrapper.get_last_layer(), previous)
        (Path(directory) / "config.json").write_text("incomplete")
        raise OSError("interrupted export")

    monkeypatch.setattr(wrapper, "save_pretrained", fail_save)
    with pytest.raises(OSError, match="interrupted export"):
        callback.on_train_end(trainer, wrapper)

    exports = tmp_path / "diffusers"
    assert not (exports / "last.tmp").exists()
    reloaded = AutoencoderKL.from_pretrained(exports / "last")
    assert torch.equal(reloaded.decoder.conv_out.weight, previous)
    assert torch.equal(wrapper.get_last_layer(), previous + 1)
    assert not wrapper.model_ema.collected_params
