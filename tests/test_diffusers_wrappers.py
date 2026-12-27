"""Exercise the example configs with tiny, locally initialized Diffusers models."""

from pathlib import Path

import diffusers
import pytest
import torch
from omegaconf import OmegaConf

from sgm.util import instantiate_from_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WAN_PARAMS = dict(base_dim=4, z_dim=4, num_res_blocks=1)

# Config suffix, native model, constructor arguments, video length (None for images).
CASES = [
    ("kl", diffusers.AutoencoderKL, dict(block_out_channels=(8,), norm_num_groups=4), None),
    (
        "kl_flux2", diffusers.AutoencoderKLFlux2,
        dict(
            block_out_channels=(8, 16), norm_num_groups=4, latent_channels=4,
            layers_per_block=1, sample_size=16,
            down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2,
        ),
        None,
    ),
    (
        "dc", diffusers.AutoencoderDC,
        dict(
            latent_channels=4, encoder_block_out_channels=(8, 16),
            decoder_block_out_channels=(8, 16), encoder_layers_per_block=(1, 1),
            decoder_layers_per_block=(1, 1),
        ),
        None,
    ),
    (
        "kl_hunyuanimage", diffusers.AutoencoderKLHunyuanImage,
        dict(
            in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32),
            layers_per_block=1, spatial_compression_ratio=2, sample_size=16,
        ),
        None,
    ),
    (
        "rae", diffusers.AutoencoderRAE,
        dict(
            encoder_hidden_size=64, encoder_patch_size=14, encoder_num_hidden_layers=1,
            encoder_input_size=28, decoder_hidden_size=32, decoder_num_hidden_layers=1,
            decoder_num_attention_heads=4, decoder_intermediate_size=64,
            patch_size=8, scaling_factor=0.75,
        ),
        None,
    ),
    ("kl_qwenimage", diffusers.AutoencoderKLQwenImage, WAN_PARAMS, None),
    pytest.param(("kl_wan", diffusers.AutoencoderKLWan, WAN_PARAMS, 5), id="wan2.1"),
    pytest.param(
        (
            "kl_wan", diffusers.AutoencoderKLWan,
            dict(
                **WAN_PARAMS, patch_size=2, is_residual=True,
                in_channels=12, out_channels=12, scale_factor_spatial=16,
            ),
            5,
        ),
        id="wan2.2",
    ),
    (
        "kl_hunyuanvideo15", diffusers.AutoencoderKLHunyuanVideo15,
        dict(
            block_out_channels=(32, 32, 32, 32, 32),
            layers_per_block=1, latent_channels=4,
        ),
        17,
    ),
    (
        "kl_ltx2", diffusers.AutoencoderKLLTX2Video,
        dict(
            block_out_channels=(16, 32, 64, 128),
            decoder_block_out_channels=(16, 32, 64),
            layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1),
            latent_channels=8, decoder_causal=False,
            spatial_compression_ratio=32, temporal_compression_ratio=8,
        ),
        17,
    ),
    (
        "kl_cogvideox", diffusers.AutoencoderKLCogVideoX,
        dict(
            block_out_channels=(8, 8, 8, 8), norm_num_groups=4, layers_per_block=1,
            latent_channels=4, sample_height=16, sample_width=16,
        ),
        17,
    ),
    (
        "kl_minimax_h3", diffusers.AutoencoderKLMiniMaxH3,
        dict(
            block_out_channels=(8, 8, 8), layers_per_block=1,
            spatial_downsample_factors=(2, 2, 1), temporal_downsample_factors=(2, 2, 1),
            norm_num_groups=4, latent_channels=4, decoder_num_layers=1,
            decoder_num_attention_heads=2, decoder_attention_head_dim=32,
        ),
        22,
    ),
]


@pytest.fixture(params=CASES, ids=lambda case: case[0])
def models(request, tmp_path):
    name, cls, kwargs, frames = request.param
    config = OmegaConf.load(CONFIGS / f"diffusers_autoencoder_{name}.yaml").model
    source = tmp_path / "source"
    native = cls(**kwargs).eval()
    size = 16
    if isinstance(native, diffusers.AutoencoderKLLTX2Video):
        # Reflection padding needs at least two latent pixels per spatial axis.
        size = 2 * native.spatial_compression_ratio
        # Non-default statistics expose dropped buffers during loading or export.
        native.latents_mean.uniform_(-0.2, 0.2)
        native.latents_std.uniform_(0.1, 0.5)
    native.save_pretrained(source / config.params.get("subfolder", ""))
    config.params.pretrained_model_name_or_path = str(source)
    config.params.loss_config = {"target": "torch.nn.MSELoss"}
    wrapper = instantiate_from_config(config)
    wrapper.learning_rate = config.base_learning_rate
    shape = (1, 3, size, size) if frames is None else (1, 3, frames, size, size)
    x = torch.rand(shape) * 2 - 1
    return native, wrapper, x, config


def reference_forward(model, x):
    if isinstance(model, diffusers.AutoencoderRAE):
        x = (x + 1) / 2
    elif isinstance(model, diffusers.AutoencoderKLQwenImage):
        x = x.unsqueeze(2)
    elif isinstance(model, diffusers.AutoencoderKLMiniMaxH3):
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        x = ((x + 1) / 2 - mean) / std

    encoded = model.encode(x)
    if isinstance(model, (diffusers.AutoencoderDC, diffusers.AutoencoderRAE)):
        z = encoded.latent
    else:
        # Match the wrapper's noise layout even for channels-last HunyuanImage latents.
        posterior = encoded.latent_dist
        z = posterior.mean + posterior.std * torch.randn_like(posterior.mean)
    reconstruction = model.decode(z).sample

    if isinstance(model, diffusers.AutoencoderRAE):
        reconstruction = reconstruction * 2 - 1
    elif isinstance(model, diffusers.AutoencoderKLQwenImage):
        z, reconstruction = z.squeeze(2), reconstruction.squeeze(2)
    elif isinstance(model, diffusers.AutoencoderKLMiniMaxH3):
        reconstruction = (reconstruction * std + mean) * 2 - 1
    return z, reconstruction


@torch.no_grad()
def test_matches_diffusers(models):
    native, wrapper, x, _ = models
    wrapper.eval()
    # Replay the same posterior noise in both KL implementations.
    with torch.random.fork_rng(devices=[]):
        expected_z, expected_reconstruction = reference_forward(native, x)
    z, reconstruction, _ = wrapper(x)
    assert reconstruction.shape == x.shape
    torch.testing.assert_close(z, expected_z)
    torch.testing.assert_close(reconstruction, expected_reconstruction)


def test_decoder_finetuning_and_export(models, tmp_path):
    native, wrapper, x, _ = models
    wrapper.setup("fit")
    wrapper.train()
    assert all(not p.requires_grad for p in wrapper.encoder.parameters())
    (optimizer,) = wrapper.configure_optimizers()
    layer = wrapper.get_last_layer()
    original = layer.detach().clone()

    _, reconstruction, _ = wrapper(x)
    loss = wrapper.loss(reconstruction, x)
    assert torch.isfinite(loss)
    loss.backward()
    assert layer.grad is not None and torch.isfinite(layer.grad).all()
    optimizer.step()
    assert not torch.equal(layer, original)

    export = tmp_path / "export"
    missing, unexpected = wrapper.save_pretrained(export)
    assert not missing and not unexpected
    reloaded = type(native).from_pretrained(export)
    if isinstance(native, diffusers.AutoencoderKLLTX2Video):
        assert torch.equal(reloaded.latents_mean, native.latents_mean)
        assert torch.equal(reloaded.latents_std, native.latents_std)
    state = wrapper.state_dict()
    expected = {key: state[key] for key in native.state_dict()}
    torch.testing.assert_close(reloaded.state_dict(), expected, rtol=0, atol=0)


def test_checkpoint_overrides_pretrained_weights(models, tmp_path):
    _, wrapper, _, config = models
    with torch.no_grad():
        wrapper.get_encoder_last_layer().fill_(-0.125)
        wrapper.get_last_layer().fill_(0.125)
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": wrapper.state_dict()}, path)
    config.params.ckpt_path = str(path)
    restored = instantiate_from_config(config)
    torch.testing.assert_close(restored.state_dict(), wrapper.state_dict(), rtol=0, atol=0)
