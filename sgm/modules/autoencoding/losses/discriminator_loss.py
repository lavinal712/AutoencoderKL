from typing import Dict, Iterator, List, Optional, Tuple, Union

import kornia
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from einops import rearrange
from matplotlib import colormaps
from matplotlib import pyplot as plt

from ....util import default, instantiate_from_config
from ..lpips.loss.lpips import LPIPS
from ..lpips.vqperceptual import (
    hinge_d_loss,
    vanilla_d_loss,
    hinge_g_loss,
    non_saturating_g_loss,
)


def charbonnier_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    eps: float = 1e-3,
) -> torch.Tensor:
    loss = torch.sqrt((input - target).square() + eps * eps)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")


def build_pixel_loss(pixel_loss: Union[str, Dict[str, float]]):
    loss_fns = {
        "l1": lambda x, y: F.l1_loss(x, y, reduction="none"),
        "l2": lambda x, y: F.mse_loss(x, y, reduction="none"),
        "charbonnier": lambda x, y: charbonnier_loss(x, y, reduction="none"),
    }
    if isinstance(pixel_loss, str):
        assert pixel_loss in loss_fns
        return loss_fns[pixel_loss]

    assert set(pixel_loss.keys()).issubset(loss_fns.keys()) and len(pixel_loss) > 0
    weights = {name: pixel_loss.get(name, 0.0) for name in loss_fns}
    assert all(w >= 0.0 for w in weights.values()) and sum(weights.values()) > 0.0
    active_losses = [
        (weight, loss_fns[name]) for name, weight in weights.items() if weight > 0.0
    ]
    if len(active_losses) == 1:
        weight, loss_fn = active_losses[0]
        return lambda x, y: weight * loss_fn(x, y)

    # combine loss
    def combined_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = active_losses[0][0] * active_losses[0][1](x, y)
        for weight, loss_fn in active_losses[1:]:
            loss = loss + weight * loss_fn(x, y)
        return loss

    return combined_loss


class GeneralLPIPSWithDiscriminator(nn.Module):
    def __init__(
        self,
        disc_start: int,
        disc_ramp: int = 0,
        logvar_init: float = 0.0,
        disc_num_layers: int = 3,
        disc_in_channels: int = 3,
        disc_factor: float = 1.0,
        disc_weight: float = 1.0,
        perceptual_weight: float = 1.0,
        pixel_loss: Union[str, Dict[str, float]] = "l1",
        disc_loss: str = "hinge",
        gen_loss: str = "hinge",
        scale_input_to_tgt_size: bool = False,
        dims: int = 2,
        learn_logvar: bool = False,
        use_mean: bool = False,
        regularization_weights: Union[None, Dict[str, float]] = None,
        additional_log_keys: Optional[List[str]] = None,
        discriminator_config: Optional[Dict] = None,
        rec_losses: Optional[Dict[str, Dict]] = None,
        aux_losses: Optional[Dict[str, Dict]] = None,
    ):
        super().__init__()
        self.dims = dims
        if self.dims > 2:
            print(
                f"running with dims={dims}. This means that for perceptual loss "
                f"calculation, the LPIPS loss will be applied to each frame "
                f"independently."
            )
        self.scale_input_to_tgt_size = scale_input_to_tgt_size
        assert disc_loss in ["hinge", "vanilla"]
        assert gen_loss in ["hinge", "non_saturating"]
        self.pixel_loss = build_pixel_loss(pixel_loss)
        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight
        # output log variance
        self.logvar = nn.Parameter(
            torch.full((), logvar_init), requires_grad=learn_logvar
        )
        self.learn_logvar = learn_logvar
        self.use_mean = use_mean

        disc_type = "NLayerDiscriminator" if self.dims == 2 else "NLayerDiscriminator3D"
        discriminator_config = default(
            discriminator_config,
            {
                "target": f"sgm.modules.autoencoding.lpips.model.model.{disc_type}",
                "params": {
                    "input_nc": disc_in_channels,
                    "n_layers": disc_num_layers,
                    "use_actnorm": False,
                },
            },
        )

        self.discriminator = (
            instantiate_from_config(discriminator_config) if disc_weight != 0 else None
        )
        self.discriminator_iter_start = disc_start
        self.disc_ramp = disc_ramp
        self.disc_loss = hinge_d_loss if disc_loss == "hinge" else vanilla_d_loss
        self.disc_factor = disc_factor if self.discriminator is not None else 0.0
        self.discriminator_weight = disc_weight
        self.regularization_weights = default(regularization_weights, {})
        self.gen_loss = hinge_g_loss if gen_loss == "hinge" else non_saturating_g_loss

        self.forward_keys = [
            "optimizer_idx",
            "global_step",
            "last_layer",
            "split",
            "regularization_log",
        ]

        self.additional_log_keys = set(default(additional_log_keys, []))
        self.additional_log_keys.update(set(self.regularization_weights.keys()))

        # extra loss
        self.rec_losses = nn.ModuleDict()
        self.aux_losses = nn.ModuleDict()
        for losses, configs in (
            (self.rec_losses, default(rec_losses, {})),
            (self.aux_losses, default(aux_losses, {})),
        ):
            for name, config in configs.items():
                loss_fn = instantiate_from_config(config)
                losses[name] = loss_fn
                for key in getattr(loss_fn, "forward_keys", []):
                    if key not in self.forward_keys:
                        self.forward_keys.append(key)

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        if self.discriminator is not None:
            yield from self.discriminator.parameters()

    def get_trainable_autoencoder_parameters(self) -> Iterator[nn.Parameter]:
        if self.learn_logvar:
            yield self.logvar
        for loss_fn in (*self.rec_losses.values(), *self.aux_losses.values()):
            if hasattr(loss_fn, "get_trainable_autoencoder_parameters"):
                yield from loss_fn.get_trainable_autoencoder_parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        self.perceptual_loss.eval()
        return self

    @torch.no_grad()
    def log_images(
        self, inputs: torch.Tensor, reconstructions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        if self.discriminator is None:
            return {}
        # calc logits of real/fake
        logits_real = self.discriminator(inputs.contiguous().detach())
        if len(logits_real.shape) < 4:
            # Non patch-discriminator
            return dict()
        logits_fake = self.discriminator(reconstructions.contiguous().detach())
        # -> (b, 1, h, w)

        # parameters for colormapping
        high = max(logits_fake.abs().max(), logits_real.abs().max()).item()
        cmap = colormaps["PiYG"]  # diverging colormap

        def to_colormap(logits: torch.Tensor) -> torch.Tensor:
            """(b, 1, ...) -> (b, 3, ...)"""
            logits = (logits + high) / (2 * high)
            logits_np = cmap(logits.cpu().numpy())[..., :3]  # truncate alpha channel
            # -> (b, 1, ..., 3)
            logits = torch.from_numpy(logits_np).to(logits.device)
            return rearrange(logits, "b 1 ... c -> b c ...")

        logits_real = F.interpolate(
            logits_real,
            size=inputs.shape[-2:],
            mode="nearest",
            antialias=False,
        )
        logits_fake = F.interpolate(
            logits_fake,
            size=reconstructions.shape[-2:],
            mode="nearest",
            antialias=False,
        )

        # alpha value of logits for overlay
        alpha_real = torch.abs(logits_real) / high
        alpha_fake = torch.abs(logits_fake) / high
        # -> (b, 1, h, w) in range [0, 0.5]
        # alpha value of lines don't really matter, since the values are the same
        # for both images and logits anyway
        grid_alpha_real = torchvision.utils.make_grid(alpha_real, nrow=4)
        grid_alpha_fake = torchvision.utils.make_grid(alpha_fake, nrow=4)
        grid_alpha = 0.8 * torch.cat((grid_alpha_real, grid_alpha_fake), dim=1)
        # -> (1, h, w)
        # blend logits and images together

        # prepare logits for plotting
        logits_real = to_colormap(logits_real)
        logits_fake = to_colormap(logits_fake)
        # resize logits
        # -> (b, 3, h, w)

        # make some grids
        # add all logits to one plot
        logits_real = torchvision.utils.make_grid(logits_real, nrow=4)
        logits_fake = torchvision.utils.make_grid(logits_fake, nrow=4)
        # I just love how torchvision calls the number of columns `nrow`
        grid_logits = torch.cat((logits_real, logits_fake), dim=1)
        # -> (3, h, w)

        grid_images_real = torchvision.utils.make_grid(0.5 * inputs + 0.5, nrow=4)
        grid_images_fake = torchvision.utils.make_grid(
            0.5 * reconstructions + 0.5, nrow=4
        )
        grid_images = torch.cat((grid_images_real, grid_images_fake), dim=1)
        # -> (3, h, w) in range [0, 1]

        grid_blend = grid_alpha * grid_logits + (1 - grid_alpha) * grid_images

        # Create labeled colorbar
        dpi = 100
        height = 128 / dpi
        width = grid_logits.shape[2] / dpi
        fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
        img = ax.imshow(np.array([[-high, high]]), cmap=cmap)
        plt.colorbar(
            img,
            cax=ax,
            orientation="horizontal",
            fraction=0.9,
            aspect=width / height,
            pad=0.0,
        )
        img.set_visible(False)
        fig.tight_layout()
        fig.canvas.draw()
        # manually convert figure to numpy
        cbar_np = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        cbar = torch.from_numpy(cbar_np.copy()).to(grid_logits.dtype) / 255.0
        cbar = rearrange(cbar, "h w c -> c h w").to(grid_logits.device)
        plt.close(fig)

        # Add colorbar to plot
        annotated_grid = torch.cat((grid_logits, cbar), dim=1)
        blended_grid = torch.cat((grid_blend, cbar), dim=1)
        return {
            "vis_logits": 2 * annotated_grid[None, ...] - 1,
            "vis_logits_blended": 2 * blended_grid[None, ...] - 1,
        }

    def calculate_adaptive_weight(
        self, nll_loss: torch.Tensor, g_loss: torch.Tensor, last_layer: torch.Tensor
    ) -> torch.Tensor:
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight

    def forward(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        *,  # added because I changed the order here
        regularization_log: Dict[str, torch.Tensor],
        optimizer_idx: int,
        global_step: int,
        last_layer: torch.Tensor,
        split: str = "train",
        weights: Union[None, float, torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, dict]:
        if optimizer_idx == 1 and self.discriminator is None:
            return inputs.new_zeros(()), {}

        if self.scale_input_to_tgt_size:
            assert self.dims == 2
            inputs = F.interpolate(
                inputs, reconstructions.shape[2:], mode="bicubic", antialias=True
            )

        # now the GAN part
        if optimizer_idx == 0:
            log = dict()
            if self.dims > 2:
                inputs_2d, reconstructions_2d = map(
                    lambda x: rearrange(x, "b c t h w -> (b t) c h w").contiguous(),
                    (inputs, reconstructions),
                )
            else:
                inputs_2d, reconstructions_2d = inputs, reconstructions

            rec_loss = self.pixel_loss(inputs_2d, reconstructions_2d)
            if self.perceptual_weight > 0:
                p_loss = self.perceptual_loss(inputs_2d, reconstructions_2d)
                rec_loss = rec_loss + self.perceptual_weight * p_loss

            for name, loss_fn in self.rec_losses.items():
                extra_loss = loss_fn(inputs, reconstructions)
                rec_loss = rec_loss + extra_loss
                log[f"{split}/loss/{name}"] = extra_loss.detach().mean()

            nll_loss, weighted_nll_loss = self.get_nll_loss(rec_loss, weights, self.use_mean)

            # generator update
            if self.discriminator is not None and (
                global_step >= self.discriminator_iter_start or not self.training
            ):
                logits_fake = self.discriminator(reconstructions.contiguous())
                g_loss = self.gen_loss(logits_fake)
                if self.training:
                    d_weight = self.calculate_adaptive_weight(
                        nll_loss, g_loss, last_layer=last_layer
                    )
                else:
                    d_weight = torch.tensor(1.0, device=inputs.device)
            else:
                d_weight = torch.tensor(0.0, device=inputs.device)
                g_loss = torch.tensor(0.0, requires_grad=True, device=inputs.device)

            disc_factor = self.disc_factor
            if self.training:
                if global_step < self.discriminator_iter_start:
                    disc_factor = 0.0
                elif self.disc_ramp > 0:
                    progress = min(
                        (global_step - self.discriminator_iter_start + 1) / self.disc_ramp, 1.0
                    )
                    disc_factor = self.disc_factor * progress
            disc_factor = torch.tensor(disc_factor, device=inputs.device)

            loss = weighted_nll_loss + d_weight * disc_factor * g_loss
            for k in regularization_log:
                if k in self.regularization_weights:
                    loss = loss + self.regularization_weights[k] * regularization_log[k]
                if k in self.additional_log_keys:
                    log[f"{split}/{k}"] = regularization_log[k].detach().float().mean()

            for name, loss_fn in self.aux_losses.items():
                aux_out = loss_fn(
                    inputs,
                    reconstructions,
                    regularization_log=regularization_log,
                    **kwargs,
                )
                if isinstance(aux_out, tuple):
                    aux_loss, aux_log = aux_out
                    log.update(aux_log)
                else:
                    aux_loss = aux_out
                    log[f"{split}/loss/{name}"] = aux_loss.detach().mean()
                loss = loss + aux_loss

            log.update(
                {
                    f"{split}/loss/total": loss.clone().mean(),
                    f"{split}/loss/nll": nll_loss.mean(),
                    f"{split}/loss/rec": rec_loss.mean(),
                    f"{split}/loss/g": g_loss.mean(),
                    f"{split}/scalars/logvar": self.logvar.mean(),
                    f"{split}/scalars/d_weight": d_weight.mean(),
                    f"{split}/scalars/disc_factor": disc_factor.mean(),
                }
            )
            if self.perceptual_weight > 0:
                if split.startswith("val"):
                    log.update({f"{split}/metrics/lpips": p_loss.mean()})
                else:
                    log.update({f"{split}/loss/p": p_loss.mean()})

            return loss, log
        elif optimizer_idx == 1:
            # second pass for discriminator update
            logits_real = self.discriminator(inputs.contiguous().detach())
            logits_fake = self.discriminator(reconstructions.contiguous().detach())

            if global_step >= self.discriminator_iter_start or not self.training:
                d_loss = self.disc_factor * self.disc_loss(logits_real, logits_fake)
            else:
                d_loss = torch.tensor(0.0, requires_grad=True, device=inputs.device)

            log = {
                f"{split}/loss/disc": d_loss.clone().mean(),
                f"{split}/logits/real": logits_real.mean(),
                f"{split}/logits/fake": logits_fake.mean(),
            }
            return d_loss, log
        else:
            raise NotImplementedError(f"Unknown optimizer_idx {optimizer_idx}")

    def get_nll_loss(
        self,
        rec_loss: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
        use_mean: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nll_loss = rec_loss / torch.exp(self.logvar) + self.logvar
        weighted_nll_loss = nll_loss
        if weights is not None:
            weighted_nll_loss = weights * nll_loss
        if not use_mean:
            weighted_nll_loss = torch.sum(weighted_nll_loss) / weighted_nll_loss.shape[0]
            nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]
        else:
            weighted_nll_loss = torch.mean(weighted_nll_loss)
            nll_loss = torch.mean(nll_loss)

        return nll_loss, weighted_nll_loss

    @torch.no_grad()
    def get_metrics(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.dims > 2:
            inputs, reconstructions = map(
                lambda x: rearrange(x, "b c t h w -> (b t) c h w"),
                (inputs, reconstructions),
            )
        return {
            "lpips": self.perceptual_loss(
                inputs.contiguous(), reconstructions.contiguous()
            )
        }
