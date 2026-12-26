import logging
import math
import re
from abc import abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, Union

import pytorch_lightning as pl
import torch
import torch.nn as nn
from einops import rearrange
from packaging import version
from safetensors.torch import load_file as load_safetensors
from torch.optim.lr_scheduler import LambdaLR
from torchmetrics import MetricCollection
from torchmetrics.image import (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)

from ..modules.autoencoding.metrics.fvd import FrechetVideoDistance
from ..modules.autoencoding.regularizers import AbstractRegularizer
from ..modules.ema import LitEma
from ..util import (default, get_nested_attribute, get_obj_from_str,
                    instantiate_from_config)

logpy = logging.getLogger(__name__)

IMAGE_METRICS = (
    FrechetInceptionDistance,
    LearnedPerceptualImagePatchSimilarity,
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)


class AbstractAutoencoder(pl.LightningModule):
    """
    This is the base class for all autoencoders, including image autoencoders, image autoencoders with discriminators,
    unCLIP models, etc. Hence, it is fairly general, and specific features
    (e.g. discriminator training, encoding, decoding) must be implemented in subclasses.
    """

    def __init__(
        self,
        ema_decay: Union[None, float] = None,
        monitor: Union[None, str] = None,
        input_key: str = "jpg",
    ):
        super().__init__()

        self.input_key = input_key
        self.use_ema = ema_decay is not None
        self.ema_decay = ema_decay
        if monitor is not None:
            self.monitor = monitor

        if version.parse(torch.__version__) >= version.parse("2.0.0"):
            self.automatic_optimization = False

    def apply_ckpt(self, ckpt: Union[None, str, dict]):
        if ckpt is None:
            return
        if ckpt.endswith("ckpt"):
            sd = torch.load(ckpt, map_location="cpu")["state_dict"]
        elif ckpt.endswith("safetensors"):
            sd = load_safetensors(ckpt)
        else:
            raise NotImplementedError

        missing, unexpected = self.load_state_dict(sd, strict=False)
        logpy.info(
            f"Restored from {ckpt} with {len(missing)} missing and {len(unexpected)} unexpected keys"
        )
        if len(missing) > 0:
            logpy.info(f"Missing Keys: {missing}")
        if len(unexpected) > 0:
            logpy.info(f"Unexpected Keys: {unexpected}")

        if self.use_ema and any(key.startswith("model_ema.") for key in missing):
            self.model_ema = LitEma(self, decay=self.ema_decay)

    @abstractmethod
    def get_input(self, batch) -> Any:
        raise NotImplementedError()

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                logpy.info(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    logpy.info(f"{context}: Restored training weights")

    @abstractmethod
    def encode(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("encode()-method of abstract base class called")

    @abstractmethod
    def decode(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("decode()-method of abstract base class called")

    def instantiate_optimizer_from_config(self, params, lr, cfg):
        logpy.info(f"loading >>> {cfg['target']} <<< optimizer from config")
        return get_obj_from_str(cfg["target"])(
            params, lr=lr, **cfg.get("params", dict())
        )

    def configure_optimizers(self) -> Any:
        raise NotImplementedError()


class AutoencodingEngine(AbstractAutoencoder):
    """
    Base class for all image autoencoders that we train, like VQGAN or AutoencoderKL
    (we also restore them explicitly as special cases for legacy reasons).
    Regularizations such as KL or VQ are moved to the regularizer class.
    """

    def __init__(
        self,
        *args,
        encoder_config: Dict,
        decoder_config: Dict,
        loss_config: Dict,
        regularizer_config: Dict,
        optimizer_config: Union[Dict, None] = None,
        scheduler_config: Union[Dict, None] = None,
        lr_g_factor: float = 1.0,
        trainable_ae_params: Optional[List[List[str]]] = None,
        ae_optimizer_args: Optional[List[dict]] = None,
        trainable_disc_params: Optional[List[List[str]]] = None,
        disc_optimizer_args: Optional[List[dict]] = None,
        disc_start_iter: int = 0,
        diff_boost_factor: float = 3.0,
        ckpt_engine: Union[None, str, dict] = None,
        ckpt_path: Optional[str] = None,
        additional_decode_keys: Optional[List[str]] = None,
        metrics_config: Optional[Dict] = None,
        accumulate_grad_batches: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.automatic_optimization = False  # pytorch lightning
        self.accumulate_grad_batches = accumulate_grad_batches
        assert isinstance(accumulate_grad_batches, int) and accumulate_grad_batches > 0

        self.encoder: torch.nn.Module = instantiate_from_config(encoder_config)
        self.decoder: torch.nn.Module = instantiate_from_config(decoder_config)
        self.loss: torch.nn.Module = instantiate_from_config(loss_config)
        self.regularization: AbstractRegularizer = instantiate_from_config(
            regularizer_config
        )
        self.optimizer_config = default(
            optimizer_config, {"target": "torch.optim.Adam"}
        )
        self.scheduler_config = scheduler_config
        self.diff_boost_factor = diff_boost_factor
        self.disc_start_iter = disc_start_iter
        self.lr_g_factor = lr_g_factor
        self.trainable_ae_params = trainable_ae_params
        if self.trainable_ae_params is not None:
            self.ae_optimizer_args = default(
                ae_optimizer_args,
                [{} for _ in range(len(self.trainable_ae_params))],
            )
            assert len(self.ae_optimizer_args) == len(self.trainable_ae_params)
        else:
            self.ae_optimizer_args = [{}]  # makes type consistent

        self.trainable_disc_params = trainable_disc_params
        if self.trainable_disc_params is not None:
            self.disc_optimizer_args = default(
                disc_optimizer_args,
                [{} for _ in range(len(self.trainable_disc_params))],
            )
            assert len(self.disc_optimizer_args) == len(self.trainable_disc_params)
        else:
            self.disc_optimizer_args = [{}]  # makes type consistent

        if self.use_ema:
            self.model_ema = LitEma(self, decay=self.ema_decay)

        if ckpt_path is not None:
            assert ckpt_engine is None, "Can't set ckpt_engine and ckpt_path"
            logpy.warning("Checkpoint path is deprecated, use `checkpoint_engine` instead")
        self.apply_ckpt(default(ckpt_path, ckpt_engine))
        self.additional_decode_keys = set(default(additional_decode_keys, []))

        self.init_metrics(metrics_config)

    def get_input(self, batch: Dict) -> torch.Tensor:
        # assuming unified data format, dataloader returns a dict.
        # image tensors should be scaled to -1 ... 1 and in channels-first
        # format (e.g., bchw instead if bhwc)
        return batch[self.input_key]

    def setup(self, stage: str) -> None:
        super().setup(stage)
        if stage != "fit" or self.trainable_ae_params is None:
            return

        groups, _ = self.get_param_groups(
            self.trainable_ae_params, self.ae_optimizer_args
        )
        trainable_params = {p for group in groups for p in group["params"]}
        if not any(p.requires_grad for p in trainable_params):
            raise ValueError("No trainable autoencoder parameters matched.")
        for p in self.get_autoencoder_params():
            if p not in trainable_params:
                p.requires_grad_(False)

    def get_autoencoder_params(self) -> list:
        params = []
        if hasattr(self.loss, "get_trainable_autoencoder_parameters"):
            params += list(self.loss.get_trainable_autoencoder_parameters())
        if hasattr(self.regularization, "get_trainable_parameters"):
            params += list(self.regularization.get_trainable_parameters())
        params = params + list(self.encoder.parameters())
        params = params + list(self.decoder.parameters())
        return params

    def get_discriminator_params(self) -> list:
        if hasattr(self.loss, "get_trainable_parameters"):
            params = list(self.loss.get_trainable_parameters())  # e.g., discriminator
        else:
            params = []
        return params

    def get_last_layer(self):
        return self.decoder.get_last_layer()

    def get_encoder_last_layer(self):
        return self.encoder.get_last_layer()

    def encode(
        self,
        x: torch.Tensor,
        return_reg_log: bool = False,
        unregularized: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        z = self.encoder(x)
        if unregularized:
            return z, dict()
        z, reg_log = self.regularization(z)
        if return_reg_log:
            return z, reg_log
        return z

    def decode(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        x = self.decoder(z, **kwargs)
        return x

    def forward(
        self, x: torch.Tensor, **additional_decode_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z, reg_log = self.encode(x, return_reg_log=True)
        dec = self.decode(z, **additional_decode_kwargs)
        return z, dec, reg_log

    def inner_training_step(
        self, batch: dict, batch_idx: int, optimizer_idx: int = 0
    ) -> torch.Tensor:
        x = self.get_input(batch)
        additional_decode_kwargs = {
            key: batch[key] for key in self.additional_decode_keys.intersection(batch)
        }
        z, xrec, regularization_log = self(x, **additional_decode_kwargs)
        if hasattr(self.loss, "forward_keys"):
            extra_info = {
                "z": z,
                "optimizer_idx": optimizer_idx,
                "global_step": self.global_step,
                "last_layer": self.get_last_layer(),
                "encoder_last_layer": self.get_encoder_last_layer(),
                "split": "train",
                "regularization_log": regularization_log,
                "autoencoder": self,
            }
            extra_info = {k: extra_info[k] for k in self.loss.forward_keys}
        else:
            extra_info = dict()

        if optimizer_idx == 0:
            # autoencode
            out_loss = self.loss(x, xrec, **extra_info)
            if isinstance(out_loss, tuple):
                aeloss, log_dict_ae = out_loss
            else:
                # simple loss function
                aeloss = out_loss
                log_dict_ae = {"train/loss/rec": aeloss.detach()}

            self.log_dict(
                log_dict_ae,
                prog_bar=False,
                logger=True,
                on_step=True,
                on_epoch=True,
                sync_dist=False,
            )
            self.log(
                "loss",
                aeloss.mean().detach(),
                prog_bar=True,
                logger=True,
                on_epoch=False,
                on_step=True,
            )
            return aeloss
        elif optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(x, xrec, **extra_info)
            # -> discriminator always needs to return a tuple
            self.log_dict(
                log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True
            )
            return discloss
        else:
            raise NotImplementedError(f"Unknown optimizer {optimizer_idx}")

    def training_step(self, batch: dict, batch_idx: int):
        opts = self.optimizers()
        if not isinstance(opts, list):
            # Non-adversarial case
            opts = [opts]
        n = self.accumulate_grad_batches
        group_idx, group_offset = divmod(batch_idx, n)
        group_size = min(
            n, self.trainer.num_training_batches - group_idx * n
        )
        should_step = group_offset + 1 == group_size
        optimizer_idx = group_idx % len(opts)
        if self.global_step < self.disc_start_iter:
            optimizer_idx = 0
        opt = opts[optimizer_idx]
        if group_offset == 0:
            opt.zero_grad()
        with opt.toggle_model(sync_grad=should_step):
            loss = self.inner_training_step(
                batch, batch_idx, optimizer_idx=optimizer_idx
            )
            self.manual_backward(loss / group_size)
            if not should_step:
                return
            self.clip_gradients(
                opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm"
            )
        opt.step()
        schedulers = self.lr_schedulers()
        if schedulers is not None:
            if not isinstance(schedulers, list):
                schedulers = [schedulers]
            schedulers[optimizer_idx].step()

        if self.use_ema and optimizer_idx == 0:
            self.model_ema(self)

    def on_validation_epoch_start(self) -> None:
        self.val_metrics = self.build_metrics("val/metrics/")
        if self.use_ema:
            self.val_ema_metrics = self.build_metrics("val_ema/metrics/")

    def validation_step(self, batch: dict, batch_idx: int) -> Dict:
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=self.use_ema):
            log_dict = self._validation_step(batch, batch_idx)
        if self.use_ema:
            with self.ema_scope():
                log_dict_ema = self._validation_step(batch, batch_idx, postfix="_ema")
                log_dict.update(log_dict_ema)
        return log_dict

    def _validation_step(self, batch: dict, batch_idx: int, postfix: str = "") -> Dict:
        x = self.get_input(batch)

        z, xrec, regularization_log = self(x)
        if hasattr(self.loss, "forward_keys"):
            extra_info = {
                "z": z,
                "optimizer_idx": 0,
                "global_step": self.global_step,
                "last_layer": self.get_last_layer(),
                "encoder_last_layer": self.get_encoder_last_layer(),
                "split": "val" + postfix,
                "regularization_log": regularization_log,
                "autoencoder": self,
            }
            extra_info = {k: extra_info[k] for k in self.loss.forward_keys}
        else:
            extra_info = dict()
        out_loss = self.loss(x, xrec, **extra_info)
        if isinstance(out_loss, tuple):
            aeloss, log_dict_ae = out_loss
        else:
            # simple loss function
            aeloss = out_loss
            log_dict_ae = {f"val{postfix}/loss/rec": aeloss.detach()}
        full_log_dict = log_dict_ae

        if "optimizer_idx" in extra_info:
            extra_info["optimizer_idx"] = 1
            discloss, log_dict_disc = self.loss(x, xrec, **extra_info)
            full_log_dict.update(log_dict_disc)
        self.log(
            f"val{postfix}/loss/rec",
            log_dict_ae[f"val{postfix}/loss/rec"],
            sync_dist=True,
        )
        self.log_dict(full_log_dict, sync_dist=True)

        if postfix == "_ema":
            self.update_metrics(self.val_ema_metrics, x, xrec)
        else:
            self.update_metrics(self.val_metrics, x, xrec)

        return full_log_dict

    def on_validation_epoch_end(self) -> None:
        metrics = self.val_metrics.compute()
        if self.use_ema:
            metrics.update(self.val_ema_metrics.compute())
        self.log_dict(
            metrics,
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.release_metrics("val_metrics", "val_ema_metrics")

    def on_test_epoch_start(self) -> None:
        self.test_metrics = self.build_metrics("test/metrics/")

    def test_step(self, batch: dict, batch_idx: int) -> None:
        x = self.get_input(batch)
        if self.use_ema:
            with self.ema_scope():
                z, xrec, regularization_log = self(x)
        else:
            z, xrec, regularization_log = self(x)

        self.update_metrics(self.test_metrics, x, xrec)
        if hasattr(self.loss, "get_metrics"):
            loss_metrics = self.loss.get_metrics(x, xrec)
            for name, value in loss_metrics.items():
                self.log(
                    f"test/metrics/{name}",
                    value.mean(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=x.shape[0],
                )

    def on_test_epoch_end(self) -> None:
        test_metrics = self.test_metrics.compute()
        self.log_dict(
            test_metrics,
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.release_metrics("test_metrics")

    def init_metrics(self, metrics_config: Dict):
        self.metrics_config = default(
            metrics_config,
            {
                "psnr": {
                    "target": "torchmetrics.image.PeakSignalNoiseRatio",
                    "params": {
                        "data_range": 1.0,
                        "dim": [1, 2, 3],
                        "reduction": "elementwise_mean",
                    },
                },
                "ssim": {
                    "target": "torchmetrics.image.StructuralSimilarityIndexMeasure",
                    "params": {
                        "data_range": 1.0,
                        "gaussian_kernel": True,
                        "sigma": 1.5,
                        "kernel_size": 11,
                        "reduction": "elementwise_mean",
                    },
                },
            },
        )
        self.val_metrics = None
        self.val_ema_metrics = None
        self.test_metrics = None

    def build_metrics(self, prefix: str):
        return MetricCollection(
            {
                name: instantiate_from_config(config)
                for name, config in self.metrics_config.items()
            },
            prefix=prefix,
        ).to(self.device)

    def release_metrics(self, *metric_names: str) -> None:
        for name in metric_names:
            if getattr(self, name, None) is not None:
                setattr(self, name, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def update_metrics(
        self,
        metrics: MetricCollection,
        x: torch.Tensor,
        xrec: torch.Tensor,
        normalize: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if normalize:
            x = ((x.to(dtype) + 1.0) / 2.0).clamp(0.0, 1.0)
            xrec = ((xrec.to(dtype) + 1.0) / 2.0).clamp(0.0, 1.0)

        with torch.amp.autocast(device_type=x.device.type, dtype=dtype, enabled=False):
            for metric in metrics.values():
                if x.ndim == 5:
                    if isinstance(metric, IMAGE_METRICS):
                        x_flat = rearrange(x, "b c t h w -> (b t) c h w")
                        xrec_flat = rearrange(xrec, "b c t h w -> (b t) c h w")
                        if isinstance(metric, FrechetInceptionDistance):
                            metric.update(x_flat, real=True)
                            metric.update(xrec_flat, real=False)
                        else:
                            metric.update(xrec_flat, x_flat)
                    elif isinstance(metric, FrechetVideoDistance):
                        metric.update(x, real=True)
                        metric.update(xrec, real=False)
                    else:
                        metric.update(xrec, x)
                else:
                    if isinstance(metric, FrechetInceptionDistance):
                        metric.update(x, real=True)
                        metric.update(xrec, real=False)
                    else:
                        metric.update(xrec, x)

    def get_param_groups(
        self, parameter_names: List[List[str]], optimizer_args: List[dict]
    ) -> Tuple[List[Dict[str, Any]], int]:
        groups = []
        num_params = 0
        for names, args in zip(parameter_names, optimizer_args):
            params = []
            for pattern_ in names:
                pattern_params = []
                pattern = re.compile(pattern_)
                for p_name, param in self.named_parameters():
                    if re.match(pattern, p_name):
                        pattern_params.append(param)
                        num_params += param.numel()
                if len(pattern_params) == 0:
                    logpy.warning(f"Did not find parameters for pattern {pattern_}")
                params.extend(pattern_params)
            groups.append({"params": params, **args})
        return groups, num_params

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        if self.trainable_ae_params is None:
            ae_params = self.get_autoencoder_params()
        else:
            ae_params, num_ae_params = self.get_param_groups(
                self.trainable_ae_params, self.ae_optimizer_args
            )
            logpy.info(f"Number of trainable autoencoder parameters: {num_ae_params:,}")
        if self.trainable_disc_params is None:
            disc_params = self.get_discriminator_params()
        else:
            disc_params, num_disc_params = self.get_param_groups(
                self.trainable_disc_params, self.disc_optimizer_args
            )
            logpy.info(
                f"Number of trainable discriminator parameters: {num_disc_params:,}"
            )
        opt_ae = self.instantiate_optimizer_from_config(
            ae_params,
            default(self.lr_g_factor, 1.0) * self.learning_rate,
            self.optimizer_config,
        )
        opts = [opt_ae]
        if len(disc_params) > 0:
            opt_disc = self.instantiate_optimizer_from_config(
                disc_params, self.learning_rate, self.optimizer_config
            )
            opts.append(opt_disc)

        if self.scheduler_config is not None:
            scheduler = instantiate_from_config(self.scheduler_config)
            logpy.info("Setting up LambdaLR scheduler...")
            schedulers = [
                {
                    "scheduler": LambdaLR(opts[0], lr_lambda=scheduler.schedule),
                    "interval": "step",
                    "frequency": 1,
                }
            ]
            if len(opts) > 1:
                schedulers.append({
                    "scheduler": LambdaLR(opts[1], lr_lambda=scheduler.schedule),
                    "interval": "step",
                    "frequency": 1,
                })
            return opts, schedulers

        return opts

    @torch.no_grad()
    def log_images(
        self, batch: dict, additional_log_kwargs: Optional[Dict] = None, **kwargs
    ) -> dict:
        log = dict()
        additional_decode_kwargs = {}
        x = self.get_input(batch)
        additional_decode_kwargs.update(
            {key: batch[key] for key in self.additional_decode_keys.intersection(batch)}
        )

        _, xrec, _ = self(x, **additional_decode_kwargs)
        log["inputs"] = x
        log["reconstructions"] = xrec
        diff = 0.5 * torch.abs(torch.clamp(xrec, -1.0, 1.0) - x)
        diff.clamp_(0, 1.0)
        log["diff"] = 2.0 * diff - 1.0
        # diff_boost shows location of small errors, by boosting their brightness.
        log["diff_boost"] = (
            2.0 * torch.clamp(self.diff_boost_factor * diff, 0.0, 1.0) - 1
        )
        if hasattr(self.loss, "log_images"):
            log.update(self.loss.log_images(x, xrec))
        if self.use_ema:
            with self.ema_scope():
                _, xrec_ema, _ = self(x, **additional_decode_kwargs)
                log["reconstructions_ema"] = xrec_ema
                diff_ema = 0.5 * torch.abs(torch.clamp(xrec_ema, -1.0, 1.0) - x)
                diff_ema.clamp_(0, 1.0)
                log["diff_ema"] = 2.0 * diff_ema - 1.0
                log["diff_boost_ema"] = (
                    2.0 * torch.clamp(self.diff_boost_factor * diff_ema, 0.0, 1.0) - 1
                )
        if additional_log_kwargs:
            additional_decode_kwargs.update(additional_log_kwargs)
            _, xrec_add, _ = self(x, **additional_decode_kwargs)
            log_str = "reconstructions-" + "-".join(
                [f"{key}={additional_log_kwargs[key]}" for key in additional_log_kwargs]
            )
            log[log_str] = xrec_add
        return log

    @torch.no_grad()
    def log_videos(
        self, batch: dict, additional_log_kwargs: Optional[Dict] = None, **kwargs
    ) -> dict:
        log = dict()
        additional_decode_kwargs = {}
        x = self.get_input(batch)
        additional_decode_kwargs.update(
            {key: batch[key] for key in self.additional_decode_keys.intersection(batch)}
        )

        _, xrec, _ = self(x, **additional_decode_kwargs)
        log["inputs"] = x
        log["reconstructions"] = xrec
        if hasattr(self.loss, "log_videos"):
            log.update(self.loss.log_videos(x, xrec))
        if self.use_ema:
            with self.ema_scope():
                _, xrec_ema, _ = self(x, **additional_decode_kwargs)
                log["reconstructions_ema"] = xrec_ema
        if additional_log_kwargs:
            additional_decode_kwargs.update(additional_log_kwargs)
            _, xrec_add, _ = self(x, **additional_decode_kwargs)
            log_str = "reconstructions-" + "-".join(
                [f"{key}={additional_log_kwargs[key]}" for key in additional_log_kwargs]
            )
            log[log_str] = xrec_add
        return log


class AutoencodingEngineLegacy(AutoencodingEngine):
    def __init__(self, embed_dim: int, **kwargs):
        self.max_batch_size = kwargs.pop("max_batch_size", None)
        ddconfig = kwargs.pop("ddconfig")
        ckpt_path = kwargs.pop("ckpt_path", None)
        ckpt_engine = kwargs.pop("ckpt_engine", None)
        super().__init__(
            encoder_config={
                "target": "sgm.modules.diffusionmodules.model.Encoder",
                "params": ddconfig,
            },
            decoder_config={
                "target": "sgm.modules.diffusionmodules.model.Decoder",
                "params": ddconfig,
            },
            **kwargs,
        )
        self.quant_conv = torch.nn.Conv2d(
            (1 + ddconfig["double_z"]) * ddconfig["z_channels"],
            (1 + ddconfig["double_z"]) * embed_dim,
            1,
        )
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.embed_dim = embed_dim

        if self.use_ema:
            self.model_ema = LitEma(self, decay=self.ema_decay)

        self.apply_ckpt(default(ckpt_path, ckpt_engine))

    def get_autoencoder_params(self) -> list:
        params = super().get_autoencoder_params()
        params += list(self.quant_conv.parameters())
        params += list(self.post_quant_conv.parameters())
        return params

    def encode(
        self, x: torch.Tensor, return_reg_log: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        if self.max_batch_size is None:
            z = self.encoder(x)
            z = self.quant_conv(z)
        else:
            N = x.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            z = list()
            for i_batch in range(n_batches):
                z_batch = self.encoder(x[i_batch * bs : (i_batch + 1) * bs])
                z_batch = self.quant_conv(z_batch)
                z.append(z_batch)
            z = torch.cat(z, 0)

        z, reg_log = self.regularization(z)
        if return_reg_log:
            return z, reg_log
        return z

    def decode(self, z: torch.Tensor, **decoder_kwargs) -> torch.Tensor:
        if self.max_batch_size is None:
            dec = self.post_quant_conv(z)
            dec = self.decoder(dec, **decoder_kwargs)
        else:
            N = z.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            dec = list()
            for i_batch in range(n_batches):
                dec_batch = self.post_quant_conv(z[i_batch * bs : (i_batch + 1) * bs])
                dec_batch = self.decoder(dec_batch, **decoder_kwargs)
                dec.append(dec_batch)
            dec = torch.cat(dec, 0)

        return dec


class AutoencoderKL(AutoencodingEngineLegacy):
    def __init__(self, **kwargs):
        if "lossconfig" in kwargs:
            kwargs["loss_config"] = kwargs.pop("lossconfig")
        super().__init__(
            regularizer_config={
                "target": (
                    "sgm.modules.autoencoding.regularizers"
                    ".DiagonalGaussianRegularizer"
                )
            },
            **kwargs,
        )


class AutoencoderLegacyVQ(AutoencodingEngineLegacy):
    def __init__(
        self,
        embed_dim: int,
        n_embed: int,
        sane_index_shape: bool = False,
        log_perplexity: bool = False,
        entropy_loss_ratio: float = 0.0,
        l2_norm: bool = False,
        **kwargs,
    ):
        if "lossconfig" in kwargs:
            logpy.warning(f"Parameter `lossconfig` is deprecated, use `loss_config`.")
            kwargs["loss_config"] = kwargs.pop("lossconfig")
        super().__init__(
            embed_dim=embed_dim,
            regularizer_config={
                "target": (
                    "sgm.modules.autoencoding.regularizers.quantize"
                    ".VectorQuantizer"
                ),
                "params": {
                    "n_e": n_embed,
                    "e_dim": embed_dim,
                    "sane_index_shape": sane_index_shape,
                    "log_perplexity": log_perplexity,
                    "entropy_loss_ratio": entropy_loss_ratio,
                    "l2_norm": l2_norm,
                },
            },
            **kwargs,
        )
