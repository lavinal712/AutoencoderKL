import os
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torchmetrics import Metric

_STYLEGAN_V_I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"
_I3D_FEATURE_DIM = 400
_I3D_MIN_FRAMES = 9


def _resolve_i3d_ckpt(ckpt_path: Optional[str] = None) -> str:
    if ckpt_path is not None:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"I3D checkpoint not found: {ckpt_path}")
        return ckpt_path

    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / "i3d_torchscript.pt"

    if not cached_file.exists():
        fd, tmp_path = tempfile.mkstemp(dir=str(cache_dir), suffix=".tmp")
        os.close(fd)
        try:
            torch.hub.download_url_to_file(_STYLEGAN_V_I3D_URL, tmp_path, progress=True)
            os.replace(tmp_path, cached_file)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return str(cached_file)


def _compute_fvd(mu1: Tensor, sigma1: Tensor, mu2: Tensor, sigma2: Tensor) -> Tensor:
    """Compute Fréchet distance between two multivariate Gaussians in pure PyTorch."""
    a = (mu1 - mu2).square().sum(dim=-1)
    b = sigma1.trace() + sigma2.trace()
    c = torch.linalg.eigvals(sigma1 @ sigma2).sqrt().real.sum(dim=-1)
    return a + b - 2 * c


class _NoTrainI3D(nn.Module):
    """Frozen StyleGAN-V TorchScript I3D wrapper kept permanently in eval mode."""

    def __init__(self, ckpt_path: Optional[str] = None) -> None:
        super().__init__()
        self.model = torch.jit.load(_resolve_i3d_ckpt(ckpt_path), map_location="cpu").eval()
        self.requires_grad_(False)

    def train(self, mode: bool = True) -> "_NoTrainI3D":
        return self

    @torch.no_grad()
    def forward(self, videos: Tensor) -> Tensor:
        if videos.shape[1] == 1:
            videos = videos.repeat(1, 3, 1, 1, 1)

        b, _, t, h, w = videos.shape
        videos = videos.to(dtype=torch.float32) * 2.0 - 1.0

        if (h, w) != (224, 224):
            videos = rearrange(videos, "b c t h w -> (b t) c h w")
            videos = F.interpolate(videos, size=(224, 224), mode="bilinear", align_corners=False)
            videos = rearrange(videos, "(b t) c h w -> b c t h w", b=b, t=t)

        return self.model(videos, rescale=False, resize=False, return_features=True)


class FrechetVideoDistance(Metric):
    """
    Fréchet Video Distance (FVD) mimicking `torchmetrics.image.FrechetInceptionDistance`.

    Expects 5D `(B, C, T, H, W)` video tensors:
    - `normalize=False` (default): `uint8` tensors in `[0, 255]`
    - `normalize=True`: `float` tensors in `[0, 1]`
    """

    higher_is_better: bool = False
    is_differentiable: bool = False
    full_state_update: bool = False

    real_features_sum: Tensor
    real_features_cov_sum: Tensor
    real_features_num_samples: Tensor
    fake_features_sum: Tensor
    fake_features_cov_sum: Tensor
    fake_features_num_samples: Tensor

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        reset_real_features: bool = True,
        normalize: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(reset_real_features, bool):
            raise ValueError("Argument `reset_real_features` expected to be a bool")
        if not isinstance(normalize, bool):
            raise ValueError("Argument `normalize` expected to be a bool")

        self.reset_real_features = reset_real_features
        self.normalize = normalize
        self.i3d = _NoTrainI3D(ckpt_path)

        mx_num_feets = (_I3D_FEATURE_DIM, _I3D_FEATURE_DIM)
        self.add_state("real_features_sum", torch.zeros(_I3D_FEATURE_DIM).double(), dist_reduce_fx="sum")
        self.add_state("real_features_cov_sum", torch.zeros(mx_num_feets).double(), dist_reduce_fx="sum")
        self.add_state("real_features_num_samples", torch.tensor(0).long(), dist_reduce_fx="sum")

        self.add_state("fake_features_sum", torch.zeros(_I3D_FEATURE_DIM).double(), dist_reduce_fx="sum")
        self.add_state("fake_features_cov_sum", torch.zeros(mx_num_feets).double(), dist_reduce_fx="sum")
        self.add_state("fake_features_num_samples", torch.tensor(0).long(), dist_reduce_fx="sum")

    def update(self, videos: Tensor, real: bool) -> None:
        if videos.ndim != 5 or videos.shape[2] < _I3D_MIN_FRAMES:
            return

        if self.normalize:
            if not videos.is_floating_point():
                raise ValueError("When `normalize=True`, expected floating point tensors in [0, 1].")
        else:
            if videos.dtype != torch.uint8:
                raise ValueError("When `normalize=False`, expected `torch.uint8` tensors in [0, 255].")
            videos = videos.float() / 255.0

        features = self.i3d(videos).double()

        if features.dim() == 1:
            features = features.unsqueeze(0)
        if real:
            self.real_features_sum += features.sum(dim=0)
            self.real_features_cov_sum += features.t().mm(features)
            self.real_features_num_samples += videos.shape[0]
        else:
            self.fake_features_sum += features.sum(dim=0)
            self.fake_features_cov_sum += features.t().mm(features)
            self.fake_features_num_samples += videos.shape[0]

    def compute(self) -> Tensor:
        if self.real_features_num_samples < 2 or self.fake_features_num_samples < 2:
            return torch.tensor(float("nan"), device=self.device)

        mean_real = (self.real_features_sum / self.real_features_num_samples).unsqueeze(0)
        mean_fake = (self.fake_features_sum / self.fake_features_num_samples).unsqueeze(0)

        cov_real_num = self.real_features_cov_sum - self.real_features_num_samples * mean_real.t().mm(mean_real)
        cov_real = cov_real_num / (self.real_features_num_samples - 1)
        cov_fake_num = self.fake_features_cov_sum - self.fake_features_num_samples * mean_fake.t().mm(mean_fake)
        cov_fake = cov_fake_num / (self.fake_features_num_samples - 1)

        return _compute_fvd(mean_real.squeeze(0), cov_real, mean_fake.squeeze(0), cov_fake).float()

    def reset(self) -> None:
        if not self.reset_real_features:
            real_features_sum = self.real_features_sum
            real_features_cov_sum = self.real_features_cov_sum
            real_features_num_samples = self.real_features_num_samples
            super().reset()
            self.real_features_sum = real_features_sum
            self.real_features_cov_sum = real_features_cov_sum
            self.real_features_num_samples = real_features_num_samples
        else:
            super().reset()
