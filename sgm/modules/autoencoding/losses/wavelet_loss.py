from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .discriminator_loss import build_pixel_loss


def haar_dwt_2d(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")

    x0 = x[:, :, :, 0::2]
    x1 = x[:, :, :, 1::2]
    low_w = (x0 + x1) * 0.5
    high_w = (x0 - x1) * 0.5

    ll = (low_w[:, :, 0::2, :] + low_w[:, :, 1::2, :]) * 0.5
    lh = (low_w[:, :, 0::2, :] - low_w[:, :, 1::2, :]) * 0.5
    hl = (high_w[:, :, 0::2, :] + high_w[:, :, 1::2, :]) * 0.5
    hh = (high_w[:, :, 0::2, :] - high_w[:, :, 1::2, :]) * 0.5
    return torch.cat([ll, lh, hl, hh], dim=1)


def haar_dwt_3d(x: torch.Tensor) -> torch.Tensor:
    if x.shape[2] % 2 != 0:
        x = torch.cat([x[:, :, :1], x], dim=2)
    if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2, 0, 0), mode="replicate")

    t0 = x[:, :, 0::2]
    t1 = x[:, :, 1::2]
    low_t = (t0 + t1) * 0.5
    high_t = (t0 - t1) * 0.5

    lt_lh = (low_t[:, :, :, 0::2] + low_t[:, :, :, 1::2]) * 0.5
    lt_hh = (low_t[:, :, :, 0::2] - low_t[:, :, :, 1::2]) * 0.5
    ht_lh = (high_t[:, :, :, 0::2] + high_t[:, :, :, 1::2]) * 0.5
    ht_hh = (high_t[:, :, :, 0::2] - high_t[:, :, :, 1::2]) * 0.5

    subbands = []
    for band in (lt_lh, lt_hh, ht_lh, ht_hh):
        subbands.append((band[:, :, :, :, 0::2] + band[:, :, :, :, 1::2]) * 0.5)
        subbands.append((band[:, :, :, :, 0::2] - band[:, :, :, :, 1::2]) * 0.5)
    return torch.cat(subbands, dim=1)


class HaarWaveletLoss(nn.Module):
    def __init__(
        self,
        weight: float = 0.2,
        levels: int = 2,
        low_freq_weight: float = 0.2,
        high_freq_weight: float = 1.0,
        pixel_loss: Union[str, Dict[str, float]] = "l1",
    ):
        super().__init__()
        assert levels >= 1
        assert weight >= 0.0 and low_freq_weight >= 0.0 and high_freq_weight >= 0.0

        self.weight = weight
        self.levels = levels
        self.low_freq_weight = low_freq_weight
        self.high_freq_weight = high_freq_weight
        self.pixel_loss = build_pixel_loss(pixel_loss)

    def forward(
        self, inputs: torch.Tensor, reconstructions: torch.Tensor
    ) -> torch.Tensor:
        assert inputs.ndim in (4, 5), f"Expected 4D or 5D tensor, got {inputs.ndim}D"
        assert inputs.shape == reconstructions.shape
        is_video = inputs.ndim == 5
        channels = inputs.shape[1]
        loss = inputs.new_zeros(())

        for _ in range(self.levels):
            if min(inputs.shape[-2:]) < 2:
                break
            if is_video and inputs.shape[2] > 1:
                subbands_inputs = haar_dwt_3d(inputs)
                subbands_reconstructions = haar_dwt_3d(reconstructions)
            elif is_video:
                subbands_inputs = haar_dwt_2d(inputs[:, :, 0]).unsqueeze(2)
                subbands_reconstructions = haar_dwt_2d(reconstructions[:, :, 0]).unsqueeze(2)
            else:
                subbands_inputs = haar_dwt_2d(inputs)
                subbands_reconstructions = haar_dwt_2d(reconstructions)

            low_inputs, high_inputs = subbands_inputs[:, :channels], subbands_inputs[:, channels:]
            low_reconstructions, high_reconstructions = (
                subbands_reconstructions[:, :channels],
                subbands_reconstructions[:, channels:],
            )

            if self.low_freq_weight > 0.0:
                loss = loss + self.low_freq_weight * self.pixel_loss(
                    low_inputs, low_reconstructions
                ).mean()
            if self.high_freq_weight > 0.0:
                loss = loss + self.high_freq_weight * self.pixel_loss(
                    high_inputs, high_reconstructions
                ).mean()

            inputs, reconstructions = low_inputs, low_reconstructions

        return self.weight * loss
