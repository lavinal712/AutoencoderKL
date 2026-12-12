__all__ = [
    "GeneralLPIPSWithDiscriminator",
    "DistillationLoss",
    "DistillationLossWithDiscriminator",
    "HaarWaveletLoss",
    "LatentLPIPS",
    "VFLossWithDiscriminator",
]

from .discriminator_loss import GeneralLPIPSWithDiscriminator
from .distillation_loss import DistillationLoss, DistillationLossWithDiscriminator
from .lpips import LatentLPIPS
from .vf_loss import VFLossWithDiscriminator
from .wavelet_loss import HaarWaveletLoss
