from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from sgm.data.augmentations import build_transform
from sgm.util import instantiate_from_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_gradient_accumulation_belongs_to_model(path):
    config = OmegaConf.load(path)
    assert "accumulate_grad_batches" not in config.lightning.trainer
    steps = config.model.params.accumulate_grad_batches
    assert type(steps) is int and steps > 0


def test_missing_config_target():
    with pytest.raises(KeyError, match="target"):
        instantiate_from_config({"params": {}})


def test_image_preprocessing():
    image = Image.new("RGB", (12, 8), color=(255, 0, 128))
    x = build_transform(size=4)(image)
    expected = torch.tensor([1.0, -1.0, 1 / 255]).view(3, 1, 1).expand(3, 4, 4)
    torch.testing.assert_close(x, expected, rtol=0, atol=1e-6)
