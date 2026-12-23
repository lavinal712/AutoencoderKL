import os
from functools import cached_property
from typing import Optional

import pytorch_lightning as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchvision.datasets import ImageNet

from sgm.data.augmentations import build_transform


class ImageNetDataset(ImageNet):
    def __init__(
        self,
        root_dir,
        split="train",
        transform=None,
        **kwargs,
    ):
        super().__init__(
            root=root_dir,
            split=split,
            transform=transform,
            **kwargs,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)
        return {"jpg": image, "cls": label}


class ImageNetLoader(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        train: Optional[DictConfig] = None,
        validation: Optional[DictConfig] = None,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        shuffle: bool = False,
        drop_last: bool = False,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ):
        super().__init__()

        self.batch_size = batch_size
        self.num_workers = num_workers if num_workers is not None else batch_size * 2
        self.prefetch_factor = prefetch_factor if self.num_workers > 0 else None
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and self.num_workers > 0

        self.train_config = train
        self.validation_config = validation

    def prepare_data(self):
        pass

    @cached_property
    def train_dataset(self):
        config = self.train_config
        if config is None:
            raise ValueError("ImageNet training requires a train configuration.")
        return ImageNetDataset(
            root_dir=config.root_dir,
            split="train",
            transform=build_transform(**(config.get("transform_config") or {})),
        )

    @cached_property
    def test_dataset(self):
        config = self.validation_config
        if config is None:
            raise ValueError("ImageNet testing requires a validation configuration.")
        return ImageNetDataset(
            root_dir=config.root_dir,
            split="val",
            transform=build_transform(**(config.get("transform_config") or {})),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            drop_last=self.drop_last,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            drop_last=False,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        if self.validation_config is None:
            return []
        return self.test_dataloader()
