import os
from itertools import islice
from typing import Optional

import av
import joblib
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchvision.datasets import UCF101

from sgm.data.augmentations import build_transform


class UCF101Dataset(UCF101):
    def __init__(
        self,
        root_dir,
        split="train",
        transform=None,
        frames_per_clip=17,
        step_between_clips=17,
        **kwargs,
    ):
        self.sampling = "all" if split == "train" else "center"

        super().__init__(
            root=os.path.join(root_dir, "UCF-101"),
            annotation_path=os.path.join(root_dir, "ucfTrainTestlist"),
            frames_per_clip=frames_per_clip,
            step_between_clips=step_between_clips,
            train=(split == "train"),
            transform=transform,
            output_format="TCHW",
            **kwargs,
        )

    def __len__(self):
        if self.sampling == "all":
            return super().__len__()
        return self.video_clips.num_videos()

    def __getitem__(self, idx):
        length = self.video_clips.num_frames
        if self.sampling == "all":
            video_idx, clip_idx = self.video_clips.get_clip_location(idx)
            start = clip_idx * self.video_clips.step
        else:
            video_idx = idx
            start = max(0, (len(self.video_clips.video_pts[idx]) - length) // 2)

        path, label = self.samples[self.indices[video_idx]]
        with av.open(path) as container:
            clip = islice(container.decode(video=0), start, start + length)
            frames = [torch.from_numpy(f.to_ndarray(format="rgb24")) for f in clip]
        if len(frames) != length:
            raise ValueError(f"Expected {length} frames in {path}, got {len(frames)}")

        video = torch.stack(frames).permute(0, 3, 1, 2)
        if self.transform is not None:
            video = self.transform(video)

        return {"mp4": video.permute(1, 0, 2, 3).contiguous(), "cls": label}


class UCF101Loader(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        train: Optional[DictConfig] = None,
        test: Optional[DictConfig] = None,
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

        self.configs = {"train": train, "test": test}
        self.datasets = {}

    def get_dataset(self, split: str) -> UCF101Dataset:
        if split in self.datasets:
            return self.datasets[split]

        config = self.configs[split]
        if config is None:
            raise ValueError(f"UCF101Loader requires a '{split}' configuration.")

        devices = self.trainer.num_devices if self.trainer is not None else 1
        local_size = int(os.environ.get("LOCAL_WORLD_SIZE", devices))
        workers = min(self.num_workers, max(0, joblib.cpu_count() // local_size - 1))

        metadata = None
        root = os.path.abspath(config.root_dir)
        for key, dataset in self.datasets.items():
            if os.path.abspath(self.configs[key].root_dir) == root:
                metadata = dataset.metadata
                break

        transform_config = config.get("transform_config") or {}
        self.datasets[split] = UCF101Dataset(
            root_dir=config.root_dir,
            frames_per_clip=config.get("frames_per_clip", 17),
            step_between_clips=config.get("step_between_clips", 17),
            split=split,
            transform=build_transform(**transform_config),
            num_workers=workers,
            _precomputed_metadata=metadata,
        )
        return self.datasets[split]

    def prepare_data(self):
        pass

    def train_dataloader(self):
        return DataLoader(
            self.get_dataset("train"),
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
            self.get_dataset("test"),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            drop_last=False,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        if self.configs["test"] is None:
            return []
        return self.test_dataloader()
