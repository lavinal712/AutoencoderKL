import av
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sgm.data.ucf101 import UCF101Dataset, UCF101Loader


def write_video(path, length, *, b_frames=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(path, "w") as container:
        stream = container.add_stream("mpeg4" if b_frames else "ffv1", rate=25)
        stream.width, stream.height = 24, 16
        stream.pix_fmt = "yuv420p" if b_frames else "bgr0"
        if b_frames:
            stream.codec_context.max_b_frames = 2
            stream.codec_context.qmax = 2

        for i in range(length):
            # Space frame numbers apart for lossy MPEG-4. FFV1 preserves RGB exactly.
            color = i * 12 if b_frames else (i, 64, 192)
            pixels = np.full((16, 24, 3), color, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


@pytest.fixture(scope="module")
def ucf_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("ucf101")
    videos = root / "UCF-101"
    write_video(videos / "Archery/train.avi", 20, b_frames=True)
    write_video(videos / "Archery/test.avi", 22)
    write_video(videos / "Boxing/test.avi", 37)
    splits = root / "ucfTrainTestlist"
    splits.mkdir()
    (splits / "trainlist01.txt").write_text("Archery/train.avi 1\n")
    (splits / "testlist01.txt").write_text("Archery/test.avi\nBoxing/test.avi\n")
    return root


def test_training_clip_stride_and_frame_order(ucf_root):
    dataset = UCF101Dataset(
        ucf_root, split="train", frames_per_clip=5, step_between_clips=4, num_workers=0
    )
    assert len(dataset) == 4
    for index, start in enumerate([0, 4, 8, 12]):
        sample = dataset[index]
        video = sample["mp4"]
        assert sample["cls"] == 0
        assert video.shape == (3, 5, 16, 24) and video.is_contiguous()
        frame_ids = (video.float().mean(dim=(0, 2, 3)) / 12).round().long()
        torch.testing.assert_close(frame_ids, torch.arange(start, start + 5))


def test_one_center_clip_per_video(ucf_root):
    dataset = UCF101Dataset(ucf_root, split="test", num_workers=0)
    assert len(dataset) == 2
    # For 22 and 37 frames, the first of the 17 center frames is 2 and 10.
    for index, start in enumerate([2, 10]):
        sample = dataset[index]
        assert sample["cls"] == index
        expected = torch.arange(start, start + 17, dtype=torch.uint8)
        torch.testing.assert_close(sample["mp4"][0, :, 0, 0], expected)


def test_validation_reuses_test_data_and_keeps_partial_batch(ucf_root):
    train = OmegaConf.create(
        {"root_dir": str(ucf_root), "frames_per_clip": 5, "step_between_clips": 4}
    )
    test = OmegaConf.create({"root_dir": str(ucf_root), "transform_config": {"size": 8}})
    loader = UCF101Loader(batch_size=3, train=train, test=test, drop_last=True)
    training = loader.train_dataloader()
    assert len(training.dataset) == 4 and len(training) == 1

    validation = loader.val_dataloader()
    assert validation.dataset is loader.test_dataloader().dataset
    batch = next(iter(validation))
    assert batch["mp4"].shape == (2, 3, 17, 8, 8)
    torch.testing.assert_close(batch["cls"], torch.tensor([0, 1]))
    expected = torch.tensor([2.0, 64.0, 192.0]) / 127.5 - 1
    torch.testing.assert_close(batch["mp4"][0, :, 0, 0, 0], expected)


def test_short_video_is_skipped_in_training_and_rejected_in_eval(ucf_root):
    train = UCF101Dataset(ucf_root, split="train", frames_per_clip=23, num_workers=0)
    assert len(train) == 0
    test = UCF101Dataset(ucf_root, split="test", frames_per_clip=23, num_workers=0)
    with pytest.raises(ValueError, match=r"Expected 23 frames in .*test\.avi, got 22"):
        test[0]


def test_train_only_loader_skips_validation(tmp_path):
    config = OmegaConf.create({"root_dir": str(tmp_path)})
    loader = UCF101Loader(batch_size=1, train=config)
    assert loader.val_dataloader() == []
    with pytest.raises(ValueError, match="requires a 'test' configuration"):
        loader.test_dataloader()
