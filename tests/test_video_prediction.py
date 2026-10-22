from pathlib import Path

import pytest
import torch
from PIL import Image

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.data import (
    discover_clip_directories,
    iter_clips,
    load_clip,
)
from experiments.video.prediction import (
    evaluate_video,
    resolve_device,
    save_one_step_prediction_preview,
    train_online,
)
from experiments.video.spatial_adapter import spatially_pool_clip


def _write_clip(directory: Path, values: list[int]) -> None:
    directory.mkdir(parents=True)
    for index, value in enumerate(values):
        Image.new("RGB", (8, 4), (value, value, value)).save(
            directory / f"{index:04}.png"
        )


def test_frame_directory_loader_orders_strides_and_resizes(
    tmp_path: Path,
) -> None:
    clip_directory = tmp_path / "train" / "clip-a"
    _write_clip(clip_directory, [0, 20, 40, 60, 80, 100])

    clip = load_clip(
        clip_directory,
        size=4,
        frame_stride=2,
    )

    assert clip.shape == (3, 4, 4)
    assert torch.allclose(
        clip[:, 0, 0],
        torch.tensor([0.0, 40 / 255, 80 / 255]),
    )


def test_clip_discovery_keeps_train_and_test_separate(
    tmp_path: Path,
) -> None:
    train = tmp_path / "train" / "nested" / "train-clip"
    test = tmp_path / "test" / "test-clip"
    _write_clip(train, [0, 10, 20])
    _write_clip(test, [30, 40, 50])

    assert discover_clip_directories(tmp_path, "train") == [train]
    loaded = list(
        iter_clips(
            tmp_path,
            "test",
            size=2,
            frame_stride=1,
        )
    )
    assert [path for path, _ in loaded] == [test]


def test_frame_loader_preserves_rgb_channels(tmp_path: Path) -> None:
    directory = tmp_path / "train" / "rgb"
    directory.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (4, 4), (255, index * 20, 0)).save(
            directory / f"{index:04}.png"
        )

    clip = load_clip(directory, size=4, channels=3, frame_stride=1)

    assert clip.shape == (3, 4, 4, 3)
    assert torch.allclose(clip[0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))


def test_fixed_spatial_adapter_pools_rgb_without_mixing_channels() -> None:
    clip = torch.zeros(2, 8, 8, 3)
    clip[:, :4, :4] = torch.tensor([1.0, 0.5, 0.25])

    adapted = spatially_pool_clip(clip, pool_size=4)

    assert adapted.shape == (2, 2, 2, 3)
    assert torch.equal(
        adapted[:, 0, 0],
        torch.tensor([[1.0, 0.5, 0.25], [1.0, 0.5, 0.25]]),
    )
    assert torch.equal(adapted[:, 1, 1], torch.zeros(2, 3))


def test_fixed_spatial_adapter_preserves_grayscale_shape() -> None:
    clip = torch.ones(2, 8, 8)

    adapted = spatially_pool_clip(clip, pool_size=4)

    assert adapted.shape == (2, 2, 2)
    assert torch.equal(adapted, torch.ones_like(adapted))


def test_one_step_prediction_preview_contains_each_transition(
    tmp_path: Path,
) -> None:
    clip = torch.zeros(5, 4, 4)
    clip[1, 1, 1] = 1
    clip[2, 1, 2] = 1
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_size=8,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        bottleneck_fraction=None,
        current_frame_input=True,
    )
    destination = tmp_path / "predictions.gif"

    save_one_step_prediction_preview(model, clip, destination)

    with Image.open(destination) as preview:
        assert preview.n_frames == 3
        assert preview.width == 4 * 4 * 6
        assert preview.height > 4 * 4


def test_video_harness_trains_and_reports_generic_metrics() -> None:
    frames = torch.zeros(8, 4, 4)
    for index in range(frames.shape[0]):
        frames[index, 1, index % 4] = 1.0
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_size=8,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        local_connectivity_fraction=0.5,
        bottleneck_fraction=None,
    )
    for layer in model.layers:
        layer.bias.zero_()
    old_weights = [layer.weight.clone() for layer in model.layers]

    train_online(
        model,
        [frames],
        observations=12,
        pruning_interval=None,
        minimum_activity_rate=0.0,
        minimum_weight=0.0,
    )
    saved_state = model.previous_first_raw.clone()
    saved_input_frame = model.previous_input_frame.clone()
    metrics = evaluate_video(model, [frames], rollout_horizon=3)

    assert any(
        torch.any(layer.weight != old_weight)
        for layer, old_weight in zip(model.layers, old_weights)
    )
    assert metrics.frame_count == 6
    assert 0 <= metrics.motion_precision <= 1
    assert 0 <= metrics.motion_recall <= 1
    assert 0 <= metrics.motion_f1 <= 1
    assert metrics.residual_mse >= 0
    assert metrics.persistence_mse > 0
    assert metrics.rollout_mse >= 0
    assert torch.equal(model.previous_first_raw, saved_state)
    assert torch.equal(model.previous_input_frame, saved_input_frame)


def test_model_state_moves_to_requested_device() -> None:
    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_size=4,
        bottleneck_fraction=None,
    ).to(resolve_device("cpu"))

    assert model.device == torch.device("cpu")
    assert all(layer.weight.device.type == "cpu" for layer in model.layers)
    assert all(
        controller.integral.device.type == "cpu"
        for controller in model.bias_controllers
    )
    assert all(counts.device.type == "cpu" for counts in model.activity_counts)
    assert model.previous_input_frame.device.type == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)
def test_cuda_model_runs_forward_and_correction() -> None:
    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_size=4,
        hidden_layer_count=1,
        bottleneck_fraction=None,
    ).to("cuda")
    frames = torch.zeros(3, 2, 2, device="cuda")
    frames[1, 0, 0] = 1
    frames[2, 0, 1] = 1

    model.prime_state(frames[0])
    record = model.forward(frames[1])
    model.correct(record, frames[2] - frames[1])

    assert record.predicted_delta.device.type == "cuda"
