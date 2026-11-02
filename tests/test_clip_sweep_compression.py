import torch

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.clip_sweep_compression import (
    build_model,
    compress_last_sweep,
    train_one_sweep,
)


def test_physion_baseline_uses_cartesian_hidden_map() -> None:
    model = build_model(grid_size=8, hidden_size=2_000, seed=3)

    assert model.hidden_spatial_sides == (45,)
    assert model.hidden_widths == (2_025,)


def test_compression_prunes_silent_and_collapses_exact_cofirers() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        current_frame_input=True,
    )
    incoming = model.layers[0]
    incoming.weight.copy_(torch.tensor([1.0, 3.0, 2.0, 5.0]))
    incoming.bias.copy_(torch.tensor([0.2, 0.6, 0.1, 0.4]))
    activity = torch.tensor(
        [
            [True, True, False, False],
            [False, False, True, False],
            [True, True, False, False],
        ]
    )

    result = compress_last_sweep(model, activity)

    assert result.neurons_before == 4
    assert result.active_neurons == 3
    assert result.neurons_after == 2
    assert result.inactive_pruned == 1
    assert result.coactive_collapsed == 1
    assert model.hidden_size == 2
    assert model.layers[0].target_count == 2
    assert model.layers[1].source_count == 2
    assert model.layers[0].edge_count == 2
    assert model.layers[1].edge_count == 4
    assert torch.allclose(model.layers[0].weight, torch.tensor([4.0, 2.0]))
    assert torch.allclose(model.layers[0].bias, torch.tensor([0.5, 0.1]))

    record = model.record_from_pair(
        torch.tensor([[0.0]]),
        torch.tensor([[1.0]]),
    )
    model.correct(record, torch.tensor([[0.25]]))
    assert record.hidden[0].shape == (2,)


def test_sweep_records_one_hidden_mask_per_trainable_transition() -> None:
    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_size=4,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        pixel_residual_input=True,
    )
    clip = torch.zeros(5, 2, 2)
    clip[1, 0, 0] = 1
    clip[2, 0, 1] = 1

    activity = train_one_sweep(
        model,
        clip,
        homeostasis_window=2,
        homeostasis_gain=0.001,
        homeostasis_deadband=0.02,
        homeostasis_ema_gain=0.1,
    )

    assert activity.shape == (3, 4)
    assert activity.dtype == torch.bool
    assert model.activity_observations == 3
