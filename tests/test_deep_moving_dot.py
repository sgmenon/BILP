from dataclasses import replace

import pytest
import torch

from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    apply_soft_weight_update_,
    contracting_hidden_sides,
    linear_hidden_widths,
    square_hidden_sides,
)
from experiments.moving_dot.shallow import (
    DotState,
    frame_from_state,
    sample_trajectory,
    sample_transition,
)


def test_soft_weight_depression_preserves_trainable_positive_weight() -> None:
    weight = torch.tensor([0.5, 0.5, 0.5])
    update = torch.tensor([-0.01, -1.0, 0.2])

    apply_soft_weight_update_(weight, update, minimum_weight=1e-4)

    assert torch.isclose(weight[0], 0.5 * torch.exp(torch.tensor(-0.02)))
    assert weight[1] >= 1e-4
    assert torch.isclose(weight[2], torch.tensor(0.7))


def test_soft_weight_potentiation_saturates_at_maximum() -> None:
    weight = torch.tensor([0.9, 1.0])

    apply_soft_weight_update_(
        weight,
        torch.tensor([0.2, 0.5]),
        minimum_weight=1e-4,
        maximum_weight=1.0,
    )

    expected = torch.tensor(
        [1.0 - 0.1 * float(torch.exp(torch.tensor(-2.0)).item()), 1.0]
    )
    assert torch.allclose(weight, expected, atol=1e-5)
    assert torch.all(weight <= 1.0)


def test_requested_replay_survives_applied_weight_saturation() -> None:
    requested_model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        inhibitory_fraction=0.0,
        plasticity_replay_signal="requested",
    )
    applied_model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        inhibitory_fraction=0.0,
        plasticity_replay_signal="applied",
    )
    updates = []
    for model in (requested_model, applied_model):
        layer = model.layers[0]
        layer.weight.fill_(model.maximum_weight)
        layer.bias.zero_()
        updates.append(
            model._update_layer(
                0,
                torch.ones(layer.source_count),
                torch.ones(layer.target_count),
                torch.ones(layer.edge_count, dtype=torch.bool),
            )
        )

    assert torch.all(updates[0] > 0)
    assert torch.count_nonzero(updates[1]) == 0


def test_requested_replay_is_default_and_bounded_mode_is_removed() -> None:
    model = DeepMovingDotPredictor()

    assert model.plasticity_replay_signal == "requested"
    with pytest.raises(ValueError, match="requested or applied"):
        DeepMovingDotPredictor(plasticity_replay_signal="bounded")


def test_ais_threshold_and_neuron_weight_control_whole_neuron_output() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        inhibitory_fraction=0.0,
    )
    layer = model.layers[0]
    layer.weight.fill_(1.0)
    layer.bias.zero_()
    model.ais_threshold[0].fill_(0.5)
    model.neuron_weight[0].copy_(torch.tensor([2.0, 0.5]))

    output, _, _ = model._forward_layer(0, torch.ones(1))

    assert torch.equal(output, torch.tensor([1.0, 0.25]))


def test_integrals_decay_once_when_two_corrections_share_a_cycle() -> None:
    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_size=8,
        hidden_layer_count=2,
        bias_proportional_gain=0.0,
        bias_integral_gain=0.0,
        bias_integral_decay=0.5,
    )
    for controller in model.bias_controllers:
        controller.integral.fill_(2.0)
    previous = torch.zeros(2, 2)
    current = torch.ones(2, 2)
    model.prime_state(previous)
    model.layers[-1].weight.zero_()
    record = model.forward(current)

    model.correct_hidden_requests(record, record.hidden)
    model.correct(record, record.predicted_delta)

    assert all(
        torch.equal(controller.integral, torch.ones_like(controller.integral))
        for controller in model.bias_controllers
    )


def test_linear_hidden_widths_peak_in_middle_layers() -> None:
    assert linear_hidden_widths(256, 512, 1024, 5) == (
        256,
        640,
        1024,
        768,
        512,
    )
    assert linear_hidden_widths(256, 512, 1024, 4) == (
        256,
        1024,
        1024,
        512,
    )
    assert linear_hidden_widths(256, 512, 1024, 2) == (1024, 1024)


def test_contracting_hidden_sides_descend_from_peak_to_output() -> None:
    assert contracting_hidden_sides(16, 32, 5) == (32, 28, 24, 20, 16)
    assert contracting_hidden_sides(16, 31, 4) == (31, 26, 21, 16)
    assert contracting_hidden_sides(16, 31, 2) == (31, 16)


def test_square_hidden_sides_preserve_approximate_capacity() -> None:
    assert square_hidden_sides(2_000, 3) == (45, 45, 45)
    assert square_hidden_sides(1_024, 2) == (32, 32)


def test_spatial_hidden_sides_derive_temporal_widths() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=3,
        hidden_spatial_sides=(4, 5, 4),
    )

    assert model.hidden_widths == (32, 25, 16)
    assert model.hidden_spatial_shapes == (
        (4, 4, 2),
        (5, 5, 1),
        (4, 4, 1),
    )
    assert [layer.target_count for layer in model.layers] == [32, 25, 16, 32]


def test_output_can_receive_every_hidden_granule_map() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=2,
        hidden_spatial_sides=(4, 3),
        output_from_all_hidden=True,
        local_connectivity_fraction=0.1,
        local_connectivity_scope="all",
    )
    record = model.record_from_pair(torch.zeros(4, 4), torch.ones(4, 4))

    assert model.layers[-1].source_count == 32 + 9
    assert torch.equal(record.layer_source[-1], torch.cat(record.hidden))
    assert torch.equal(
        model.output_source_sign,
        torch.cat(model.hidden_output_sign),
    )


def test_output_skip_corrects_first_hidden_without_second_hidden_path() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_layer_count=2,
        hidden_widths=(2, 2),
        current_frame_input=True,
        output_from_all_hidden=True,
        inhibitory_fraction=0.0,
    )
    for layer in model.layers:
        layer.weight.fill_(0.5)
        layer.bias.zero_()
    output = model.layers[-1]
    output.weight.copy_(
        torch.where(
            output.target_index == 0,
            torch.full_like(output.weight, 0.8),
            torch.full_like(output.weight, 0.2),
        )
    )
    second_hidden_source = output.source_index >= model.hidden_widths[0]
    output.bias[second_hidden_source] = 100.0
    record = model.record_from_pair(torch.zeros(1, 1), torch.ones(1, 1))
    before = [layer.weight.clone() for layer in model.layers[:2]]

    model.correct(record, torch.ones(1, 1))

    assert torch.any(model.layers[0].weight != before[0])
    assert torch.equal(model.layers[1].weight, before[1])


def test_cartesian_layers_reject_hidden_only_locality() -> None:
    with pytest.raises(
        ValueError,
        match="Cartesian hidden layers require locality on all layers",
    ):
        DeepMovingDotPredictor(
            grid_size=4,
            hidden_layer_count=2,
            hidden_spatial_sides=(4, 4),
            local_connectivity_fraction=0.2,
            local_connectivity_scope="hidden",
        )


def test_neuron_ais_gain_changes_additively_with_activity() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
        current_frame_input=True,
        ais_activity_homeostasis=True,
        sliding_threshold_gain=0.1,
    )
    model.sliding_activity_threshold[0].fill_(1.0)
    model.recent_squared_activity[0].copy_(torch.tensor([4.0, 4.0, 0.25, 0.25]))
    model.recent_activity_gain = 0.0
    record = model.record_from_pair(torch.ones(1, 1), torch.ones(1, 1))
    record = replace(
        record,
        layer_target=tuple(torch.ones_like(target) for target in record.layer_target),
    )

    model._update_bcm_activity(record)

    bias_gain = model.neuron_bias_proportional_gain[0]
    assert torch.all(bias_gain[:2] < model.bias_proportional_gain)
    assert torch.all(bias_gain[2:] > model.bias_proportional_gain)


def test_fast_and_slow_activity_emas_observe_same_output() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        ais_activity_homeostasis=True,
        inhibitory_fraction=0.0,
    )
    for layer in model.layers:
        layer.weight.fill_(1.0)
        layer.bias.zero_()
    model.recent_activity_gain = 0.2
    model.sliding_threshold_gain = 0.1
    for recent, slow in zip(
        model.recent_squared_activity,
        model.sliding_activity_threshold,
    ):
        recent.zero_()
        slow.zero_()

    record = model.record_from_pair(torch.ones(1, 1), torch.ones(1, 1))
    squared_outputs = [target.square() for target in record.layer_target]
    model._update_bcm_activity(record)

    for recent, slow, squared_output in zip(
        model.recent_squared_activity,
        model.sliding_activity_threshold,
        squared_outputs,
    ):
        assert torch.allclose(recent, 0.2 * squared_output)
        assert torch.allclose(slow, 0.1 * squared_output)


def test_ais_gain_moves_threshold_without_changing_dendritic_gains() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        ais_activity_homeostasis=True,
        bias_proportional_gain=0.1,
        bias_integral_gain=0.0,
        weight_learning_rate=0.2,
        inhibitory_fraction=0.0,
    )
    model.recent_squared_activity[0].fill_(4.0)
    model.sliding_activity_threshold[0].fill_(1.0)
    layer = model.layers[0]
    layer.weight.fill_(1.0)
    layer.bias.zero_()
    model.neuron_bias_proportional_gain[0].fill_(0.05)

    requested = model._update_layer(
        0,
        torch.ones(layer.source_count),
        -torch.ones(layer.target_count),
        torch.ones(layer.edge_count, dtype=torch.bool),
    )

    assert torch.allclose(model.ais_threshold[0], torch.full((2,), 0.05))
    # Eq. 3.1 conductance sensitivity sigma = (E_E - u)/(g_L + g_sum) = (2 - 1)/(1 + 1) = 0.5
    assert torch.allclose(layer.bias, torch.full((2,), 0.05))
    assert torch.allclose(requested, torch.full((2,), -0.1))


def test_correction_persistence_adjusts_dendritic_gains_additively() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        current_frame_input=True,
        bias_proportional_gain=0.1,
        weight_learning_rate=0.2,
        correction_gain_adaptation_rate=0.1,
        inhibitory_fraction=0.0,
    )
    model.bias_controllers[0].integral.copy_(torch.tensor([1.0, 1.0]))

    model._update_correction_gains(0, torch.tensor([1.0, -1.0]))

    assert torch.allclose(
        model.neuron_dendritic_bias_gain[0],
        torch.tensor([0.11, 0.09]),
    )
    assert torch.allclose(
        model.neuron_dendritic_weight_gain[0],
        torch.tensor([0.22, 0.18]),
    )


def test_old_bcm_checkpoint_state_names_are_migrated() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
    )
    old_recent = [state.fill_(2.0) for state in model.recent_squared_activity]
    old_threshold = [state.fill_(3.0) for state in model.sliding_activity_threshold]
    model.weight_activity_ema = old_recent
    model.weight_activity_target = old_threshold
    del model.recent_squared_activity
    del model.sliding_activity_threshold
    del model.neuron_bias_proportional_gain
    model.neuron_weight_proportional_gain = [
        torch.ones(layer.target_count) for layer in model.layers
    ]

    model._ensure_bcm_state()

    assert all(torch.all(state == 2.0) for state in model.recent_squared_activity)
    assert all(torch.all(state == 3.0) for state in model.sliding_activity_threshold)
    assert all(
        torch.all(gain == model.bias_proportional_gain)
        for gain in model.neuron_bias_proportional_gain
    )
    assert not hasattr(model, "neuron_weight_proportional_gain")
    assert not hasattr(model, "weight_activity_ema")
    assert not hasattr(model, "weight_activity_target")


def test_hidden_layers_accept_variable_widths() -> None:
    widths = (16, 24, 32, 20)
    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_size=32,
        hidden_layer_count=len(widths),
        hidden_widths=widths,
    )

    assert model.hidden_widths == widths
    assert [layer.source_count for layer in model.layers] == [12, 16, 24, 32, 20]
    assert [layer.target_count for layer in model.layers] == [16, 24, 32, 20, 8]


def test_hidden_depth_is_configurable_and_layers_share_initial_ranges() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=3,
    )

    assert model.hidden_layer_count == 3
    assert len(model.layers) == 4
    assert model.input_size == model.pixel_count
    assert model.first_raw_size == 48
    assert model.layers[0].source_count == 84
    assert model.layers[0].target_count == 96
    assert model.layers[1].source_count == 96
    for idx, layer in enumerate(model.layers[:-1]):
        exc = model._edge_sign(idx) > 0
        assert torch.all((layer.weight >= 0.08) & (layer.weight <= 0.20))
        assert torch.all((layer.bias[exc] >= 0.005) & (layer.bias[exc] <= 0.02))
        if torch.any(~exc):
            assert torch.all(layer.bias[~exc] == 0.0)


def test_sampled_inhibitory_balance_reduces_deep_layer_activity() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=3,
        inhibitory_fraction=0.10,
        local_connectivity_fraction=0.20,
    )
    generator = torch.Generator().manual_seed(41)
    pairs = [
        (torch.rand(6, 6, generator=generator), torch.rand(6, 6, generator=generator))
        for _ in range(64)
    ]
    model.normalize_initial_active_fan_in(pairs, target_activity=0.10)
    activity_before = (
        torch.stack(
            [
                model.record_from_pair(previous, current).hidden[1] > 0
                for previous, current in pairs
            ]
        )
        .float()
        .mean()
    )

    scales = model.normalize_initial_inhibitory_balance(pairs)
    activity_after = (
        torch.stack(
            [
                model.record_from_pair(previous, current).hidden[1] > 0
                for previous, current in pairs
            ]
        )
        .float()
        .mean()
    )

    assert len(scales) == model.hidden_layer_count
    assert scales[1] > 1.0
    assert activity_after < activity_before
    assert all(
        torch.equal(recent, historical)
        for recent, historical in zip(
            model.recent_squared_activity,
            model.sliding_activity_threshold,
        )
    )


def test_optional_fan_in_scaling_preserves_gates_and_scales_deep_contributions() -> (
    None
):
    arguments = {
        "hidden_size": 200,
        "hidden_layer_count": 2,
        "local_connectivity_fraction": 0.5,
        "local_connectivity_scope": "all",
        "current_frame_input": True,
    }
    control = DeepMovingDotPredictor(**arguments)
    scaled = DeepMovingDotPredictor(**arguments)
    generator = torch.Generator().manual_seed(17)
    pairs = [
        (
            torch.rand(6, 6, generator=generator),
            torch.rand(6, 6, generator=generator),
        )
        for _ in range(128)
    ]
    control.calibrate_biases(pairs, target_activity=0.5)
    hidden_layer_index = 1
    hidden = control.layers[hidden_layer_index]
    source_samples = torch.stack(
        [
            control._recorded_source(
                control.record_from_pair(previous, current),
                hidden_layer_index,
            )
            for previous, current in pairs
        ]
    )
    active_probability = (
        (source_samples[:, hidden.source_index] * hidden.weight > hidden.bias)
        .to(hidden.weight.dtype)
        .mean(dim=0)
    )
    active_fan_in = torch.zeros(hidden.target_count)
    active_fan_in.scatter_add_(
        0,
        hidden.target_index,
        active_probability,
    )
    edge_scale = active_fan_in.clamp_min(1.0).reciprocal()[hidden.target_index]

    measured = scaled.normalize_initial_active_fan_in(
        pairs,
        target_activity=0.5,
    )

    assert measured[hidden_layer_index] == active_fan_in.mean().item()
    assert torch.allclose(scaled.layers[0].weight, control.layers[0].weight)
    assert torch.allclose(
        scaled.layers[hidden_layer_index].weight,
        hidden.weight * edge_scale,
    )
    assert torch.allclose(
        scaled.layers[hidden_layer_index].bias,
        hidden.bias * edge_scale,
    )


def test_fan_in_scaling_does_not_scale_weight_updates() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=200,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
    )
    layer_index = 1
    layer = model.layers[layer_index]
    source = torch.ones(layer.source_count)
    correction = torch.full((layer.target_count,), -0.01)
    active = torch.ones(layer.edge_count, dtype=torch.bool)
    weight_before = layer.weight.clone()
    bias_before = layer.bias.clone()

    effective_sign = model._effective_edge_sign(layer_index, source)

    model._update_layer(layer_index, source, correction, active)

    update = model.weight_learning_rate * effective_sign * (-0.01)
    expected_weight = weight_before * torch.exp(
        update / weight_before.clamp_min(model.minimum_weight)
    )
    assert torch.allclose(layer.weight, expected_weight)
    assert torch.allclose(
        layer.bias - bias_before,
        0.01
        * effective_sign
        * (model.bias_proportional_gain + model.bias_integral_gain),
    )


def test_weight_updates_preserve_nonnegative_fixed_sign_magnitudes() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        weight_learning_rate=1.0,
    )
    layer = model.layers[0]
    layer.weight.fill_(1e-4)

    model._update_layer(
        0,
        torch.ones(layer.source_count),
        -torch.ones(layer.target_count),
        torch.ones(layer.edge_count, dtype=torch.bool),
    )

    assert torch.all(layer.weight >= 0)


def test_only_first_hidden_layer_has_temporal_residual_state() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
    )
    previous = frame_from_state(DotState(2, 2, 1, 0), grid_size=6)
    current = frame_from_state(DotState(3, 2, 1, 0), grid_size=6)

    model.prime_state(previous)
    previous_raw = model.previous_first_raw.clone()
    record = model.forward(current)
    first_source = torch.cat([current.flatten(), previous_raw])
    expected_first, _, first_contribution = model._forward_layer(0, first_source)
    expected_raw = model._sensory_first_raw(first_source, first_contribution)
    expected_second, _, _ = model._forward_layer(1, expected_first)

    assert torch.allclose(record.hidden[0], expected_first)
    assert torch.allclose(record.hidden[1], expected_second)
    assert torch.allclose(model.previous_first_raw, expected_raw)


def test_pixel_residual_input_interleaves_positive_and_negative_changes() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        pixel_residual_input=True,
    )
    model.prime_state(torch.tensor([[0.25]]))

    positive = model.forward(torch.tensor([[0.75]]))
    negative = model.forward(torch.tensor([[0.50]]))

    assert model.input_size == 2
    assert model.first_raw_size == 4
    assert torch.equal(positive.current_input, torch.tensor([0.5, 0.0]))
    assert torch.equal(negative.current_input, torch.tensor([0.0, 0.25]))
    assert torch.equal(positive.hidden[0], positive.raw_hidden[0])


def test_current_frame_input_keeps_only_output_residual_signed() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        current_frame_input=True,
    )
    model.prime_state(torch.tensor([[0.25]]))

    record = model.forward(torch.tensor([[0.75]]))

    assert model.input_size == 1
    assert model.first_raw_size == 4
    assert torch.equal(record.current_input, torch.tensor([0.75]))
    assert torch.equal(record.hidden[0], record.raw_hidden[0])
    assert record.output.shape == (2,)


def test_bias_calibration_sets_thresholds_from_source_quantiles() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        pixel_residual_input=True,
    )
    pairs = [
        (torch.tensor([[0.0]]), torch.tensor([[value]]))
        for value in (0.1, 0.2, 0.3, 0.4)
    ]

    model.calibrate_biases(pairs, target_activity=0.5)

    first = model.layers[0]
    threshold = first.bias / first.weight
    assert torch.allclose(
        threshold[first.source_index == 0],
        torch.tensor([0.25, 0.25]),
    )
    assert torch.equal(
        threshold[first.source_index == 1],
        torch.zeros(2),
    )


def test_plasticity_replay_recovers_pre_learning_rate_signal() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=2,
    )
    desired_source = model._source_request_from_plasticity(
        1,
        torch.tensor([2.0, 4.0]),
        torch.tensor([0.03, -0.04, 0.01, -0.08]),
    )

    assert torch.allclose(desired_source, torch.tensor([2.2, 3.7]))


def test_correction_updates_every_layer_without_autograd() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
    )
    generator = torch.Generator().manual_seed(31)
    before = [layer.weight.clone() for layer in model.layers]

    for _ in range(100):
        previous, current, next_frame = sample_transition(generator, 6)
        model.correct(
            model.record_from_pair(previous, current),
            next_frame - current,
        )

    for layer, old_weight in zip(model.layers, before):
        assert torch.any(layer.weight != old_weight)
        assert layer.weight.grad is None
        assert not layer.weight.requires_grad


def test_frozen_hidden_control_updates_only_output_layer() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
        update_hidden=False,
    )
    generator = torch.Generator().manual_seed(41)
    before = [layer.weight.clone() for layer in model.layers]

    for _ in range(10):
        previous, current, next_frame = sample_transition(generator, 6)
        model.correct(
            model.record_from_pair(previous, current),
            next_frame - current,
        )

    assert torch.equal(model.layers[0].weight, before[0])
    assert torch.equal(model.layers[1].weight, before[1])
    assert torch.any(model.layers[2].weight != before[2])


def test_inactivity_pruning_physically_filters_edges_and_state() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    model.activity_observations = 10
    for counts in model.activity_counts:
        counts.zero_()
        counts[0] = 10

    pruned = model.prune_inactive(minimum_activity_rate=0.1)

    assert pruned == 6
    assert [layer.edge_count for layer in model.layers] == [1, 1]
    assert [state.integral.numel() for state in model.bias_controllers] == [1, 1]
    assert [state.numel() for state in model.recent_squared_activity] == [2, 2]
    assert [state.numel() for state in model.sliding_activity_threshold] == [2, 2]


def test_pruning_removes_active_edges_with_negligible_weight() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    model.activity_observations = 10
    for layer, counts in zip(model.layers, model.activity_counts):
        counts.fill_(10)
        layer.weight[0] = 1e-6

    pruned = model.prune_inactive(
        minimum_activity_rate=0.1,
        minimum_weight=1e-4,
    )

    assert pruned == 2
    assert [layer.edge_count for layer in model.layers] == [3, 3]


def test_cumulative_activity_pruning_keeps_survivor_history() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    model.activity_observations = 10
    for counts in model.activity_counts:
        counts.copy_(torch.arange(1, counts.numel() + 1))

    model.prune_inactive(
        minimum_activity_rate=0.2,
        minimum_weight=0.0,
        reset_activity=False,
    )

    assert model.activity_observations == 10
    assert all(torch.all(counts >= 2) for counts in model.activity_counts)


def test_conditional_pruning_waits_for_source_opportunities() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    model.activity_observations = 10
    for activity, opportunities in zip(
        model.activity_counts,
        model.source_opportunity_counts,
    ):
        activity.zero_()
        opportunities.fill_(1)
        opportunities[0] = 10

    pruned = model.prune_inactive(
        minimum_activity_rate=0.2,
        minimum_weight=0.0,
        conditional_on_source=True,
        minimum_source_opportunities=5,
    )

    assert pruned == 2
    assert [layer.edge_count for layer in model.layers] == [3, 3]


def test_old_checkpoint_adds_source_opportunity_counters() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    del model.source_opportunity_counts

    model._ensure_pruning_state()

    assert [counts.numel() for counts in model.source_opportunity_counts] == [4, 4]
    assert all(
        torch.count_nonzero(counts) == 0 for counts in model.source_opportunity_counts
    )


def test_weight_diagnostics_compare_survivors_with_initial_values() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
    )
    model.layers[1].weight[0] += 0.1
    model.layers[1].weight[1] -= 0.01

    diagnostics = model.layer_weight_diagnostics()[1]

    assert diagnostics.connections == 4
    assert diagnostics.increased_fraction == 0.25
    assert diagnostics.decreased_fraction == 0.25
    assert diagnostics.mean_absolute_change > 0
    assert diagnostics.mean_absolute_bias_change == 0


def test_inhibitory_neuron_sign_applies_to_every_outgoing_edge() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=2,
        inhibitory_fraction=0.5,
    )
    layer = model.layers[1]
    layer.weight.fill_(1.0)
    layer.bias.zero_()
    source = torch.ones(4)

    target, active, contribution = model._forward_layer(1, source)
    source_sign = model.hidden_output_sign[0]

    assert torch.count_nonzero(source_sign == -1) == 2
    assert torch.all(model._edge_sign(1) == source_sign[layer.source_index])
    assert torch.all(active)
    assert torch.all(contribution == 1)
    assert torch.all(target == 0)


def test_inhibitory_edges_reverse_local_weight_and_bias_updates() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=2,
        inhibitory_fraction=0.5,
        bias_proportional_gain=0.1,
        bias_integral_gain=0.0,
    )
    layer = model.layers[1]
    layer.weight.fill_(0.5)
    layer.bias.fill_(0.1)
    old_weight = layer.weight.clone()
    old_bias = layer.bias.clone()
    source = torch.ones(layer.source_count)
    edge_sign = model._edge_sign(1)

    model._update_layer(
        1,
        source,
        torch.ones(layer.target_count),
        torch.ones(layer.edge_count, dtype=torch.bool),
    )

    assert torch.all(layer.weight[edge_sign > 0] > old_weight[edge_sign > 0])
    assert torch.all(layer.weight[edge_sign < 0] < old_weight[edge_sign < 0])
    assert torch.all(layer.bias[edge_sign > 0] < old_bias[edge_sign > 0])
    assert torch.all(layer.bias[edge_sign < 0] == 0.0)


def test_connectivity_summary_tracks_inhibitory_layers() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=2,
        inhibitory_fraction=0.1,
    )

    summaries = model.neuron_class_connectivity()

    assert len(summaries) == 2
    assert summaries[0].inhibitory_neurons == 5
    assert summaries[1].inhibitory_neurons == 10
    assert summaries[0].inhibitory_mean_fan_in == 74
    assert summaries[0].inhibitory_mean_fan_out == 192
    assert summaries[1].inhibitory_mean_fan_in == 96
    assert summaries[1].inhibitory_mean_fan_out == 72


def test_gaussian_local_topology_has_fixed_sparse_edge_budget() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=2,
        local_connectivity_fraction=0.1,
        local_connectivity_scope="all",
    )

    assert [layer.edge_count for layer in model.layers] == [456, 960, 768]
    first_fan_out = torch.bincount(
        model.layers[0].source_index,
        minlength=model.layers[0].source_count,
    )
    assert torch.all(first_fan_out[: model.input_size] == 10)
    assert torch.all(first_fan_out[model.input_size :] == 2)
    for layer, expected_fan_out in zip(model.layers[1:], [10, 8]):
        fan_out = torch.bincount(
            layer.source_index,
            minlength=layer.source_count,
        )
        assert torch.all(fan_out == expected_fan_out)

    output = model.layers[-1]
    for source in range(output.source_count):
        targets = output.target_index[output.source_index == source]
        assert torch.count_nonzero(targets % 2 == 0) == 4
        assert torch.count_nonzero(targets % 2 == 1) == 4


def test_cartesian_local_topology_has_fixed_sparse_edge_budget() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=2,
        hidden_spatial_sides=(4, 5),
        local_connectivity_fraction=0.2,
        local_connectivity_sigma=0.1,
        local_connectivity_scope="all",
    )

    assert [layer.edge_count for layer in model.layers] == [160, 160, 175]
    first_fan_out = torch.bincount(
        model.layers[0].source_index,
        minlength=model.layers[0].source_count,
    )
    assert torch.all(first_fan_out[: model.input_size] == 8)
    assert torch.all(first_fan_out[model.input_size :] == 2)
    for layer, expected_fan_out in zip(model.layers[1:], [5, 7]):
        fan_out = torch.bincount(
            layer.source_index,
            minlength=layer.source_count,
        )
        assert torch.all(fan_out == expected_fan_out)


def test_output_connectivity_can_grow_without_densifying_hidden_layers() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=2,
        hidden_spatial_sides=(4, 5),
        local_connectivity_fraction=0.2,
        local_connectivity_sigma=0.1,
        local_connectivity_scope="all",
        output_connectivity_fraction=0.5,
    )

    assert [layer.edge_count for layer in model.layers] == [160, 160, 400]


def test_cartesian_coordinates_keep_channels_at_same_location() -> None:
    coordinates = DeepMovingDotPredictor._grid_coordinates(2, 3, 2)

    assert coordinates.shape == (12, 2)
    assert torch.equal(coordinates[0], coordinates[1])
    assert torch.equal(coordinates[2], coordinates[3])
    assert not torch.equal(coordinates[1], coordinates[2])


def test_cartesian_locality_selects_same_pixel_at_narrow_sigma() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=1,
        hidden_spatial_sides=(4,),
        local_connectivity_fraction=1 / 16,
        local_connectivity_sigma=1e-3,
        local_connectivity_scope="all",
    )
    first = model.layers[0]

    for source in range(model.input_size):
        targets = first.target_index[first.source_index == source]
        assert targets.tolist() == [2 * source, 2 * source + 1]
    for column in range(model.first_raw_size):
        feedback_source = model.input_size + column
        targets = first.target_index[first.source_index == feedback_source]
        assert targets.tolist() == [2 * column, 2 * column + 1]


def test_gaussian_local_topology_is_seeded_but_not_fixed() -> None:
    first = DeepMovingDotPredictor(
        seed=7,
        local_connectivity_fraction=0.1,
    )
    same = DeepMovingDotPredictor(
        seed=7,
        local_connectivity_fraction=0.1,
    )
    different = DeepMovingDotPredictor(
        seed=8,
        local_connectivity_fraction=0.1,
    )

    for first_layer, same_layer in zip(first.layers, same.layers):
        assert torch.equal(first_layer.source_index, same_layer.source_index)
        assert torch.equal(first_layer.target_index, same_layer.target_index)
    assert any(
        not torch.equal(first_layer.target_index, different_layer.target_index)
        for first_layer, different_layer in zip(first.layers, different.layers)
    )


def test_hidden_only_locality_keeps_input_and_output_dense() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=2,
        local_connectivity_fraction=0.5,
        local_connectivity_sigma=0.1,
        local_connectivity_scope="hidden",
    )

    assert [layer.edge_count for layer in model.layers] == [
        37 * 96,
        96 * 48,
        96 * 72,
    ]


def test_deep_model_corrects_without_autograd() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        local_connectivity_fraction=0.2,
    )
    previous = frame_from_state(DotState(2, 2, 1, 0), grid_size=6)
    current = frame_from_state(DotState(3, 2, 1, 0), grid_size=6)
    following = frame_from_state(DotState(4, 2, 1, 0), grid_size=6)
    for layer in model.layers:
        layer.bias.zero_()
    model.prime_state(previous)
    record = model.forward(current)
    old_biases = [layer.bias.clone() for layer in model.layers]

    model.correct(record, following - current)

    assert all(
        torch.count_nonzero(layer.bias != old_bias).item() > 0
        for layer, old_bias in zip(model.layers[1:], old_biases[1:])
    )
    assert all(layer.bias.grad is None for layer in model.layers)


def test_inhibitory_feedback_first_hidden_computes_opponent_transients() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
    )
    first = model.layers[0]
    first.weight.fill_(1.0)
    first.bias.zero_()

    assert first.source_count == 2
    assert first.target_count == 2
    edge_sign = model._edge_sign(0)
    for edge_index in range(first.edge_count):
        source = int(first.source_index[edge_index].item())
        target = int(first.target_index[edge_index].item())
        expected_sign = 1.0 if (source >= 1) == (target % 2 == 1) else -1.0
        assert float(edge_sign[edge_index].item()) == expected_sign

    model.prime_state(torch.tensor([[0.25]]))
    assert torch.allclose(model.previous_first_raw, torch.tensor([0.25]))

    rising = model.forward(torch.tensor([[0.75]]))
    assert torch.allclose(rising.hidden[0], torch.tensor([0.50, 0.0]))
    assert torch.allclose(model.previous_first_raw, torch.tensor([0.75]))

    steady = model.forward(torch.tensor([[0.75]]))
    assert torch.allclose(steady.hidden[0], torch.tensor([0.0, 0.0]))
    assert torch.allclose(model.previous_first_raw, torch.tensor([0.75]))

    falling = model.forward(torch.tensor([[0.20]]))
    expected_off = (0.75 * 2.0 - 0.20 * 2.0) / (1.0 + 0.75 + 0.20)
    assert torch.allclose(falling.hidden[0], torch.tensor([0.0, expected_off]))


def test_inhibitory_feedback_scene_calibration_balances_drives() -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_layer_count=2,
        hidden_spatial_sides=(4, 4),
        local_connectivity_fraction=0.25,
        local_connectivity_sigma=0.2,
        local_connectivity_scope="all",
    )
    generator = torch.Generator().manual_seed(19)
    scenes = [
        torch.stack(sample_trajectory(generator, model.grid_size, 6), dim=0)
        for _ in range(12)
    ]

    fan_in = model.normalize_initial_active_fan_in(scenes, target_activity=0.10)
    scales = model.normalize_initial_inhibitory_balance(scenes)

    assert len(fan_in) == 3
    assert all(value > 0 for value in fan_in)
    assert len(scales) == 2
    assert scales[0] > 1.0
    assert torch.all(torch.isfinite(model.layers[0].bias))
    assert torch.all(model.layers[0].weight <= model.maximum_weight)


def test_layer_calibrate_biases_object_oriented() -> None:
    from experiments.common.sparse_connections import (
        OpponentFeedbackLayer,
        SparseConnectionLayer,
    )

    generator = torch.Generator().manual_seed(42)
    sparse_layer = SparseConnectionLayer(
        source_count=4,
        target_count=2,
        generator=generator,
        bias_low=0.0,
        bias_high=0.0,
    )
    samples = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 4.0, 6.0, 8.0],
        ]
    )
    returned_samples, threshold = sparse_layer.calibrate_biases(
        lambda: samples, quantile=0.5
    )
    assert torch.equal(returned_samples, samples)
    assert torch.allclose(threshold, torch.tensor([1.5, 3.0, 4.5, 6.0]))
    expected_bias = sparse_layer.weight * threshold[sparse_layer.source_index]
    assert torch.allclose(sparse_layer.bias, expected_bias)

    feedback_layer = OpponentFeedbackLayer(
        sensory_source_count=2,
        column_count=2,
        generator=generator,
    )
    sensory_samples = torch.tensor([[0.2, 0.4], [0.6, 0.8]])
    feedback_samples = torch.tensor([[0.1, 0.3], [0.5, 0.7]])
    call_count = 0

    def sample_feedback_sources() -> torch.Tensor:
        nonlocal call_count
        call_count += 1
        return torch.cat([sensory_samples, feedback_samples], dim=1)

    all_samples, full_threshold = feedback_layer.calibrate_biases(
        sample_feedback_sources, quantile=0.5
    )
    assert call_count == 2
    assert torch.allclose(full_threshold[:2], torch.tensor([0.4, 0.6]))
    assert torch.allclose(full_threshold[2:], torch.tensor([0.0, 0.0]))
    sensory_edges = feedback_layer.source_index < 2
    feedback_edges = feedback_layer.source_index >= 2
    assert torch.all(feedback_layer.bias[feedback_edges] == 0.0)
    assert torch.all(feedback_layer.bias[sensory_edges] > 0.0)


def test_model_calibrates_biases_polymorphically_at_higher_layers() -> None:
    from experiments.common.sparse_connections import OpponentFeedbackLayer

    model = DeepMovingDotPredictor(
        grid_size=2,
        hidden_layer_count=2,
        hidden_size=4,
        current_frame_input=True,
    )
    generator = torch.Generator().manual_seed(101)
    # Give layer 1 feedback capabilities polymorphically
    higher_feedback_layer = OpponentFeedbackLayer(
        sensory_source_count=model.hidden_widths[0],
        column_count=2,
        generator=generator,
    )
    model.layers[1] = higher_feedback_layer
    scenes = [
        torch.stack(sample_trajectory(generator, model.grid_size, 4), dim=0)
        for _ in range(6)
    ]
    median_thresholds = model.calibrate_biases(scenes, target_activity=0.2)
    assert len(median_thresholds) == len(model.layers)
    assert all(t >= 0.0 for t in median_thresholds)
    feedback_edges = (
        higher_feedback_layer.source_index >= higher_feedback_layer.sensory_source_count
    )
    assert torch.all(higher_feedback_layer.bias[feedback_edges] == 0.0)
    assert higher_feedback_layer._initial_feedback_scale > 0.0
