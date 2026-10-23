import torch

from experiments.common.sparse_connections import SparseConnectionLayer
from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.moving_dot.shallow import (
    DotState,
    frame_from_state,
    sample_transition,
)


def test_hidden_depth_is_configurable_and_layers_share_initial_ranges() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=3,
        bottleneck_fraction=0.0,
    )

    assert model.hidden_layer_count == 3
    assert len(model.layers) == 4
    assert model.input_size == model.pixel_count
    assert model.first_raw_size == 48
    assert model.layers[0].target_count == 48
    assert model.layers[1].source_count == 96
    for layer in model.layers[:-1]:
        assert torch.all((layer.weight >= 0.08) & (layer.weight <= 0.20))
        assert torch.all((layer.bias >= 0.005) & (layer.bias <= 0.02))


def test_optional_fan_in_scaling_preserves_gates_and_scales_deep_contributions() -> None:
    arguments = {
        "hidden_size": 200,
        "hidden_layer_count": 2,
        "local_connectivity_fraction": 0.5,
        "local_connectivity_scope": "all",
        "bottleneck_fraction": None,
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
        source_samples[:, hidden.source_index] * hidden.weight > hidden.bias
    ).to(hidden.weight.dtype).mean(dim=0)
    active_fan_in = torch.zeros(hidden.target_count)
    active_fan_in.scatter_add_(
        0,
        hidden.target_index,
        active_probability,
    )
    edge_scale = active_fan_in.clamp_min(1.0).reciprocal()[
        hidden.target_index
    ]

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


def test_fan_in_scaling_does_not_scale_inverse_replay_updates() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=200,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        bottleneck_fraction=None,
    )
    layer_index = 1
    layer = model.layers[layer_index]
    source = torch.ones(layer.source_count)
    correction = torch.full((layer.target_count,), -0.01)
    active = torch.ones(layer.edge_count, dtype=torch.bool)
    weight_before = layer.weight.clone()
    bias_before = layer.bias.clone()

    model._update_layer(layer_index, source, correction, active)

    expected_weight_change = torch.full_like(
        layer.weight,
        -model.weight_learning_rate * 0.01,
    )
    assert torch.allclose(layer.weight - weight_before, expected_weight_change)
    assert torch.allclose(
        layer.bias - bias_before,
        torch.full_like(
            layer.bias,
            0.01
            * (model.bias_proportional_gain + model.bias_integral_gain),
        ),
    )


def test_only_first_hidden_layer_has_temporal_residual_state() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        bottleneck_fraction=0.0,
    )
    previous = frame_from_state(DotState(2, 2, 1, 0), grid_size=6)
    current = frame_from_state(DotState(3, 2, 1, 0), grid_size=6)

    model.prime_state(previous)
    previous_raw = model.previous_first_raw.clone()
    record = model.forward(current)
    current_raw, _ = model.layers[0].forward(current.flatten())
    change = current_raw - previous_raw
    expected_first = torch.stack(
        [torch.relu(change), torch.relu(-change)],
        dim=1,
    ).flatten()
    expected_second, _ = model.layers[1].forward(expected_first)

    assert torch.allclose(record.hidden[0], expected_first)
    assert torch.allclose(record.hidden[1], expected_second)
    assert torch.allclose(model.previous_first_raw, current_raw)


def test_pixel_residual_input_interleaves_positive_and_negative_changes() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=4,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        bottleneck_fraction=None,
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
        bottleneck_fraction=None,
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
        bottleneck_fraction=None,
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


def test_backward_allocates_target_and_inverts_active_edges() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
    )
    model.layers[0] = SparseConnectionLayer(
        2,
        1,
        generator=torch.Generator().manual_seed(2),
        weight_low=1.0,
        weight_high=1.0,
        bias_low=0.0,
        bias_high=0.0,
    )
    layer = model.layers[0]
    layer.weight = torch.tensor([1.0, 2.0])
    layer.bias = torch.tensor([0.5, 0.5])

    desired_source = model.backward(
        0,
        torch.tensor([5.0]),
        torch.tensor([1.0, 3.0]),
    )
    reconstructed, _ = layer.forward(desired_source)

    assert torch.allclose(
        desired_source,
        torch.tensor([1.75, 2.125]),
    )
    assert torch.allclose(reconstructed, torch.tensor([5.0]))


def test_backward_deactivates_low_gain_and_reallocates_target() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
    )
    model.layers[0] = SparseConnectionLayer(
        2,
        1,
        generator=torch.Generator().manual_seed(3),
        weight_low=1.0,
        weight_high=1.0,
        bias_low=0.0,
        bias_high=0.0,
    )
    layer = model.layers[0]
    layer.weight = torch.tensor([1e-6, 2.0])
    layer.bias = torch.tensor([0.5, 0.5])

    desired_source = model.backward(
        0,
        torch.tensor([5.0]),
        torch.tensor([1.0, 3.0]),
    )
    reconstructed, _ = layer.forward(desired_source)

    assert torch.equal(desired_source[:1], torch.tensor([0.0]))
    assert torch.allclose(desired_source[1:], torch.tensor([2.75]))
    assert layer.weight[0].item() == 0.0
    assert torch.allclose(reconstructed, torch.tensor([5.0]))


def test_backward_preserves_unconstrained_recorded_sources() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
    )
    recorded_source = torch.tensor([2.0, 3.0])

    desired_source = model.backward(
        0,
        torch.tensor([5.0]),
        torch.zeros(model.layers[0].edge_count),
        recorded_source,
    )

    assert torch.equal(desired_source, recorded_source)


def test_correction_updates_every_layer_without_autograd() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
        bottleneck_fraction=0.0,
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


def test_scene_homeostasis_retries_only_uncorrected_dormant_edges() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        inhibitory_fraction=0.0,
        bottleneck_fraction=None,
        current_frame_input=True,
    )
    first = model.layers[0]
    first.weight.fill_(1.0)
    first.bias.zero_()
    model._update_layer(
        0,
        torch.ones(1),
        torch.tensor([1.0, 0.0]),
        torch.ones(first.edge_count, dtype=torch.bool),
    )
    first.bias.fill_(2.0)
    output_bias = model.layers[-1].bias.clone()

    model.begin_scene()
    for _ in range(2):
        record = model.forward(torch.ones(1, 1))
        model.observe_scene_homeostasis(
            record,
            warmup_observations=2,
            bias_reduction=0.5,
        )

    assert torch.equal(first.bias, torch.tensor([2.0, 1.0]))
    assert torch.equal(model.layers[-1].bias, output_bias)

    record = model.forward(torch.ones(1, 1))
    model.observe_scene_homeostasis(
        record,
        warmup_observations=2,
        bias_reduction=0.5,
    )
    assert torch.equal(first.bias, torch.tensor([2.0, 1.0]))

    model.begin_scene()
    for _ in range(2):
        record = model.forward(torch.ones(1, 1))
        model.observe_scene_homeostasis(
            record,
            warmup_observations=2,
            bias_reduction=0.5,
        )
    assert torch.equal(first.bias, torch.tensor([2.0, 0.5]))


def test_one_hidden_layer_does_not_use_inverse_replay() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
    )
    generator = torch.Generator().manual_seed(37)
    previous, current, next_frame = sample_transition(generator, 6)

    def fail_if_called(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("one hidden layer must not replay an inverse")

    model.backward = fail_if_called  # type: ignore[method-assign]
    model.correct(
        model.record_from_pair(previous, current),
        next_frame - current,
    )


def test_bottleneck_path_uses_regular_inverse_replay() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        hidden_layer_count=1,
        local_connectivity_fraction=0.5,
        bottleneck_fraction=0.1,
    )
    generator = torch.Generator().manual_seed(37)
    previous, current, next_frame = sample_transition(generator, 6)
    replayed_layers: list[int] = []
    original_backward = model.backward

    def track_backward(
        layer_index: int,
        desired_target: torch.Tensor,
        recorded_contribution: torch.Tensor,
        recorded_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        replayed_layers.append(layer_index)
        return original_backward(
            layer_index,
            desired_target,
            recorded_contribution,
            recorded_source,
        )

    model.backward = track_backward  # type: ignore[method-assign]
    model.correct(
        model.record_from_pair(previous, current),
        next_frame - current,
    )

    assert replayed_layers == [
        model.bottleneck_layer_indices[0],
    ]


def test_frozen_hidden_control_updates_only_output_layer() -> None:
    model = DeepMovingDotPredictor(
        hidden_layer_count=2,
        update_hidden=False,
        bottleneck_fraction=0.0,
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
        bottleneck_fraction=0.0,
    )
    model.activity_observations = 10
    for counts in model.activity_counts:
        counts.zero_()
        counts[0] = 10

    pruned = model.prune_inactive(minimum_activity_rate=0.1)

    assert pruned == 3
    assert [layer.edge_count for layer in model.layers] == [1, 1]
    assert [state.integral.numel() for state in model.bias_controllers] == [1, 1]


def test_pruning_removes_active_edges_with_negligible_weight() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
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
    assert [layer.edge_count for layer in model.layers] == [0, 3]


def test_cumulative_activity_pruning_keeps_survivor_history() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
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


def test_weight_diagnostics_compare_survivors_with_initial_values() -> None:
    model = DeepMovingDotPredictor(
        grid_size=1,
        hidden_size=2,
        hidden_layer_count=1,
        bottleneck_fraction=0.0,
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
        bottleneck_fraction=0.0,
    )
    layer = model.layers[1]
    layer.weight.fill_(1.0)
    layer.bias.zero_()
    source = torch.ones(4)

    target, active, contribution = model._forward_layer(1, source)
    source_sign = model.hidden_output_sign[0]

    assert torch.count_nonzero(source_sign == -1) == 2
    assert torch.all(
        model._edge_sign(1)
        == source_sign[layer.source_index]
    )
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
        bottleneck_fraction=0.0,
    )
    layer = model.layers[1]
    layer.weight.fill_(1.0)
    layer.bias.fill_(0.5)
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
    assert torch.all(layer.bias[edge_sign < 0] > old_bias[edge_sign < 0])


def test_connectivity_summary_tracks_inhibitory_layers() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=2,
        inhibitory_fraction=0.1,
        bottleneck_fraction=0.0,
    )

    summaries = model.neuron_class_connectivity()

    assert len(summaries) == 2
    assert summaries[0].inhibitory_neurons == 5
    assert summaries[1].inhibitory_neurons == 10
    assert summaries[0].inhibitory_mean_fan_in == 36
    assert summaries[0].inhibitory_mean_fan_out == 192
    assert summaries[1].inhibitory_mean_fan_in == 96
    assert summaries[1].inhibitory_mean_fan_out == 72


def test_gaussian_local_topology_has_fixed_sparse_edge_budget() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=96,
        hidden_layer_count=2,
        local_connectivity_fraction=0.1,
        local_connectivity_scope="all",
        bottleneck_fraction=0.0,
    )

    assert [layer.edge_count for layer in model.layers] == [180, 960, 768]
    for layer, expected_fan_out in zip(model.layers, [5, 10, 8]):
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


def test_gaussian_local_topology_is_seeded_but_not_fixed() -> None:
    first = DeepMovingDotPredictor(
        seed=7,
        local_connectivity_fraction=0.1,
        bottleneck_fraction=0.0,
    )
    same = DeepMovingDotPredictor(
        seed=7,
        local_connectivity_fraction=0.1,
        bottleneck_fraction=0.0,
    )
    different = DeepMovingDotPredictor(
        seed=8,
        local_connectivity_fraction=0.1,
        bottleneck_fraction=0.0,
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
        bottleneck_fraction=0.0,
    )

    assert [layer.edge_count for layer in model.layers] == [
        36 * 48,
        96 * 48,
        96 * 72,
    ]


def test_bottleneck_model_shifts_learned_connections_to_pool_outputs() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        local_connectivity_fraction=0.5,
        local_connectivity_sigma=0.1,
        bottleneck_fraction=0.5,
    )

    assert model.bottleneck_size == 10
    assert model.hidden_layer_indices == [0, 2]
    assert model.bottleneck_layer_indices == [1, 3]
    assert [(layer.source_count, layer.target_count) for layer in model.layers] == [
        (36, 10),
        (20, 10),
        (10, 20),
        (20, 10),
        (10, 72),
    ]


def test_bottleneck_fraction_supplies_locality_defaults() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        bottleneck_fraction=0.1,
    )

    assert model.local_connectivity_fraction == 0.1
    assert model.local_connectivity_sigma == 0.1
    assert model.bottleneck_fraction == 0.1
    assert model.bottleneck_size == 2


def test_bottleneck_width_is_independent_of_local_fanout() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=100,
        hidden_layer_count=1,
        local_connectivity_fraction=0.2,
        bottleneck_fraction=0.1,
    )
    bottleneck_layer = model.layers[model.bottleneck_layer_indices[0]]
    fan_out = torch.bincount(
        bottleneck_layer.source_index,
        minlength=bottleneck_layer.source_count,
    )

    assert model.bottleneck_size == 10
    assert torch.all(fan_out == 2)


def test_bottleneck_features_can_have_fixed_inhibitory_outputs() -> None:
    model = DeepMovingDotPredictor(
        hidden_size=20,
        hidden_layer_count=2,
        inhibitory_fraction=0.2,
        local_connectivity_fraction=0.2,
        bottleneck_fraction=0.2,
    )

    assert [
        int(mask.sum().item()) for mask in model.hidden_inhibitory
    ] == [2, 1, 4, 1]
    for layer_index in range(1, model.output_layer_index + 1):
        layer = model.layers[layer_index]
        assert torch.equal(
            model._edge_sign(layer_index),
            model.hidden_output_sign[layer_index - 1][
                layer.source_index
            ],
        )
        assert torch.any(model._edge_sign(layer_index) < 0)


def test_bottleneck_model_corrects_without_autograd() -> None:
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
