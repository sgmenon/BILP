import torch

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.physion_contact import (
    balanced_subset,
    calibration_frame_pairs,
    evaluate_contact,
    task_frame_indices,
)
from experiments.video.task_readout import LayerTapReadout


def _active_record() -> tuple[DeepMovingDotPredictor, object]:
    model = DeepMovingDotPredictor(
        grid_size=2,
        channels=3,
        hidden_size=8,
        hidden_layer_count=2,
        inhibitory_fraction=0.0,
        local_connectivity_fraction=0.5,
    )
    for layer in model.layers:
        layer.bias.zero_()
    previous = torch.zeros(2, 2, 3)
    current = torch.zeros_like(previous)
    current[0, 0] = torch.tensor([1.0, 0.5, 0.25])
    model.prime_state(previous)
    return model, model.forward(current)


def test_task_readout_has_one_tap_per_hidden_layer() -> None:
    model, record = _active_record()
    readout = LayerTapReadout(2, 8, tap_size=3, microcolumn_size=1)

    task_record = readout.forward(record.hidden)

    assert [value.shape for value in task_record.tap_output] == [
        torch.Size([3]),
        torch.Size([3]),
    ]
    assert task_record.combined.shape == (6,)
    assert task_record.output.shape == (2,)
    assert readout.present_connection_count() == 2 * 8 * 3 + 6 * 2


def test_task_readout_pools_variable_hidden_widths() -> None:
    readout = LayerTapReadout(
        3,
        (8, 16, 24),
        tap_size=2,
        microcolumn_size=4,
    )
    hidden = (torch.ones(8), torch.ones(16), torch.ones(24))

    record = readout.forward(hidden)

    assert [layer.source_count for layer in readout.tap_layers] == [2, 4, 6]
    assert [pooled.numel() for pooled in record.pooled_hidden] == [2, 4, 6]


def test_task_readout_pools_cartesian_tiles() -> None:
    readout = LayerTapReadout(
        1,
        (16,),
        tap_size=2,
        microcolumn_size=4,
        hidden_spatial_shapes=((4, 4, 1),),
    )
    hidden = (torch.arange(16, dtype=torch.float32),)

    record = readout.forward(hidden)

    assert readout.pooled_sizes == (4,)
    assert torch.equal(
        record.pooled_hidden[0],
        torch.tensor([5.0, 7.0, 13.0, 15.0]),
    )


def test_cartesian_pool_correction_broadcasts_within_tiles() -> None:
    readout = LayerTapReadout(
        1,
        (16,),
        tap_size=2,
        microcolumn_size=4,
        hidden_spatial_shapes=((4, 4, 1),),
    )
    source = torch.arange(1, 17, dtype=torch.float32)

    desired = readout._broadcast_pool_correction(
        source,
        torch.ones(4),
    ).reshape(4, 4)

    assert desired[1, 1] == source.reshape(4, 4)[1, 1] + 1
    assert desired[1, 3] == source.reshape(4, 4)[1, 3] + 1
    assert desired[3, 1] == source.reshape(4, 4)[3, 1] + 1
    assert desired[3, 3] == source.reshape(4, 4)[3, 3] + 1


def test_frozen_task_boundary_does_not_update_trunk() -> None:
    model, record = _active_record()
    readout = LayerTapReadout(2, 8, tap_size=3, microcolumn_size=1)
    for layer in readout.layers:
        layer.bias.zero_()
    old_trunk = [layer.weight.clone() for layer in model.layers]
    old_task = [layer.weight.clone() for layer in readout.layers]

    readout.correct_model(
        model,
        record,
        contact=True,
        update_trunk=False,
    )

    assert all(
        torch.equal(layer.weight, old) for layer, old in zip(model.layers, old_trunk)
    )
    assert any(
        not torch.equal(layer.weight, old)
        for layer, old in zip(readout.layers, old_task)
    )


def test_adapted_task_boundary_updates_predictive_hidden_path() -> None:
    model, record = _active_record()
    readout = LayerTapReadout(2, 8, tap_size=3, microcolumn_size=1)
    for layer in readout.layers:
        layer.bias.zero_()
    old_trunk = [layer.weight.clone() for layer in model.layers]

    readout.correct_model(
        model,
        record,
        contact=True,
        update_trunk=True,
    )

    assert any(
        not torch.equal(model.layers[index].weight, old_trunk[index])
        for index in model.hidden_layer_indices
    )
    assert torch.equal(
        model.layers[model.output_layer_index].weight,
        old_trunk[model.output_layer_index],
    )


def test_task_sampling_uses_evenly_spaced_clip_states() -> None:
    assert task_frame_indices(16, samples=4) == {1, 5, 10, 14}


def test_bias_calibration_pairs_cover_multiple_clips() -> None:
    clips = [
        (torch.arange(6).reshape(6, 1, 1).float(), contact) for contact in (False, True)
    ]

    pairs = calibration_frame_pairs(clips, maximum_pairs=4)

    assert len(pairs) == 4
    assert [(int(a.item()), int(b.item())) for a, b in pairs] == [
        (0, 1),
        (4, 5),
        (0, 1),
        (4, 5),
    ]


def test_progress_evaluation_is_balanced_and_preserves_temporal_state() -> None:
    model, _ = _active_record()
    readout = LayerTapReadout(2, 8, tap_size=3, microcolumn_size=1)
    clips = [
        (torch.rand(4, 2, 2, 3), contact) for contact in (True, True, False, False)
    ]
    selected = balanced_subset(clips, 2)
    saved_state = model.previous_first_raw.clone()
    saved_input_frame = model.previous_input_frame.clone()

    metrics = evaluate_contact(model, readout, selected, task_samples=2)

    assert metrics.examples == 2
    assert {contact for _, contact in selected} == {False, True}
    assert torch.equal(model.previous_first_raw, saved_state)
    assert torch.equal(model.previous_input_frame, saved_input_frame)


def test_balanced_subset_fills_an_odd_requested_count() -> None:
    clips = [
        (torch.rand(4, 2, 2, 3), contact) for contact in (True, True, False, False)
    ]

    selected = balanced_subset(clips, 3)

    assert len(selected) == 3
    assert sum(contact for _, contact in selected) == 2


def test_task_readout_learns_separable_hidden_states() -> None:
    readout = LayerTapReadout(
        1,
        8,
        tap_size=4,
        microcolumn_size=1,
        seed=3,
    )
    contact = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    no_contact = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])

    for step in range(2_000):
        hidden, label = (contact, True) if step % 2 == 0 else (no_contact, False)
        record = readout.forward((hidden,))
        readout.correct(record, (hidden,), contact=label, correction_gain=0.1)

    assert readout.forward((contact,)).output.argmax().item() == 0
    assert readout.forward((no_contact,)).output.argmax().item() == 1


def test_task_readout_corrects_masked_embedding_dimensions() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=3,
        output_size=5,
        microcolumn_size=1,
        seed=7,
    )
    for layer in readout.layers:
        layer.bias.zero_()
    hidden = (torch.ones(4),)
    before = readout.forward(hidden)
    old_output_weights = readout.output_layer.weight.clone()

    readout.correct_target(
        before,
        hidden,
        desired_output=torch.ones(5),
        output_valid=torch.tensor([True, False, True, False, True]),
        correction_gain=0.1,
    )

    changed_targets = readout.output_layer.target_index[
        readout.output_layer.weight != old_output_weights
    ]
    assert set(changed_targets.tolist()) <= {0, 2, 4}
    diagnostics = readout.correction_diagnostics()
    assert diagnostics.corrected_neuron_fraction[0] > 0


def test_microcolumn_maxima_feed_purkinje_taps() -> None:
    readout = LayerTapReadout(
        1,
        8,
        tap_size=2,
        microcolumn_size=4,
    )
    hidden = (torch.tensor([1.0, 3.0, 2.0, 0.0, 4.0, 1.0, 2.0, 3.0]),)

    record = readout.forward(hidden)

    assert torch.equal(record.pooled_hidden[0], torch.tensor([3.0, 4.0]))
    assert readout.tap_layers[0].source_count == 2


def test_pool_feedback_rewards_all_active_voices_proportionally() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=1,
        microcolumn_size=4,
    )
    source = torch.tensor([1.0, 2.0, 0.0, 1.0])

    desired = readout._broadcast_pool_correction(
        source,
        torch.tensor([0.8]),
    )

    assert torch.allclose(desired, torch.tensor([1.4, 2.8, 0.0, 1.4]))


def test_temporal_outputs_only_read_purkinje_differences() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=2,
        output_size=5,
        microcolumn_size=1,
        temporal_output_indices=(2, 3),
    )
    combined_size = readout.hidden_layer_count * readout.tap_size
    temporal_target = torch.zeros(readout.output_size, dtype=torch.bool)
    temporal_target[[2, 3]] = True
    edge_is_temporal = readout.output_layer.source_index >= combined_size

    assert readout.output_layer.source_count == 3 * combined_size
    assert torch.equal(
        edge_is_temporal,
        temporal_target[readout.output_layer.target_index],
    )


def test_temporal_readout_tracks_one_cycle_of_purkinje_output() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=2,
        output_size=5,
        microcolumn_size=1,
        temporal_output_indices=(2, 3),
    )
    for layer in readout.layers:
        layer.bias.zero_()
    hidden = (torch.ones(4),)

    first = readout.forward(hidden)
    second = readout.forward(hidden)

    assert torch.count_nonzero(first.temporal_combined) > 0
    assert torch.count_nonzero(second.temporal_combined) == 0


def test_temporal_output_correction_propagates_to_current_taps() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=2,
        output_size=5,
        microcolumn_size=1,
        temporal_output_indices=(2, 3),
    )
    for layer in readout.layers:
        layer.bias.zero_()
    hidden = (torch.tensor([1.0, 2.0, 3.0, 4.0]),)
    record = readout.forward(hidden)
    desired_output = record.output.clone()
    desired_output[2:4] += 1.0

    desired_hidden = readout.correct_target(
        record,
        hidden,
        desired_output=desired_output,
        output_valid=torch.tensor([False, False, True, True, False]),
        correction_gain=0.1,
    )

    assert not torch.equal(desired_hidden[0], hidden[0])


def test_legacy_readout_without_temporal_state_still_forwards() -> None:
    readout = LayerTapReadout(
        1,
        4,
        tap_size=2,
        output_size=3,
        microcolumn_size=1,
    )
    del readout.temporal_output_indices
    del readout.previous_combined
    del readout._integrals_advanced

    record = readout.forward((torch.ones(4),))

    assert torch.equal(record.output_source, record.combined)
    assert record.temporal_combined.numel() == 0
