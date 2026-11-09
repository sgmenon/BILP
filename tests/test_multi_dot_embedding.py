from pathlib import Path

import torch

from experiments.common.checkpoints import (
    load_experiment_checkpoint,
    save_experiment_checkpoint,
)
from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.moving_dot.multi_dot_data import (
    MultiDotEmbeddingSpec,
    MultiDotSceneOptions,
    MultiDotState,
    advance_dot,
    frame_from_dots,
    sample_multi_dot_clip,
)
from experiments.moving_dot.multi_dot_embedding import (
    MaturationGate,
    PlateauDetector,
    calibration_scenes,
    hidden_samples,
    never_active_threshold,
)
from experiments.video.task_readout import LayerTapReadout


def test_mixed_boundary_rules_reflect_and_wrap() -> None:
    bouncing = MultiDotState(0, 0, -2, -1, 220, False)
    wrapping = MultiDotState(0, 0, -2, -1, 230, True)

    bounced = advance_dot(bouncing, 16)
    wrapped = advance_dot(wrapping, 16)

    assert (bounced.row, bounced.column) == (2, 1)
    assert (bounced.row_velocity, bounced.column_velocity) == (2, 1)
    assert (wrapped.row, wrapped.column) == (14, 15)
    assert (wrapped.row_velocity, wrapped.column_velocity) == (-2, -1)


def test_scene_has_variable_intensity_unique_speeds_and_both_rules() -> None:
    clip = sample_multi_dot_clip(
        torch.Generator().manual_seed(4),
        frame_count=8,
    )
    initial = clip.states[0]

    assert 2 <= len(initial) <= 6
    assert all(200 <= state.intensity <= 255 for state in initial)
    assert len({state.speed_squared for state in initial}) == len(initial)
    assert any(state.wraps for state in initial)
    assert any(not state.wraps for state in initial)
    for states in clip.states[1:]:
        assert [state.speed_squared for state in states] == [
            state.speed_squared for state in initial
        ]


def test_single_dot_control_uses_requested_fixed_scene_factors() -> None:
    clip = sample_multi_dot_clip(
        torch.Generator().manual_seed(4),
        frame_count=8,
        minimum_dots=1,
        maximum_dots=1,
        maximum_speed=1,
        options=MultiDotSceneOptions(
            fixed_intensity=True,
            boundary_mode="reflect",
            fixed_velocities=True,
            allow_overlaps=False,
        ),
    )

    assert all(len(states) == 1 for states in clip.states)
    assert clip.states[0][0].intensity == 255
    assert not clip.states[0][0].wraps
    assert (
        clip.states[0][0].row_velocity,
        clip.states[0][0].column_velocity,
    ) == (0, 1)


def test_two_dot_control_can_exclude_overlap() -> None:
    clip = sample_multi_dot_clip(
        torch.Generator().manual_seed(9),
        frame_count=12,
        minimum_dots=2,
        maximum_dots=2,
        maximum_speed=1,
        options=MultiDotSceneOptions(
            fixed_intensity=True,
            boundary_mode="reflect",
            fixed_velocities=True,
            allow_overlaps=False,
        ),
    )

    assert {
        (state.row_velocity, state.column_velocity) for state in clip.states[0]
    } == {(0, 1), (1, 0)}
    assert all(
        len({(state.row, state.column) for state in states}) == 2
        for states in clip.states
    )


def test_overlapping_dots_use_maximum_intensity() -> None:
    frame = frame_from_dots(
        (
            MultiDotState(2, 3, 1, 0, 200, False),
            MultiDotState(2, 3, 0, 1, 240, True),
        ),
        16,
    )

    assert frame.count_nonzero() == 1
    assert frame[2, 3] == 240 / 255


def test_dots_pass_through_each_other_without_changing_velocity() -> None:
    left = MultiDotState(2, 4, 0, 1, 220, False)
    right = MultiDotState(2, 6, 0, -1, 240, False)

    overlap = (advance_dot(left, 16), advance_dot(right, 16))
    separated = tuple(advance_dot(state, 16) for state in overlap)

    assert [(state.column, state.column_velocity) for state in overlap] == [
        (5, 1),
        (5, -1),
    ]
    assert [(state.column, state.column_velocity) for state in separated] == [
        (6, 1),
        (4, -1),
    ]


def test_embedding_contains_count_appearance_position_velocity_and_physics() -> None:
    spec = MultiDotEmbeddingSpec(max_dots=3, maximum_speed=3)
    states = (
        MultiDotState(1, 2, -2, 3, 255, False),
        MultiDotState(3, 4, 1, -1, 200, True),
    )

    values, valid = spec.target(states)

    assert values.shape == (spec.output_size,)
    assert values[0] == 2 / 3
    assert torch.allclose(
        values[1:11],
        torch.tensor([1.0, 1.0, 2 / 15, 1 / 15, 1.0, 0.0, 0.0, 2 / 3, 1.0, 0.0]),
    )
    assert torch.allclose(
        values[11:21],
        torch.tensor([1.0, 0.0, 4 / 15, 3 / 15, 0.0, 1 / 3, 1 / 3, 0.0, 0.0, 1.0]),
    )
    assert valid[21]
    assert not valid[22]


def test_embedding_assignment_is_permutation_invariant() -> None:
    spec = MultiDotEmbeddingSpec(max_dots=3, maximum_speed=3)
    first = MultiDotState(1, 2, -2, 3, 255, False)
    second = MultiDotState(3, 4, 1, -1, 200, True)
    prediction = torch.zeros(spec.output_size)
    prediction[1:11] = spec._object_tensor(second)
    prediction[11:21] = spec._object_tensor(first)

    forward, forward_valid = spec.target((first, second), prediction)
    reversed_target, reversed_valid = spec.target((second, first), prediction)

    assert torch.equal(forward, reversed_target)
    assert torch.equal(forward_valid, reversed_valid)


def test_maturation_requires_three_consecutive_competent_probes() -> None:
    gate = MaturationGate()

    assert not gate.update(0.90, 0.90)
    assert not gate.update(0.95, 0.95)
    assert gate.update(0.91, 0.92)

    interrupted = MaturationGate()
    assert not interrupted.update(0.95, 0.95)
    assert not interrupted.update(0.89, 0.99)
    assert not interrupted.update(0.99, 0.99)


def test_never_active_threshold_keeps_one_observed_activation() -> None:
    assert never_active_threshold(1_000) == 0.001


def test_plateau_requires_ten_probes_without_half_point_gain() -> None:
    detector = PlateauDetector()

    assert not detector.update(0.10, 0.20)
    for _ in range(9):
        assert not detector.update(0.103, 0.204)
    assert detector.update(0.103, 0.204)
    assert detector.plateaued(require_purkinje=True)

    improving = PlateauDetector()
    for index in range(20):
        assert not improving.update(index * 0.006, index * 0.006)


def test_granule_only_plateau_ignores_purkinje_improvement() -> None:
    detector = PlateauDetector()

    for index in range(11):
        detector.update(0.10, index * 0.006)

    assert detector.plateaued(require_purkinje=False)
    assert not detector.plateaued(require_purkinje=True)


def test_checkpoint_preserves_model_readout_and_temporal_state(
    tmp_path: Path,
) -> None:
    model = DeepMovingDotPredictor(
        grid_size=4,
        hidden_size=8,
        hidden_layer_count=2,
        seed=7,
    )
    readout = LayerTapReadout(
        2,
        8,
        tap_size=2,
        output_size=3,
        seed=8,
    )
    previous = torch.zeros(4, 4)
    current = previous.clone()
    current[1, 1] = 1.0
    model.prime_state(previous)
    record = model.forward(current)
    expected_prediction = record.predicted_delta.clone()
    expected_readout = readout.forward(record.hidden).output.clone()
    expected_temporal_state = model.previous_first_raw.clone()

    path = tmp_path / "experiment.pt"
    save_experiment_checkpoint(
        path,
        {
            "model": model,
            "readout": readout,
            "observation": 123,
        },
    )
    checkpoint = load_experiment_checkpoint(path)
    loaded_model = checkpoint["model"]
    loaded_readout = checkpoint["readout"]

    assert checkpoint["observation"] == 123
    assert torch.equal(loaded_model.previous_first_raw, expected_temporal_state)
    loaded_model.prime_state(previous)
    loaded_record = loaded_model.forward(current)
    assert torch.equal(loaded_record.predicted_delta, expected_prediction)
    assert torch.equal(
        loaded_readout.forward(loaded_record.hidden).output,
        expected_readout,
    )


def test_calibration_scenes_and_inhibitory_feedback_first_hidden_initialize_cleanly() -> (
    None
):
    spec = MultiDotEmbeddingSpec(max_dots=3, maximum_speed=2, grid_size=8)
    model = DeepMovingDotPredictor(
        grid_size=8,
        hidden_size=8,
        hidden_layer_count=2,
        hidden_spatial_sides=(8, 8),
        local_connectivity_fraction=0.1,
        local_connectivity_sigma=0.2,
        local_connectivity_scope="all",
        seed=5,
    )
    readout = LayerTapReadout(
        2,
        model.hidden_widths,
        hidden_spatial_shapes=model.hidden_spatial_shapes,
        tap_size=4,
        output_size=spec.output_size,
        temporal_output_indices=spec.velocity_indices,
        seed=15,
    )
    generator = torch.Generator().manual_seed(12)
    clips = [
        sample_multi_dot_clip(
            generator,
            frame_count=6,
            grid_size=8,
            minimum_dots=1,
            maximum_dots=3,
            maximum_speed=2,
        )
        for _ in range(6)
    ]
    scenes = calibration_scenes(clips, maximum_transitions=24)

    assert sum(scene.shape[0] - 1 for scene in scenes) == 24
    trunk_fan_in = model.normalize_initial_active_fan_in(
        scenes,
        target_activity=0.10,
    )
    inhibitory_scales = model.normalize_initial_inhibitory_balance(scenes)
    samples = hidden_samples(model, scenes, maximum_samples=16)
    task_fan_in = readout.normalize_initial_active_fan_in(
        samples,
        target_activity=0.10,
    )

    assert len(trunk_fan_in) == 3
    assert inhibitory_scales[0] > 1.0
    assert len(samples) == 16
    assert len(task_fan_in) == 3
    first_hidden = torch.stack([sample[0] for sample in samples])
    assert torch.count_nonzero(first_hidden[:, 0::2]) > 0
    assert torch.count_nonzero(first_hidden[:, 1::2]) > 0
