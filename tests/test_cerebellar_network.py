from __future__ import annotations

from pathlib import Path

import torch

from experiments.moving_dot.cerebellar_network import (
    CerebellarMovingDotPredictor,
    TwoInputComparatorLayer,
)
from experiments.moving_dot.shallow import sample_trajectory


def test_two_input_comparator_layer_computes_opponent_discrepancies() -> None:
    generator = torch.Generator().manual_seed(42)
    comparator = TwoInputComparatorLayer(stream_size=3, generator=generator)
    comparator.weight.fill_(1.0)
    comparator.bias.zero_()

    stream_a = torch.tensor([1.0, 0.5, 2.0])
    stream_b = torch.tensor([0.2, 0.8, 2.0])

    # Target pairs:
    # ON_k: a_k - b_k
    # OFF_k: b_k - a_k
    target, _ = comparator.forward(stream_a, stream_b)
    # k=0: 1.0 - 0.2 = 0.8 (ON=0.8, OFF=0.0)
    # k=1: 0.5 - 0.8 = -0.3 (ON=0.0, OFF=0.3)
    # k=2: 2.0 - 2.0 = 0.0 (ON=0.0, OFF=0.0)
    expected = torch.tensor([0.8, 0.0, 0.0, 0.3, 0.0, 0.0])
    assert torch.allclose(target, expected, atol=1e-5)


def test_cerebellar_network_forward_block_shapes() -> None:
    grid_size = 3
    model = CerebellarMovingDotPredictor(
        grid_size=grid_size,
        embedding_size=16,
        granule_size=32,
    )
    frame = torch.rand(grid_size, grid_size)
    model.prime_state(frame)
    next_frame = torch.rand(grid_size, grid_size)
    record = model.forward(next_frame)

    assert record.velocity_l0.shape == (2 * 9,)
    assert record.acceleration_l1.shape == (4 * 9,)
    assert record.feedback_lp.shape == (2 * 9,)
    assert record.comparator_lfb.shape == (2 * 9,)
    assert record.embedding_l2.shape == (16,)
    assert record.granule_lg.shape == (32,)
    assert record.purkinje_lp.shape == (2 * 9,)
    assert record.baseline_velocity_l0 is not None
    assert record.refinement_velocity_l0 is not None
    assert record.baseline_velocity_l0.shape == (2 * 9,)
    assert record.refinement_velocity_l0.shape == (2 * 9,)
    assert record.predicted_velocity_l0.shape == (2 * 9,)
    assert torch.allclose(
        record.predicted_velocity_l0,
        record.baseline_velocity_l0 + record.refinement_velocity_l0,
    )


def test_discrete_time_purkinje_feedback_delay() -> None:
    grid_size = 2
    model = CerebellarMovingDotPredictor(grid_size=grid_size)
    frame_0 = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    frame_1 = torch.tensor([[0.5, 0.2], [0.8, 0.4]])
    frame_2 = torch.tensor([[0.9, 0.1], [0.2, 0.6]])

    model.prime_state(frame_0)
    assert torch.equal(model.previous_lp, torch.zeros_like(model.previous_lp))

    record_1 = model.forward(frame_1)
    lp_1 = record_1.purkinje_lp.clone()
    assert torch.equal(model.previous_lp, lp_1)

    record_2 = model.forward(frame_2)
    # Feedback Lp at step 2 must have received lp_1 from step 1
    assert torch.allclose(record_2.feedback_lp, lp_1)
    assert torch.allclose(record_2.comparator_lfb, lp_1)


def test_self_supervised_correction_and_cerebellar_isolation() -> None:
    grid_size = 2
    model = CerebellarMovingDotPredictor(grid_size=grid_size)
    frame_0 = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    frame_1 = torch.tensor([[0.5, 0.2], [0.8, 0.4]])
    frame_2 = torch.tensor([[0.9, 0.1], [0.2, 0.6]])

    model.prime_state(frame_0)
    record_1 = model.forward(frame_1)
    record_2 = model.forward(frame_2)

    l0_weight_before = model.l0.weight.clone()
    l1_weight_before = model.l1.weight.clone()
    l2_weight_before = model.l2.weight.clone()
    lg_weight_before = model.lg.weight.clone()
    lg_pred_weight_before = model.lg_pred.weight.clone()
    lp_weight_before = model.lp.weight.clone()
    lout_weight_before = model.lout.weight.clone()
    l2_vel_head_weight_before = model.l2_vel_head.weight.clone()

    observed_next_velocity = record_2.velocity_l0
    loss = model.correct(
        record_1,
        observed_next_velocity,
        observed_next_embedding_l2=record_2.embedding_l2,
    )
    assert loss >= 0.0

    # Learned predictive connections update via error percolation; L0/L1 front-ends stay fixed:
    assert not torch.equal(model.lout.weight, lout_weight_before)
    assert not torch.equal(model.l2_vel_head.weight, l2_vel_head_weight_before)
    assert not torch.equal(model.lp.weight, lp_weight_before)
    assert not torch.equal(model.lg_pred.weight, lg_pred_weight_before)
    assert not torch.equal(model.lg.weight, lg_weight_before)
    assert not torch.equal(model.l2.weight, l2_weight_before)
    assert torch.equal(model.l1.weight, l1_weight_before)
    assert torch.equal(model.l0.weight, l0_weight_before)


def test_sequential_scene_calibration() -> None:
    grid_size = 3
    model = CerebellarMovingDotPredictor(
        grid_size=grid_size,
        embedding_size=8,
        granule_size=16,
    )
    generator = torch.Generator().manual_seed(99)
    scenes = [
        torch.stack(sample_trajectory(generator, grid_size, 5), dim=0) for _ in range(4)
    ]
    model.calibrate(scenes, quantile=0.8)

    for layer in model.layers:
        assert torch.all(torch.isfinite(layer.bias))
        assert torch.all(torch.isfinite(layer.weight))
        assert torch.all(layer.bias >= 0.0)

    assert torch.all(torch.isfinite(model.ais_threshold[2]))
    assert torch.all(model.ais_threshold[2] >= 0.0)
    assert torch.any(model.ais_threshold[2] > 0.0)

    model.prime_state(scenes[0][0])
    l2_acts = []
    for frame in scenes[0][1:]:
        rec = model.forward(frame)
        l2_acts.append(float((rec.embedding_l2 > 0).to(torch.float32).mean().item()))
    mean_l2_act = sum(l2_acts) / len(l2_acts)
    assert 0.0 < mean_l2_act <= 0.5


def test_cerebellar_network_sparse_connectivity_ratio() -> None:
    grid_size = 3
    model_dense = CerebellarMovingDotPredictor(
        grid_size=grid_size,
        embedding_size=16,
        granule_size=32,
        connectivity_ratio=1.0,
    )
    model_sparse = CerebellarMovingDotPredictor(
        grid_size=grid_size,
        embedding_size=16,
        granule_size=32,
        connectivity_ratio=0.3,
    )

    # Sparse granule layer should have strictly fewer edges than dense
    assert model_sparse.lg.edge_count < model_dense.lg.edge_count
    assert model_sparse.lg.edge_count > 0

    frame = torch.rand(grid_size, grid_size)
    model_sparse.prime_state(frame)
    next_frame = torch.rand(grid_size, grid_size)
    record = model_sparse.forward(next_frame)
    assert record.granule_lg.shape == (32,)
    assert record.predicted_velocity_l0.shape == (2 * 9,)


def test_cerebellar_sweep_trial_runner() -> None:
    from experiments.moving_dot.cerebellar_sweep import TrialConfig, run_trial

    config = TrialConfig(
        grid_size=2,
        embedding_size=8,
        granule_size=16,
        connectivity_ratio=0.5,
        bias_proportional_gain=1e-3,
        bias_integral_gain=1e-4,
        weight_learning_rate=0.05,
        calibration_scenes=4,
        calibration_frames=4,
    )
    summary, history = run_trial(
        config,
        observations=50,
        eval_interval=25,
        trajectory_length=6,
        verbose=False,
    )
    assert len(history) == 3  # step 0, 25, 50
    assert "final_gain_percent" in summary
    assert "peak_gain_percent" in summary
    assert summary["embedding_size"] == 8
    assert summary["granule_size"] == 16


def test_generate_prediction_gif(tmp_path: Path) -> None:
    from pathlib import Path

    from experiments.moving_dot.cerebellar_visualization import generate_prediction_gif

    grid_size = 2
    model = CerebellarMovingDotPredictor(
        grid_size=grid_size,
        embedding_side=2,
        granule_side=3,
    )
    generator = torch.Generator().manual_seed(42)
    trajectory = sample_trajectory(generator, grid_size, 4)

    gif_file = tmp_path / "test.gif"
    result_path = generate_prediction_gif(
        model,
        trajectory,
        gif_file,
        duration_ms=100,
    )
    assert result_path.exists()
    assert result_path.stat().st_size > 0


def test_purkinje_basket_cell_wta_respects_connectivity_radius() -> None:
    dense_model = CerebellarMovingDotPredictor(
        grid_size=3,
        embedding_side=4,
        granule_side=8,
        purkinje_side=4,
        connectivity_ratio=1.0,
    )
    assert dense_model.purkinje_basket_neighbor_mask is None

    sparse_model = CerebellarMovingDotPredictor(
        grid_size=5,
        embedding_side=4,
        granule_side=8,
        purkinje_side=8,
        connectivity_ratio=0.10,
    )
    assert sparse_model.purkinje_basket_neighbor_mask is not None

    # Place a local plateau around (1, 1) and a distant peak around (6, 6);
    # equal neighbors share drive symmetrically, weaker neighbors are shunted down,
    # and an isolated distant peak survives untouched.
    sheet = torch.zeros(8, 8)
    sheet[1, 1] = 0.8
    sheet[1, 2] = 0.8  # equal neighbor -> symmetric share
    sheet[2, 1] = 0.4  # weaker neighbor -> smoothly suppressed
    sheet[6, 6] = 0.9  # distant region -> survives untouched
    filtered = sparse_model._apply_purkinje_basket_wta(sheet.flatten()).view(8, 8)

    assert float(filtered[1, 1].item()) > 0.3
    assert float(filtered[1, 2].item()) > float(filtered[1, 1].item())
    assert float(filtered[2, 1].item()) < 0.25 * float(filtered[1, 1].item())
    assert torch.isclose(filtered[6, 6], torch.tensor(0.9))
