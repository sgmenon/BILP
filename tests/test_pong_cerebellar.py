"""Unit and integration tests for 16x16 Pong, physics simulator, and collicular/cerebellar control."""

from __future__ import annotations

import torch

from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong, build_v1_line_mask


def test_pong_env_walls_hit_and_miss() -> None:
    env = Pong16x16(grid_size=16, paddle_width=4, seed=7)
    info = env.reset(randomize=False)
    assert info.frame.shape == (16, 16)
    assert env.paddle_x == 6
    assert info.score == 0
    assert info.misses == 0

    # Paddle stays clamped inside walls
    for _ in range(20):
        env.step(-1)
    assert env.paddle_x == env.min_x
    for _ in range(30):
        env.step(1)
    assert env.paddle_x == env.max_x - env.paddle_width + 1


def test_pong_env_physics_inertia_wall_damping_and_score() -> None:
    # 1. Kinematic mode tracks cumulative score/misses and pre-respawn impact_error
    kin = Pong16x16(grid_size=16, paddle_width=4, physics=False, seed=3)
    kin.reset(randomize=False)
    kin.paddle_x = 1
    kin.ball_x = 12
    kin.ball_y = 14
    kin.ball_vx = 1
    kin.ball_vy = 1
    miss_info = kin.step(0)
    assert miss_info.miss is True
    assert miss_info.misses == 1
    assert miss_info.score == 0
    # Captured before respawn: ball landed at x=13 vs paddle_center=2.5 -> +10.5
    assert miss_info.impact_error == 10.5

    # 2. Physics mode has paddle inertia (continues sliding after action returns to 0)
    phys = Pong16x16(grid_size=16, paddle_width=4, physics=True, seed=5)
    phys.reset(randomize=False)
    px0 = phys.paddle_xf
    for _ in range(3):
        phys.step(1)
    px_after_push = phys.paddle_xf
    vx_after_push = phys.paddle_vx
    assert px_after_push > px0
    assert vx_after_push > 0.0
    coast = phys.step(0)
    assert phys.paddle_xf > px_after_push
    assert coast.paddle_vx > 0.0

    # 3. Damped wall bounce eliminates corner-parking cycles and keeps wobble-free integer steps
    assert Pong16x16().paddle_width == 2
    loop_test = Pong16x16(
        grid_size=16, paddle_width=2, physics=True, wall_damp_ticks=1, seed=11
    )
    loop_test.reset(randomize=False)
    loop_test.paddle_x = 1
    loop_test.paddle_xf = 1.0
    loop_test.paddle_vx = 0.0
    loop_test.ball_x = 1
    loop_test.ball_y = 14
    loop_test.ball_vx = -1
    loop_test.ball_vy = 1
    max_rally = 0
    for _ in range(200):
        step_info = loop_test.step(0)
        assert loop_test.ball_vxf == float(loop_test.ball_vx)
        assert loop_test.ball_vyf == float(loop_test.ball_vy)
        max_rally = max(max_rally, loop_test.rally)
        if step_info.miss:
            break
    assert step_info.miss is True
    assert max_rally <= 2

    # 4. Physics mode does not stall near paddle row across 500 continuous steps
    phys.reset(randomize=True)
    events = 0
    for s in range(500):
        step_info = phys.step((s % 3) - 1)
        if step_info.hit or step_info.miss:
            events += 1
    assert events >= 15


def test_v1_microcolumn_line_masks_are_local_and_unshared() -> None:
    mask = build_v1_line_mask(
        grid_size=16, num_orientations=8, patch_radius=2, line_half_width=0.65
    )
    mat = mask.view(16 * 16 * 8, 16 * 16)

    center_pix = 8 * 16 + 8
    ch0_weights = mat[center_pix * 8 + 0].view(16, 16)
    assert int(ch0_weights.sum().item()) == 5
    assert ch0_weights[8, 6:11].all()

    ch4_weights = mat[center_pix * 8 + 4].view(16, 16)
    assert int(ch4_weights.sum().item()) == 5
    assert ch4_weights[6:11, 8].all()

    model = DirectFeedbackV1CerebellarPong(grid_size=16, v1_orientations=8, seed=3)
    assert model.v1.target_count == 16 * 16 * 8
    assert model.v1.source_count == 2 * 16 * 16
    assert model.v1.edge_count == 2 * int(mask.sum().item())

    random_model = DirectFeedbackV1CerebellarPong(
        grid_size=16, v1_orientations=8, v1_mask_mode="random", seed=3
    )
    assert random_model.v1.edge_count == model.v1.edge_count


def test_direct_subtractive_feedback_and_motor_learning() -> None:
    torch.set_grad_enabled(False)

    # 1. Default sensorimotor bridge mode (use_cerebellum=False): L_sm is 100% inhibitory onto tonic L_motor
    sm_model = DirectFeedbackV1CerebellarPong(
        grid_size=16, v1_orientations=8, sm_side=12, use_cerebellum=False, seed=42
    )
    assert sm_model.sm_output_sign.max() == -1.0
    assert sm_model.sm_source_size == sm_model.v1_2_size
    env = Pong16x16(seed=42)
    frames = [env.step(0).frame for _ in range(40)]
    sm_model.calibrate(frames)
    assert sm_model.v1_pred.target_count == 2 * 16 * 16
    assert sm_model.l_motor.target_count == 2

    train_env = Pong16x16(seed=101)
    info = train_env.reset(randomize=True)
    sm_model.reset_state()
    playfield_mask = torch.zeros(16, 16, dtype=torch.bool)
    playfield_mask[1:15, 1:15] = True
    int_mask = playfield_mask.flatten()
    early_in_mses: list[float] = []
    late_in_mses: list[float] = []
    for step in range(1500):
        rec = sm_model.forward(info.frame)
        sm_model.correct(rec)
        if rec.has_prev_step:
            int_mse = float(rec.signed_input_error[int_mask].square().mean().item())
            if 50 <= step < 250:
                early_in_mses.append(int_mse)
            elif step >= 1300:
                late_in_mses.append(int_mse)
        act = sm_model.select_action(
            rec.motor_out, explore_prob=0.15, generator=train_env.generator
        )
        info = train_env.step(act)
        if info.hit or info.miss:
            sm_model.correct_impact(
                rec, hit=info.hit, miss=info.miss, impact_error=info.impact_error
            )
            if info.miss:
                sm_model.reset_state()

    assert sum(late_in_mses) / len(late_in_mses) < sum(early_in_mses) / len(
        early_in_mses
    )

    # 2. Cerebellar mode (use_cerebellum=True): excitatory L_sm -> Lg -> Lp -> tonic DCN
    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        sm_side=12,
        granule_side=24,
        purkinje_side=12,
        use_cerebellum=True,
        seed=42,
    )
    assert model.sm_output_sign.max() == 1.0
    model.calibrate(frames)
    assert model.lg_value.target_count == 2


def test_pong_save_load_and_variable_speed(tmp_path) -> None:
    torch.set_grad_enabled(False)
    env2 = Pong16x16(grid_size=16, paddle_width=4, max_speed=2, seed=11)
    speeds: set[int] = set()
    for _ in range(40):
        info = env2.step(0)
        speeds.add(abs(info.ball_vx))
        speeds.add(abs(info.ball_vy))
        assert env2.min_x <= info.ball_x <= env2.max_x
        assert env2.min_y <= info.ball_y < env2.paddle_y
    assert 2 in speeds

    for use_cb in (False, True):
        model = DirectFeedbackV1CerebellarPong(
            grid_size=16,
            v1_orientations=8,
            sm_side=12,
            sm_channels=2,
            granule_side=24,
            purkinje_side=12,
            use_cerebellum=use_cb,
            seed=5,
        )
        model.calibrate([env2.step(0).frame for _ in range(20)])
        save_path = model.save(tmp_path / f"pong_test_cb_{int(use_cb)}.pt")
        loaded = DirectFeedbackV1CerebellarPong.load(save_path)
        frame = env2.step(1).frame
        model.reset_state()
        loaded.reset_state()
        assert torch.allclose(
            model.forward(frame).motor_out, loaded.forward(frame).motor_out
        )


def test_pong_global_v1_2_save_load(tmp_path) -> None:
    torch.set_grad_enabled(False)
    env = Pong16x16(grid_size=16, paddle_width=2, physics=False, seed=9)
    for s in range(500):
        step_info = env.step((s % 3) - 1)
        assert env.min_x <= step_info.ball_x <= env.max_x
        assert env.min_y <= step_info.ball_y < env.paddle_y

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        v1_2_size=128,
        v1_2_mode="global",
        sm_side=8,
        use_cerebellum=False,
        seed=13,
    )
    assert model.v1_2.target_count == 128
    assert model.v1_pred.edge_count == 128 * 2 * 16 * 16
    model.calibrate([env.step(0).frame for _ in range(30)])
    rec = model.forward(env.step(1).frame)
    model.correct(rec)
    model.correct_impact(rec, hit=False, miss=True, impact_error=3.0)
    save_path = model.save(tmp_path / "pong_global_test.pt")
    loaded = DirectFeedbackV1CerebellarPong.load(save_path)
    assert loaded.v1_2_mode == "global"
    assert loaded.v1_2_size == 128


def test_pong_1d_sm_layout(tmp_path) -> None:
    torch.set_grad_enabled(False)
    env = Pong16x16(grid_size=8, paddle_width=2, physics=False, seed=42)
    model = DirectFeedbackV1CerebellarPong(
        grid_size=8,
        sm_side=8,
        sm_channels=4,
        sm_layout="1d",
        use_cerebellum=False,
        seed=42,
    )
    assert model.sm_size == 32
    assert model.sm_source_size == model.v1_2_size
    assert model.sm_output_sign.max() == -1.0

    cb_model = DirectFeedbackV1CerebellarPong(
        grid_size=8,
        sm_side=8,
        sm_channels=4,
        sm_layout="1d",
        use_cerebellum=True,
        seed=42,
    )
    assert int((cb_model.sm_output_sign > 0).sum().item()) == 16
    assert int((cb_model.sm_output_sign < 0).sum().item()) == 16

    model.calibrate([env.step(0).frame for _ in range(30)])
    rec = None
    for s in range(3):
        rec = model.forward(env.step((s % 3) - 1).frame)
        model.correct(rec)
    assert rec is not None
    assert float(rec.motor_out.max().item()) <= 1.0 + 1e-5
    model.correct_impact(rec, hit=False, miss=True, impact_error=2.0)
    model.correct_impact(rec, hit=True, miss=False, impact_error=0.0)
    assert torch.isfinite(rec.sm_out).all()
    assert torch.isfinite(rec.motor_out).all()
    assert torch.isfinite(model.l_sm.weight).all()

    save_path = model.save(tmp_path / "pong_1d_sm_test.pt")
    loaded = DirectFeedbackV1CerebellarPong.load(save_path)
    assert loaded.sm_layout == "1d"
    assert loaded.sm_size == 32
    assert loaded.sm_source_size == loaded.v1_2_size


def test_pong_1d_compact_cerebellum(tmp_path) -> None:
    torch.set_grad_enabled(False)
    env = Pong16x16(grid_size=8, paddle_width=2, physics=False, seed=42)
    cb_model = DirectFeedbackV1CerebellarPong(
        grid_size=8,
        sm_side=8,
        sm_channels=4,
        sm_layout="1d",
        use_cerebellum=True,
        seed=42,
    )
    assert cb_model.sm_size == 32
    assert cb_model.sm_source_size == cb_model.v1_2_size
    assert cb_model.lg_interleaved_1d is True
    assert cb_model.granule_size == 64
    assert cb_model.purkinje_size == 16
    assert cb_model.lg_spatial_size == 64 * (8 + 4)
    assert cb_model.lg_source_size == 64 * (8 + 4) + 2
    assert cb_model.lg_pred.target_count == 64 * 8
    assert cb_model.lp_output_sign.max() == -1.0
    assert cb_model.purkinje_basket_neighbor_mask is not None
    assert int(cb_model.purkinje_basket_neighbor_mask.sum().item()) > 0

    cb_model.calibrate([env.step(0).frame for _ in range(30)])
    rec = None
    for s in range(3):
        rec = cb_model.forward(env.step((s % 3) - 1).frame)
        cb_model.correct(rec)
    assert rec is not None
    cb_model.correct_impact(rec, hit=False, miss=True, impact_error=2.0)
    assert float(rec.motor_out.max().item()) <= 1.0 + 1e-5
    assert torch.isfinite(rec.granule_lg).all()
    assert torch.isfinite(rec.purkinje_lp).all()
    assert torch.isfinite(rec.motor_out).all()

    save_path = cb_model.save(tmp_path / "pong_1d_cb_test.pt")
    loaded = DirectFeedbackV1CerebellarPong.load(save_path)
    assert loaded.granule_size == 64
    assert loaded.purkinje_size == 16
    assert loaded.lg_source_size == 64 * (8 + 4) + 2
    assert loaded.lg_interleaved_1d is True


def test_pong_cerebellar_golgi_feedback(tmp_path) -> None:
    torch.set_grad_enabled(False)
    env = Pong16x16(grid_size=16, paddle_width=2, physics=False, seed=42)
    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        v1_2_channels=8,
        sm_side=16,
        sm_channels=2,
        granule_side=16,
        purkinje_side=8,
        use_cerebellum=True,
        use_golgi=True,
        golgi_side=4,
        golgi_decay=0.5,
        seed=42,
    )
    if model.golgi_size != 16:
        raise AssertionError(f"Expected 16 Golgi cells, got {model.golgi_size}")
    if model.golgi_pool.shape != (16, model.granule_size):
        raise AssertionError(f"Unexpected golgi_pool shape: {model.golgi_pool.shape}")
    if model.lg_source_size != model.sm_size + model.motor_size + 16:
        raise AssertionError(f"Unexpected lg_source_size: {model.lg_source_size}")
    model.calibrate([env.step(0).frame for _ in range(30)])

    golgi_start = model.sm_size + model.motor_size
    golgi_edges = model.lg.source_index >= golgi_start
    if not torch.any(golgi_edges):
        raise AssertionError("Expected Golgi -> Lg inhibitory synapses")
    if float(model.lg.bias[golgi_edges].abs().max().item()) != 0.0:
        raise AssertionError("Expected Golgi GABA_A biases locked to 0.0")

    rec = None
    for s in range(6):
        rec = model.forward(env.step((s % 3) - 1).frame)
        model.correct(rec)
    if rec is None:
        raise AssertionError("Expected non-None forward record")
    model.correct_impact(rec, hit=False, miss=True, impact_error=2.0)

    # Golgi population must activate from prior granule firing while keeping GABA_A biases at 0
    if float(model.golgi_state.max().item()) <= 0.0:
        raise AssertionError("Expected active Golgi population after granule firing")
    if float(model.lg.bias[golgi_edges].abs().max().item()) != 0.0:
        raise AssertionError("Expected Golgi GABA_A biases locked to 0.0 after update")
    if not (
        torch.isfinite(rec.granule_lg).all() and torch.isfinite(rec.motor_out).all()
    ):
        raise AssertionError("Expected finite granule and motor outputs")

    save_path = model.save(tmp_path / "pong_golgi_test.pt")
    loaded = DirectFeedbackV1CerebellarPong.load(save_path)
    if not loaded.use_golgi or loaded.golgi_size != 16:
        raise AssertionError("Expected loaded model to preserve Golgi configuration")
    if not torch.allclose(loaded.golgi_pool, model.golgi_pool):
        raise AssertionError("Expected loaded golgi_pool to match saved weights")


def test_pong_env_paddle_slip_reproducible_and_bounded() -> None:
    import pytest

    with pytest.raises(ValueError):
        Pong16x16(paddle_slip=-0.05)
    with pytest.raises(ValueError):
        Pong16x16(paddle_slip=1.0)

    # Default paddle_slip=0.0 matches explicit paddle_slip=0.0 bit-for-bit
    env_default = Pong16x16(grid_size=16, paddle_width=2, seed=13)
    env_zero = Pong16x16(grid_size=16, paddle_width=2, paddle_slip=0.0, seed=13)
    for t in range(40):
        act = 1 if t % 2 == 0 else -1
        i0 = env_default.step(act)
        i1 = env_zero.step(act)
        assert i0.paddle_x == i1.paddle_x
        assert i0.ball_x == i1.ball_x and i0.ball_y == i1.ball_y
        assert torch.equal(i0.frame, i1.frame)

    # paddle_slip=0.5 drops a non-zero fraction of moves reproducibly for the same seed
    def _run_slip_moves(seed: int) -> list[int]:
        env = Pong16x16(grid_size=16, paddle_width=2, paddle_slip=0.5, seed=seed)
        env.reset(randomize=False)
        positions: list[int] = []
        for s in range(60):
            # Alternate away from walls by sweeping left/right inside interior
            act = 1 if (s // 10) % 2 == 0 else -1
            positions.append(env.step(act).paddle_x)
        return positions

    pos_a = _run_slip_moves(21)
    pos_b = _run_slip_moves(21)
    assert pos_a == pos_b
    moved = sum(1 for a, b in zip(pos_a, pos_a[1:]) if a != b)
    assert 0 < moved < len(pos_a) - 1


def test_pong_paddle_width_3_integer_centroid_and_eval() -> None:
    from experiments.pong.train_pong import evaluate_pong

    env = Pong16x16(grid_size=16, paddle_width=3, max_speed=1, seed=7)
    info = env.reset(randomize=False)
    assert info.paddle_center == env.paddle_x + 1.0
    assert abs(info.paddle_center - round(info.paddle_center)) < 1e-6

    # Check exact dead-center (0.0), left-edge (-1.0), and right-edge (+1.0) hits
    for offset, expected_err in [(1, 0.0), (0, -1.0), (2, 1.0)]:
        probe_env = Pong16x16(grid_size=16, paddle_width=3, max_speed=1, seed=7)
        probe_env.reset(randomize=False)
        probe_env.paddle_x = 6
        probe_env.ball_x = 6 + offset - 1
        probe_env.ball_y = probe_env.paddle_y - 1
        probe_env.ball_vx = 1
        probe_env.ball_vy = 1
        probe_env.wall_hold = 0
        step_info = probe_env.step(0)
        assert step_info.hit is True
        assert step_info.impact_error == expected_err

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_2_channels=4,
        sm_channels=1,
        use_cerebellum=False,
        seed=7,
    )
    model.calibrate([env.step(0).frame for _ in range(15)])
    metrics = evaluate_pong(
        model, episodes=3, steps_per_episode=20, paddle_width=3, seed=9
    )
    assert 0.0 <= metrics.hit_rate <= 100.0
    assert metrics.mean_abs_lateral_err >= 0.0
