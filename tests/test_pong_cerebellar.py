"""Unit and integration tests for 16x16 Pong, oriented V1 lines, and direct feedback."""

from __future__ import annotations

import torch

from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong, build_v1_line_mask


def test_pong_env_walls_hit_and_miss() -> None:
    env = Pong16x16(grid_size=16, paddle_width=4, seed=7)
    info = env.reset(randomize=False)
    assert info.frame.shape == (16, 16)
    assert env.paddle_x == 6

    # Paddle stays clamped inside walls
    for _ in range(20):
        env.step(-1)
    assert env.paddle_x == env.min_x
    for _ in range(30):
        env.step(1)
    assert env.paddle_x == env.max_x - env.paddle_width + 1


def test_v1_microcolumn_line_masks_are_local_and_unshared() -> None:
    mask = build_v1_line_mask(
        grid_size=16, num_orientations=8, patch_radius=2, line_half_width=0.65
    )
    mat = mask.view(16 * 16 * 8, 16 * 16)

    # Center pixel (8, 8): index 8 * 16 + 8
    center_pix = 8 * 16 + 8
    # Channel 0 is horizontal (theta=0 -> dy=0): should connect strictly to (8, 6..10)
    ch0_weights = mat[center_pix * 8 + 0].view(16, 16)
    assert int(ch0_weights.sum().item()) == 5
    assert ch0_weights[8, 6:11].all()

    # Channel 4 is vertical (theta=pi/2 -> dx=0): should connect strictly to (6..10, 8)
    ch4_weights = mat[center_pix * 8 + 4].view(16, 16)
    assert int(ch4_weights.sum().item()) == 5
    assert ch4_weights[6:11, 8].all()

    # No weight sharing across spatial locations in network (4 input streams: pos/neg/vel_on/vel_off)
    model = DirectFeedbackV1CerebellarPong(grid_size=16, v1_orientations=8, seed=3)
    assert model.v1.target_count == 16 * 16 * 8
    assert model.v1.source_count == 4 * 16 * 16
    assert model.v1.edge_count == 4 * int(mask.sum().item())

    # Random local 5x5 patch control preserves exact fan-in and edge count for A/B testing
    random_model = DirectFeedbackV1CerebellarPong(
        grid_size=16, v1_orientations=8, v1_mask_mode="random", seed=3
    )
    assert random_model.v1.edge_count == model.v1.edge_count


def test_direct_subtractive_feedback_and_motor_learning() -> None:
    torch.set_grad_enabled(False)
    model = DirectFeedbackV1CerebellarPong(
        grid_size=16, v1_orientations=8, granule_side=24, purkinje_side=12, seed=42
    )
    env = Pong16x16(seed=42)
    frames = [env.step(0).frame for _ in range(40)]
    model.calibrate(frames)

    # Paired non-negative ON/OFF residual channels per pixel (2 * 256 = 512)
    assert model.v1_pred.target_count == 2 * 16 * 16
    assert model.l_motor.target_count == 2

    # Run brief online training and verify action match / wall suppression improve
    train_env = Pong16x16(seed=101)
    info = train_env.reset(randomize=True)
    model.reset_state()
    early_losses: list[float] = []
    late_losses: list[float] = []
    for step in range(1500):
        rec = model.forward(info.frame)
        in_mse, mot_mse = model.correct(rec)
        if step < 200:
            early_losses.append(mot_mse)
        elif step >= 1300:
            late_losses.append(mot_mse)
        act = model.select_action(rec.motor_out)
        info = train_env.step(act)
        if info.miss:
            model.reset_state()

    assert sum(late_losses) / len(late_losses) < sum(early_losses) / len(early_losses)

    # Verify synapse-local & neuron-local dopamine lock (+1.0) and proportional rollback (-1.0)
    # on Purkinje (Lp) and Motor (L_motor), while sparing V1 and Granule (Lg)
    v1_w_before = model.v1_2.weight.clone()
    lg_w_before = model.lg.weight.clone()
    motor_w_locked = model.l_motor.weight.clone()
    lp_b_locked = model.lp.bias.clone()
    lp_kp_locked = model.neuron_kp_w[4].clone()
    model.apply_dopamine(1.0)

    model.l_motor.weight.zero_()
    model.lp.bias.add_(0.25)
    model.neuron_kp_w[4].mul_(2.0)
    model.v1_2.weight.add_(0.123)
    model.lg.weight.add_(0.05)

    # Full negative dopamine dip (-1.0) rolls back Lp/L_motor + Kp_w while sparing V1 & Lg
    model.apply_dopamine(-1.0)
    assert torch.allclose(model.l_motor.weight, motor_w_locked)
    assert torch.allclose(model.lp.bias, lp_b_locked)
    assert torch.allclose(model.neuron_kp_w[4], lp_kp_locked)
    assert torch.allclose(model.v1_2.weight, v1_w_before + 0.123)
    assert torch.allclose(model.lg.weight, lg_w_before + 0.05)

    # Verify miss severity pressure scales with visual miss distance (8 px > 1 px)
    env_p = Pong16x16(seed=17)
    info_p = env_p.reset(randomize=False)
    for _ in range(3):
        model.correct(model.forward(info_p.frame))
        info_p = env_p.step(0)

    def _probe_frame(ball_x: int) -> torch.Tensor:
        f = info_p.frame.clone()
        f[1:-1, 1:-1] = 0.0
        f[14, ball_x] = 1.0
        return f

    w0 = model.l_motor.weight.clone()
    d_near = model.apply_miss_severity_pressure(
        _probe_frame(int(round(info_p.paddle_center)) + 1)
    )
    delta_near = float((model.l_motor.weight - w0).abs().sum().item())
    model.l_motor.weight.copy_(w0)
    d_far = model.apply_miss_severity_pressure(_probe_frame(14))
    delta_far = float((model.l_motor.weight - w0).abs().sum().item())
    assert d_far > d_near
    assert delta_far > delta_near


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

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16, v1_orientations=8, granule_side=24, purkinje_side=12, seed=5
    )
    model.calibrate([env2.step(0).frame for _ in range(20)])
    save_path = model.save(tmp_path / "pong_test.pt")
    loaded = DirectFeedbackV1CerebellarPong.load(save_path)
    frame = env2.step(1).frame
    model.reset_state()
    loaded.reset_state()
    assert torch.allclose(
        model.forward(frame).motor_out, loaded.forward(frame).motor_out
    )
    for idx in model.dopamine_layer_indices:
        assert torch.allclose(loaded.anchor_weights[idx], model.anchor_weights[idx])
        assert torch.allclose(loaded.anchor_biases[idx], model.anchor_biases[idx])
        assert torch.allclose(loaded.anchor_integrals[idx], model.anchor_integrals[idx])
        assert torch.allclose(loaded.anchor_kp_w[idx], model.anchor_kp_w[idx])
