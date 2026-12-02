"""Online training, evaluation, and GIF rendering for 16x16 collicular/cerebellar Pong."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from experiments.pong.env import Pong16x16, advance_discrete_ball_step
from experiments.pong.network import DirectFeedbackV1CerebellarPong


@dataclass(frozen=True)
class PongEvalMetrics:
    """Held-out evaluation summary on 16x16 Pong."""

    hit_rate: float
    mean_abs_lateral_err: float
    action_match_rate: float
    input_pred_mse: float
    persist_mse: float
    pred_mse_gain_pct: float
    interior_pred_mse: float
    interior_persist_mse: float
    wall_suppression_ratio: float
    lp_active_pct: float
    lg_active_pct: float
    v_sep: float = 0.0
    act_left_pct: float = 0.0
    act_stay_pct: float = 0.0
    act_right_pct: float = 0.0
    lg_pred_gain_pct: float = 0.0
    both_one_pct: float = 0.0


def _project_ball_intercept_x(
    ball_x: int,
    ball_y: int,
    ball_vx: int,
    ball_vy: int,
    *,
    min_x: int,
    max_x: int,
    min_y: int,
    paddle_y: int,
    wall_hold: int = 0,
    wall_damp_ticks: int = 1,
) -> float:
    """Project ball trajectory forward with wall reflections to the paddle row."""
    if ball_vy == 0:
        return float(ball_x)
    bx, by, vx, vy, wh = (
        int(ball_x),
        int(ball_y),
        int(ball_vx),
        int(ball_vy),
        int(wall_hold),
    )
    max_steps = 4 * (paddle_y - min_y + 1)
    for _ in range(max_steps):
        next_x, next_y, vx, vy, wh = advance_discrete_ball_step(
            bx,
            by,
            vx,
            vy,
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            paddle_y=paddle_y,
            wall_hold=wh,
            wall_damp_ticks=wall_damp_ticks,
        )
        if next_y >= paddle_y:
            return float(next_x)
        bx, by = next_x, next_y
    return float(bx)


def evaluate_pong(
    model: DirectFeedbackV1CerebellarPong,
    *,
    episodes: int = 12,
    steps_per_episode: int = 80,
    paddle_width: int = 2,
    max_speed: int = 1,
    physics: bool = False,
    seed: int = 999,
) -> PongEvalMetrics:
    """Evaluate trained Pong controller on unseen trajectories without learning updates."""
    env = Pong16x16(
        paddle_width=paddle_width,
        max_speed=max_speed,
        physics=physics,
        seed=seed,
    )
    hits = 0
    misses = 0
    lat_errs: list[float] = []
    action_matches = 0
    input_mses: list[float] = []
    persist_mses: list[float] = []
    int_input_mses: list[float] = []
    int_persist_mses: list[float] = []
    wall_residuals: list[float] = []
    hidden_acts: list[float] = []
    lg_acts: list[float] = []
    lg_pred_mses: list[float] = []
    lg_persist_mses: list[float] = []
    v_hits: list[float] = []
    v_misses: list[float] = []
    act_counts = {-1: 0, 0: 0, 1: 0}
    both_one_steps = 0

    wall_mask = torch.zeros(model.grid_size, model.grid_size, dtype=torch.bool)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True
    wall_mask_flat = wall_mask.flatten().to(model.device)
    # Playfield prediction mask excludes static walls AND bottom paddle row (y = grid_size - 1)
    playfield_mask = torch.zeros(model.grid_size, model.grid_size, dtype=torch.bool)
    playfield_mask[1 : model.grid_size - 1, 1 : model.grid_size - 1] = True
    interior_mask_flat = playfield_mask.flatten().to(model.device)

    saved_state = (
        model.l0.previous_feedback.clone(),
        model.prev_frame.clone(),
        model.prev_pred.clone(),
        model.vel_trace.clone(),
        model.v1_1_source.clone(),
        model.v1_1_out.clone(),
        model.v1_2_state.clone(),
        model.v1_3_source.clone(),
        model.v1_3_state.clone(),
        model.prev_sm_source.clone(),
        model.prev_sm_out.clone(),
        model.prev_lg_source.clone(),
        model.prev_granule_lg.clone(),
        model.prev_purkinje_lp.clone(),
        model.prev_motor.clone(),
        model.prev_value_out.clone(),
        model._has_prev_step,
        model.elig_sm_source.clone(),
        model.elig_sm.clone(),
        model.elig_lg_source.clone(),
        model.elig_lg.clone(),
        model.elig_lg_val.clone(),
        model.elig_lp.clone(),
        model.elig_motor.clone(),
        model._steps_since_impact,
    )
    try:
        for _ in range(episodes):
            info = env.reset(randomize=True)
            model.reset_state()
            prev_frame: Tensor | None = None
            recent_v: list[float] = []
            for _ in range(steps_per_episode):
                rec = model.forward(info.frame)
                if (
                    float(rec.motor_out[0].item()) > 0.95
                    and float(rec.motor_out[1].item()) > 0.95
                ):
                    both_one_steps += 1
                action = model.select_action(rec.motor_out)
                act_counts[action] += 1
                recent_v.append(float((rec.value_out[0] - rec.value_out[1]).item()))

                intercept_x = _project_ball_intercept_x(
                    info.ball_x,
                    info.ball_y,
                    info.ball_vx,
                    info.ball_vy,
                    min_x=env.min_x,
                    max_x=env.max_x,
                    min_y=env.min_y,
                    paddle_y=env.paddle_y,
                    wall_hold=env.wall_hold,
                    wall_damp_ticks=env.wall_damp_ticks,
                )
                intercept_err = intercept_x - info.paddle_center
                oracle = (
                    -1 if intercept_err < -0.5 else (1 if intercept_err > 0.5 else 0)
                )
                if action == oracle:
                    action_matches += 1
                lat_errs.append(abs(intercept_err))
                if prev_frame is not None:
                    input_mses.append(
                        float(rec.signed_input_error.square().mean().item())
                    )
                    persist_err = info.frame.flatten().to(model.device) - prev_frame
                    persist_mses.append(float(persist_err.square().mean().item()))
                    int_input_mses.append(
                        float(
                            rec.signed_input_error[interior_mask_flat]
                            .square()
                            .mean()
                            .item()
                        )
                    )
                    int_persist_mses.append(
                        float(persist_err[interior_mask_flat].square().mean().item())
                    )
                if rec.has_prev_step and model.use_cerebellum:
                    lg_pred_mses.append(
                        float(
                            (rec.v1_3_state - rec.predicted_v1_3).square().mean().item()
                        )
                    )
                    lg_persist_mses.append(
                        float(
                            (rec.v1_3_state - rec.prev_v1_3_state)
                            .square()
                            .mean()
                            .item()
                        )
                    )
                prev_frame = info.frame.flatten().to(model.device).clone()

                wall_res = float(rec.inhibited_input_pos[wall_mask_flat].mean().item())
                wall_residuals.append(wall_res / max(env.wall_intensity, 1e-6))
                if model.use_cerebellum:
                    hidden_acts.append(
                        float((rec.purkinje_lp > 0).to(torch.float32).mean().item())
                        * 100.0
                    )
                    lg_acts.append(
                        float((rec.granule_lg > 0).to(torch.float32).mean().item())
                        * 100.0
                    )
                else:
                    hidden_acts.append(
                        float((rec.sm_out > 0).to(torch.float32).mean().item()) * 100.0
                    )
                    lg_acts.append(0.0)

                info = env.step(action)
                if info.hit:
                    hits += 1
                    v_hits.extend(recent_v[-3:])
                elif info.miss:
                    misses += 1
                    v_misses.extend(recent_v[-3:])
                    model.reset_state()
                    prev_frame = None
                    recent_v = []
    finally:
        (
            model.l0.previous_feedback,
            model.prev_frame,
            model.prev_pred,
            model.vel_trace,
            model.v1_1_source,
            model.v1_1_out,
            model.v1_2_state,
            model.v1_3_source,
            model.v1_3_state,
            model.prev_sm_source,
            model.prev_sm_out,
            model.prev_lg_source,
            model.prev_granule_lg,
            model.prev_purkinje_lp,
            model.prev_motor,
            model.prev_value_out,
            model._has_prev_step,
            model.elig_sm_source,
            model.elig_sm,
            model.elig_lg_source,
            model.elig_lg,
            model.elig_lg_val,
            model.elig_lp,
            model.elig_motor,
            model._steps_since_impact,
        ) = saved_state

    total_events = max(hits + misses, 1)
    total_steps = max(len(lat_errs), 1)
    pred_mse = sum(input_mses) / max(len(input_mses), 1)
    p_mse = sum(persist_mses) / max(len(persist_mses), 1)
    mse_gain = 100.0 * (1.0 - pred_mse / max(p_mse, 1e-8))
    v_hit_mean = sum(v_hits) / max(len(v_hits), 1)
    v_miss_mean = sum(v_misses) / max(len(v_misses), 1)
    if lg_pred_mses:
        lg_pred_mse = sum(lg_pred_mses) / len(lg_pred_mses)
        lg_p_mse = sum(lg_persist_mses) / len(lg_persist_mses)
        lg_pred_gain = 100.0 * (1.0 - lg_pred_mse / max(lg_p_mse, 1e-8))
    else:
        lg_pred_gain = 0.0
    return PongEvalMetrics(
        hit_rate=100.0 * hits / total_events,
        mean_abs_lateral_err=sum(lat_errs) / total_steps,
        action_match_rate=100.0 * action_matches / total_steps,
        input_pred_mse=pred_mse,
        persist_mse=p_mse,
        pred_mse_gain_pct=mse_gain,
        interior_pred_mse=sum(int_input_mses) / max(len(int_input_mses), 1),
        interior_persist_mse=sum(int_persist_mses) / max(len(int_persist_mses), 1),
        wall_suppression_ratio=1.0 - min(1.0, sum(wall_residuals) / total_steps),
        lp_active_pct=sum(hidden_acts) / total_steps,
        lg_active_pct=sum(lg_acts) / total_steps,
        v_sep=v_hit_mean - v_miss_mean,
        act_left_pct=100.0 * act_counts[-1] / total_steps,
        act_stay_pct=100.0 * act_counts[0] / total_steps,
        act_right_pct=100.0 * act_counts[1] / total_steps,
        lg_pred_gain_pct=lg_pred_gain,
        both_one_pct=100.0 * both_one_steps / total_steps,
    )


def render_pong_gif(
    model: DirectFeedbackV1CerebellarPong,
    output_path: str | Path,
    *,
    steps: int = 60,
    paddle_width: int = 2,
    max_speed: int = 1,
    physics: bool = False,
    seed: int = 2026,
    duration_ms: int = 120,
) -> Path:
    """Render an animated GIF of 16x16 Pong, direct subtractive feedback, and L/R drive."""
    import matplotlib

    matplotlib.use("Agg")
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    env = Pong16x16(
        paddle_width=paddle_width,
        max_speed=max_speed,
        physics=physics,
        seed=seed,
    )
    info = env.reset(randomize=True)
    model.reset_state()

    frames_pil: list[Image.Image] = []
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), facecolor="#111111")
    for ax in axes:
        ax.set_facecolor("#111111")
    plt.tight_layout(pad=2.0)

    for t in range(steps):
        rec = model.forward(info.frame)
        action = model.select_action(rec.motor_out)

        g = model.grid_size
        im_frame = info.frame.detach().cpu().view(g, g).numpy()
        im_pred = rec.predicted_input.detach().cpu().view(g, g).numpy()
        im_res = rec.inhibited_input_pos.detach().cpu().view(g, g).numpy()

        for ax in axes:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])

        axes[0].imshow(im_frame, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].set_title(
            f"Pong t={t} | S:{info.score} M:{info.misses}", color="white", fontsize=10
        )

        axes[1].imshow(im_pred, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[1].set_title("V1->Input Prediction", color="white", fontsize=10)

        axes[2].imshow(im_res, cmap="magma", vmin=0.0, vmax=1.0)
        axes[2].set_title("Direct Inhibited Input (ReLU)", color="white", fontsize=10)

        axes[3].bar(
            ["Left", "Right"],
            [float(rec.motor_out[0].item()), float(rec.motor_out[1].item())],
            color=["#4fc3f7", "#ff8a65"],
        )
        act_str = "LEFT" if action == -1 else ("RIGHT" if action == 1 else "STAY")
        axes[3].set_ylim(0.0, max(0.8, float(rec.motor_out.max().item()) * 1.2))
        axes[3].set_title(f"Motor Cmd: {act_str}", color="#80deea", fontsize=10)
        axes[3].tick_params(colors="white")
        for spine in axes[3].spines.values():
            spine.set_color("#555555")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), dpi=100)
        buf.seek(0)
        frames_pil.append(Image.open(buf).convert("RGB"))

        info = env.step(action)
        if info.miss:
            model.reset_state()

    plt.close(fig)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_pil[0].save(
        out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
    )
    return out


def _interior_mse_and_rms_gain(metrics: PongEvalMetrics) -> tuple[float, float]:
    ratio = metrics.interior_pred_mse / max(metrics.interior_persist_mse, 1e-8)
    mse_gain = 100.0 * (1.0 - ratio)
    rms_gain = 100.0 * (1.0 - math.sqrt(max(0.0, ratio)))
    return mse_gain, rms_gain


def run_pong_experiment(
    *,
    observations: int = 8000,
    eval_interval: int = 1000,
    eval_episodes: int = 24,
    v1_orientations: int = 8,
    v1_2_channels: int = 8,
    v1_2_size: int | None = None,
    v1_2_mode: str = "local",
    v1_mask_mode: str = "lines",
    sm_side: int = 16,
    sm_channels: int = 1,
    sm_connectivity: float = 0.08,
    sm_sigma: float = 0.16,
    sm_layout: str = "2d",
    granule_side: int = 32,
    purkinje_side: int = 16,
    granule_size: int | None = None,
    purkinje_size: int | None = None,
    use_cerebellum: bool = False,
    physics: bool = False,
    paddle_width: int = 2,
    max_speed: int = 1,
    recurrent_granule: bool = False,
    somatic_h_scale: float = 0.5,
    lock_inhibitory_bias: bool = False,
    conductance_mode: str = "none",
    reversal_scale: float = 2.0,
    leak_conductance: float = 1.0,
    calib_steps: int = 2000,
    calib_intmse_threshold: float = 15.0,
    seed: int = 42,
    save_weights: str | None = "artifacts/pong_model.pt",
    save_gif: str | None = "artifacts/pong_cerebellar.gif",
) -> PongEvalMetrics:
    """Train and evaluate V1 + external-validator Pong controller online."""
    torch.set_grad_enabled(False)

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=v1_orientations,
        v1_2_channels=v1_2_channels,
        v1_2_size=v1_2_size,
        v1_2_mode=v1_2_mode,
        v1_mask_mode=v1_mask_mode,
        sm_side=sm_side,
        sm_channels=sm_channels,
        sm_connectivity=sm_connectivity,
        sm_sigma=sm_sigma,
        sm_layout=sm_layout,
        granule_side=granule_side,
        purkinje_side=purkinje_side,
        granule_size=granule_size,
        purkinje_size=purkinje_size,
        use_cerebellum=use_cerebellum,
        recurrent_granule=recurrent_granule,
        somatic_h_scale=somatic_h_scale,
        lock_inhibitory_bias=lock_inhibitory_bias,
        conductance_mode=conductance_mode,  # type: ignore[arg-type]
        reversal_scale=reversal_scale,
        leak_conductance=leak_conductance,
        seed=seed,
    )

    # Initial homeostatic wake-up calibration on unlabeled Pong frames
    calib_env = Pong16x16(
        paddle_width=paddle_width,
        max_speed=max_speed,
        physics=physics,
        seed=seed + 10,
    )
    calib_frames: list[Tensor] = []
    for i in range(120):
        step_act = (
            0
            if i % 2 == 0
            else int(torch.randint(-1, 2, (1,), generator=calib_env.generator).item())
        )
        calib_frames.append(calib_env.step(step_act).frame)
    model.calibrate(calib_frames)

    sm_shape = (
        f"{sm_side}x{sm_channels}(1D"
        if sm_layout == "1d"
        else f"{sm_side}x{sm_side}x{sm_channels}(2D"
    )
    sm_desc = (
        f"L_sm={sm_shape},conn={sm_connectivity:.2f},sig={sm_sigma:.2f}, "
        f"{model.l_sm.edge_count:,} edges)"
    )
    if use_cerebellum:
        motor_edges = (
            model.l_sm.edge_count
            + model.lg.edge_count
            + model.lp.edge_count
            + model.l_motor.edge_count
        )
        motor_desc = (
            f"{sm_desc} -> Cerebellum Lg={model.granule_size}->Lp={model.purkinje_size} "
            f"({motor_edges:,} edges)"
        )
    else:
        motor_edges = model.l_sm.edge_count + model.l_motor.edge_count
        motor_desc = f"{sm_desc} -> L_motor ({motor_edges:,} edges)"
    print("=" * 138)
    print(
        f"16x16 PONG CONTROL | Physics={physics} WallDamp={calib_env.wall_damp_ticks} PadW={paddle_width} | "
        f"MaxSpeed={max_speed} | V1_1=16x16x{v1_orientations} ({model.v1_size}) | "
        f"V1_2={v1_2_mode}({model.v1_2_size})->V1_3 | {motor_desc} | EvalEp={eval_episodes}"
    )
    print("=" * 138)
    hid_hdr = "Lp % | Lg %" if use_cerebellum else "SM % |   --"
    print(
        f"  Step |  Hit Rate | Intcpt Match | |IntErr| |  V_sep |   L / S / R % | MSE Gain | IntMSE % | LgPred % | {hid_hdr} |  Time"
    )
    print("-" * 138)

    m0 = evaluate_pong(
        model,
        episodes=eval_episodes,
        paddle_width=paddle_width,
        max_speed=max_speed,
        physics=physics,
        seed=seed + 999,
    )
    int_gain0, _ = _interior_mse_and_rms_gain(m0)
    print(
        f"{0:6d} |   {m0.hit_rate:6.1f}% |      {m0.action_match_rate:6.1f}% |    {m0.mean_abs_lateral_err:5.2f} | {m0.v_sep:+6.3f} | {m0.act_left_pct:3.0f}/{m0.act_stay_pct:3.0f}/{m0.act_right_pct:3.0f} | {m0.pred_mse_gain_pct:+7.1f}% | {int_gain0:+7.1f}% | {m0.lg_pred_gain_pct:+7.1f}% | {m0.lp_active_pct:4.1f} | {m0.lg_active_pct:4.1f} |  0.0s"
    )

    train_env = Pong16x16(
        paddle_width=paddle_width,
        max_speed=max_speed,
        physics=physics,
        seed=seed + 1,
    )
    info = train_env.reset(randomize=True)
    model.reset_state()
    t0 = time.perf_counter()
    latest = m0

    in_calibration = calib_steps > 0
    play_start_step = 0
    play_hits = 0
    play_misses = 0

    for step in range(1, observations + 1):
        if in_calibration:
            # Phase 1 (Frontal Validator Calibration / Motor Babbling):
            # balanced exploratory moves + truthful efference so V1_3 learns paddle agency
            action = int(
                torch.randint(-1, 2, (1,), generator=train_env.generator).item()
            )
            rec = model.forward(info.frame)
            model.correct(rec)
            model.apply_motor_efference(action)
            info = train_env.step(action)
            if info.miss:
                model.reset_state()
            # Check calibration readiness periodically
            if step % min(500, eval_interval) == 0 or step >= calib_steps:
                cal_m = evaluate_pong(
                    model,
                    episodes=eval_episodes,
                    paddle_width=paddle_width,
                    max_speed=max_speed,
                    physics=physics,
                    seed=seed + 999,
                )
                cal_int_gain, _ = _interior_mse_and_rms_gain(cal_m)
                if cal_int_gain >= calib_intmse_threshold or step >= calib_steps:
                    print(
                        f"[Frontal Validator] Calibration complete at step {step} "
                        f"(IntMSE={cal_int_gain:+.1f}%) -> entering Goal Play"
                    )
                    in_calibration = False
                    play_start_step = step
                    model.reset_state()
                    info = train_env.reset(randomize=True)
        else:
            # Phase 2 (Goal Play): collicular/cerebellar motor selection + proportional impact correction
            play_steps = max(0, step - play_start_step)
            progress = min(1.0, play_steps / 8000.0)
            motor_noise = 0.08 * (1.0 - progress) + 0.015 * progress
            rec = model.forward(
                info.frame,
                motor_noise_std=motor_noise,
                generator=train_env.generator,
            )
            model.correct(rec)
            action = model.select_action(rec.motor_out)
            info = train_env.step(action)
            if info.hit or info.miss:
                model.correct_impact(
                    rec,
                    hit=info.hit,
                    miss=info.miss,
                    impact_error=info.impact_error,
                )
                if info.hit:
                    play_hits += 1
                else:
                    play_misses += 1
                    model.reset_state()

        if step % eval_interval == 0:
            latest = evaluate_pong(
                model,
                episodes=eval_episodes,
                paddle_width=paddle_width,
                max_speed=max_speed,
                physics=physics,
                seed=seed + 999,
            )
            ig, _ = _interior_mse_and_rms_gain(latest)
            print(
                f"{step:6d} |   {latest.hit_rate:6.1f}% |      {latest.action_match_rate:6.1f}% |    {latest.mean_abs_lateral_err:5.2f} | {latest.v_sep:+6.3f} | {latest.act_left_pct:3.0f}/{latest.act_stay_pct:3.0f}/{latest.act_right_pct:3.0f} | {latest.pred_mse_gain_pct:+7.1f}% | {ig:+7.1f}% | {latest.lg_pred_gain_pct:+7.1f}% | {latest.lp_active_pct:4.1f} | {latest.lg_active_pct:4.1f} | {time.perf_counter() - t0:4.1f}s"
            )

    int_gain, int_rms = _interior_mse_and_rms_gain(latest)
    print(
        f"Final Dynamic Interior MSE: {latest.interior_pred_mse:.5f} vs Persistence: {latest.interior_persist_mse:.5f} ({int_gain:+.1f}% MSE gain | {int_rms:+.1f}% RMS gain)"
    )
    play_total = max(play_hits + play_misses, 1)
    print(
        f"Goal Play Score: {play_hits} hits / {play_misses} misses ({100.0 * play_hits / play_total:.1f}% train hit rate)"
    )
    print(
        f"Motor Diagnostics: l_motor.bias mean={float(model.l_motor.bias.mean().item()):.4f} "
        f"max={float(model.l_motor.bias.max().item()):.4f} | both>0.95={latest.both_one_pct:.1f}%"
    )

    if save_weights is not None:
        w_path = model.save(save_weights)
        print(f"Saved trained Pong model weights to: {w_path}")

    if save_gif is not None:
        gif_path = render_pong_gif(
            model,
            save_gif,
            paddle_width=paddle_width,
            max_speed=max_speed,
            physics=physics,
            seed=seed + 2026,
        )
        print(f"Saved Pong animation GIF to: {gif_path}")

    return latest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="16x16 Collicular/Cerebellar Pong training"
    )
    parser.add_argument("--observations", type=int, default=8000)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--v1-orientations", type=int, default=8)
    parser.add_argument("--v1-2-channels", type=int, default=8)
    parser.add_argument("--v1-2-size", type=int, default=None)
    parser.add_argument(
        "--v1-2-mode", type=str, choices=("local", "global"), default="local"
    )
    parser.add_argument(
        "--v1-mask-mode", type=str, choices=("lines", "random"), default="lines"
    )
    parser.add_argument("--sm-side", type=int, default=16)
    parser.add_argument("--sm-channels", type=int, default=1)
    parser.add_argument("--sm-connectivity", type=float, default=0.08)
    parser.add_argument("--sm-sigma", type=float, default=0.16)
    parser.add_argument(
        "--sm-layout",
        type=str,
        choices=("2d", "1d"),
        default="2d",
        help="Layout of L_sm sensorimotor bridge ('2d' sheet or '1d' horizontal ground strip)",
    )
    parser.add_argument("--granule-side", type=int, default=32)
    parser.add_argument("--purkinje-side", type=int, default=16)
    parser.add_argument("--granule-size", type=int, default=None)
    parser.add_argument("--purkinje-size", type=int, default=None)
    parser.add_argument(
        "--use-cerebellum",
        action="store_true",
        help="Enable excitatory L_sm -> Lg -> Lp -> DCN head instead of direct inhibitory L_sm -> L_motor",
    )
    parser.add_argument(
        "--physics",
        action="store_true",
        help="Enable paddle inertia/drag (with damped wall bounces)",
    )
    parser.add_argument("--paddle-width", type=int, default=2)
    parser.add_argument("--max-speed", type=int, default=1)
    parser.add_argument("--calib-steps", type=int, default=2000)
    parser.add_argument("--calib-intmse-threshold", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recurrent-granule",
        action="store_true",
        help="Enable sparse ZOH recurrent granule connections Lg[t-1] -> Lg[t]",
    )
    parser.add_argument("--somatic-h-scale", type=float, default=0.5)
    parser.add_argument(
        "--lock-inhibitory-bias",
        action="store_true",
        help="keep inhibitory (GABA_A) dendritic biases fixed at zero",
    )
    parser.add_argument(
        "--conductance-mode",
        type=str,
        choices=("none", "motor", "all"),
        default="none",
        help="Eq. 3.1 conductance integration scope ('none', 'motor', or 'all')",
    )
    parser.add_argument("--reversal-scale", type=float, default=2.0)
    parser.add_argument("--leak-conductance", type=float, default=1.0)
    parser.add_argument("--save-weights", type=str, default="artifacts/pong_model.pt")
    parser.add_argument("--save-gif", type=str, default="artifacts/pong_cerebellar.gif")
    args = parser.parse_args()
    run_pong_experiment(
        observations=args.observations,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        v1_orientations=args.v1_orientations,
        v1_2_channels=args.v1_2_channels,
        v1_2_size=args.v1_2_size,
        v1_2_mode=args.v1_2_mode,
        v1_mask_mode=args.v1_mask_mode,
        sm_side=args.sm_side,
        sm_channels=args.sm_channels,
        sm_connectivity=args.sm_connectivity,
        sm_sigma=args.sm_sigma,
        sm_layout=args.sm_layout,
        granule_side=args.granule_side,
        purkinje_side=args.purkinje_side,
        granule_size=args.granule_size,
        purkinje_size=args.purkinje_size,
        use_cerebellum=args.use_cerebellum,
        physics=args.physics,
        paddle_width=args.paddle_width,
        max_speed=args.max_speed,
        calib_steps=args.calib_steps,
        calib_intmse_threshold=args.calib_intmse_threshold,
        recurrent_granule=args.recurrent_granule,
        somatic_h_scale=args.somatic_h_scale,
        lock_inhibitory_bias=args.lock_inhibitory_bias,
        conductance_mode=args.conductance_mode,
        reversal_scale=args.reversal_scale,
        leak_conductance=args.leak_conductance,
        seed=args.seed,
        save_weights=args.save_weights,
        save_gif=args.save_gif,
    )


if __name__ == "__main__":
    main()
