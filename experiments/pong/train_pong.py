"""Online training, evaluation, and GIF rendering for 16x16 cerebellar Pong."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from experiments.pong.env import Pong16x16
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
) -> float:
    """Project ball trajectory forward with wall reflections to the paddle row."""
    if ball_vy == 0:
        return float(ball_x)
    bx, by, vx, vy = ball_x, ball_y, ball_vx, ball_vy
    max_steps = 4 * (paddle_y - min_y + 1)
    for _ in range(max_steps):
        next_x = bx + vx
        next_y = by + vy
        if next_x < min_x:
            next_x = min(max_x, min_x + (min_x - next_x))
            vx = abs(vx)
        elif next_x > max_x:
            next_x = max(min_x, max_x - (next_x - max_x))
            vx = -abs(vx)
        if next_y < min_y:
            next_y = min(paddle_y - 1, min_y + (min_y - next_y))
            vy = abs(vy)
        if next_y >= paddle_y:
            return float(next_x)
        bx, by = next_x, next_y
    return float(bx)


def evaluate_pong(
    model: DirectFeedbackV1CerebellarPong,
    *,
    episodes: int = 12,
    steps_per_episode: int = 80,
    max_speed: int = 1,
    seed: int = 999,
) -> PongEvalMetrics:
    """Evaluate trained Pong controller on unseen trajectories without learning updates."""
    env = Pong16x16(max_speed=max_speed, seed=seed)
    hits = 0
    misses = 0
    lat_errs: list[float] = []
    action_matches = 0
    input_mses: list[float] = []
    persist_mses: list[float] = []
    int_input_mses: list[float] = []
    int_persist_mses: list[float] = []
    wall_residuals: list[float] = []
    lp_acts: list[float] = []
    lg_acts: list[float] = []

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
        model.prev_vel.clone(),
        model.vel_trace.clone(),
        model.v1_1_source.clone(),
        model.v1_1_out.clone(),
        model.v1_2_state.clone(),
        model.v1_3_source.clone(),
        model.v1_3_state.clone(),
        model.prev_lg_source.clone(),
        model.prev_granule_lg.clone(),
        model.prev_purkinje_lp.clone(),
        model.prev_motor.clone(),
        model.prev_value_out.clone(),
        model._has_prev_step,
        model.elig_lg_source.clone(),
        model.elig_lg.clone(),
        model.elig_lg_val.clone(),
        model.elig_lp.clone(),
        model.elig_motor.clone(),
        model._steps_since_reward,
    )
    try:
        for ep in range(episodes):
            info = env.reset(randomize=True)
            model.reset_state()
            prev_frame: Tensor | None = None
            for _ in range(steps_per_episode):
                rec = model.forward(info.frame)
                action = model.select_action(rec.motor_out)

                intercept_x = _project_ball_intercept_x(
                    info.ball_x,
                    info.ball_y,
                    info.ball_vx,
                    info.ball_vy,
                    min_x=env.min_x,
                    max_x=env.max_x,
                    min_y=env.min_y,
                    paddle_y=env.paddle_y,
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
                prev_frame = info.frame.flatten().to(model.device).clone()

                wall_res = float(rec.inhibited_input_pos[wall_mask_flat].mean().item())
                wall_residuals.append(wall_res / max(env.wall_intensity, 1e-6))
                lp_acts.append(
                    float((rec.purkinje_lp > 0).to(torch.float32).mean().item()) * 100.0
                )
                lg_acts.append(
                    float((rec.granule_lg > 0).to(torch.float32).mean().item()) * 100.0
                )

                info = env.step(action)
                if info.hit:
                    hits += 1
                elif info.miss:
                    misses += 1
                    model.reset_state()
                    prev_frame = None
    finally:
        (
            model.l0.previous_feedback,
            model.prev_frame,
            model.prev_pred,
            model.prev_vel,
            model.vel_trace,
            model.v1_1_source,
            model.v1_1_out,
            model.v1_2_state,
            model.v1_3_source,
            model.v1_3_state,
            model.prev_lg_source,
            model.prev_granule_lg,
            model.prev_purkinje_lp,
            model.prev_motor,
            model.prev_value_out,
            model._has_prev_step,
            model.elig_lg_source,
            model.elig_lg,
            model.elig_lg_val,
            model.elig_lp,
            model.elig_motor,
            model._steps_since_reward,
        ) = saved_state

    total_events = max(hits + misses, 1)
    total_steps = max(len(lat_errs), 1)
    pred_mse = sum(input_mses) / max(len(input_mses), 1)
    p_mse = sum(persist_mses) / max(len(persist_mses), 1)
    mse_gain = 100.0 * (1.0 - pred_mse / max(p_mse, 1e-8))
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
        lp_active_pct=sum(lp_acts) / total_steps,
        lg_active_pct=sum(lg_acts) / total_steps,
    )


def render_pong_gif(
    model: DirectFeedbackV1CerebellarPong,
    output_path: str | Path,
    *,
    steps: int = 60,
    max_speed: int = 1,
    seed: int = 2026,
    duration_ms: int = 120,
) -> Path:
    """Render an animated GIF of 16x16 Pong, direct subtractive feedback, Lp, and L/R drive."""
    import matplotlib

    matplotlib.use("Agg")
    import io

    import matplotlib.pyplot as plt
    from PIL import Image

    env = Pong16x16(max_speed=max_speed, seed=seed)
    info = env.reset(randomize=True)
    model.reset_state()

    frames_pil: list[Image.Image] = []
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), facecolor="#111111")
    for ax in axes:
        ax.set_facecolor("#111111")
    plt.tight_layout(pad=2.0)

    hits = 0
    misses = 0
    for t in range(steps):
        rec = model.forward(info.frame)
        action = model.select_action(rec.motor_out)

        g = model.grid_size
        im_frame = info.frame.detach().cpu().view(g, g).numpy()
        im_pred = rec.predicted_input.detach().cpu().view(g, g).numpy()
        im_res = rec.inhibited_input_pos.detach().cpu().view(g, g).numpy()
        lp_side = model.purkinje_side
        im_lp = rec.purkinje_lp.detach().cpu().view(lp_side, lp_side).numpy()

        for ax in axes:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])

        axes[0].imshow(im_frame, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].set_title(
            f"Pong t={t} | H:{hits} M:{misses}", color="white", fontsize=10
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
        if info.hit:
            hits += 1
        elif info.miss:
            misses += 1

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
    v1_orientations: int = 8,
    v1_2_channels: int = 8,
    v1_2_size: int | None = None,
    v1_mask_mode: str = "lines",
    granule_side: int = 32,
    purkinje_side: int = 16,
    max_speed: int = 1,
    recurrent_granule: bool = False,
    seed: int = 42,
    save_weights: str | None = "artifacts/pong_model.pt",
    save_gif: str | None = "artifacts/pong_cerebellar.gif",
) -> PongEvalMetrics:
    """Train and evaluate the cortical-cerebellar Pong controller online."""
    torch.set_grad_enabled(False)

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=v1_orientations,
        v1_2_channels=v1_2_channels,
        v1_2_size=v1_2_size,
        v1_mask_mode=v1_mask_mode,
        granule_side=granule_side,
        purkinje_side=purkinje_side,
        recurrent_granule=recurrent_granule,
        seed=seed,
    )

    # Calibrate on unlabeled Pong frames (mix moving and stationary paddle frames)
    calib_env = Pong16x16(max_speed=max_speed, seed=seed + 10)
    calib_frames: list[Tensor] = []
    for i in range(120):
        step_act = (
            0
            if i % 2 == 0
            else int(torch.randint(-1, 2, (1,), generator=calib_env.generator).item())
        )
        calib_frames.append(calib_env.step(step_act).frame)
    model.calibrate(calib_frames)

    print("=" * 138)
    print(
        f"16x16 PONG CONTROL | MaxSpeed={max_speed} | Mode={v1_mask_mode} | "
        f"V1_1=16x16x{v1_orientations} ({model.v1_size}) | V1_2=local({model.v1_2_size})->V1_3(1:1+mot) | "
        f"Granule={granule_side}x{granule_side} ({model.granule_size}) | "
        f"Purkinje={purkinje_side}x{purkinje_side} ({model.purkinje_size}) | Motor=L/R"
    )
    print("=" * 138)
    print(
        "  Step |  Hit Rate | Intcpt Match | Mean |IntErr| | Wall Supp % | Input MSE | Persist MSE | MSE Gain % | IntMSE % | IntRMS % | Lp Act % | Lg Act % |  Time"
    )
    print("-" * 138)

    m0 = evaluate_pong(model, max_speed=max_speed, seed=seed + 999)
    int_gain0, int_rms0 = _interior_mse_and_rms_gain(m0)
    print(
        f"{0:6d} |   {m0.hit_rate:6.1f}% |      {m0.action_match_rate:6.1f}% |       {m0.mean_abs_lateral_err:6.2f} |     {100.0 * m0.wall_suppression_ratio:6.1f}% |  {m0.input_pred_mse:8.5f} |    {m0.persist_mse:8.5f} |   {m0.pred_mse_gain_pct:+7.1f}% | {int_gain0:+7.1f}% | {int_rms0:+7.1f}% |   {m0.lp_active_pct:5.1f}% |   {m0.lg_active_pct:5.1f}% |  0.0s"
    )

    train_env = Pong16x16(max_speed=max_speed, seed=seed + 1)
    info = train_env.reset(randomize=True)
    model.reset_state()
    t0 = time.perf_counter()
    latest = m0

    da_bursts = 0
    da_dips = 0
    prev_reward = 0.0
    prev_action = 0

    for step in range(1, observations + 1):
        progress = min(1.0, step / 5000.0)
        motor_noise = 0.12 * (1.0 - progress) + 0.03 * progress
        rec = model.forward(
            info.frame,
            motor_noise_std=motor_noise,
            generator=train_env.generator,
        )
        # Pure V1 prediction + task-agnostic TD-dopamine from Lg -> [V+, V-]
        model.correct(rec, reward=prev_reward, done=False)
        action = model.select_action(rec.motor_out)
        info = train_env.step(action)
        if info.hit:
            prev_reward = 1.0
            da_bursts += 1
        elif info.miss:
            model.correct_terminal(rec, reward=-1.0)
            model.reset_state()
            prev_reward = 0.0
            da_dips += 1
        else:
            prev_reward = 0.0

        if step % eval_interval == 0:
            latest = evaluate_pong(model, max_speed=max_speed, seed=seed + 999)
            ig, ir = _interior_mse_and_rms_gain(latest)
            print(
                f"{step:6d} |   {latest.hit_rate:6.1f}% |      {latest.action_match_rate:6.1f}% |       {latest.mean_abs_lateral_err:6.2f} |     {100.0 * latest.wall_suppression_ratio:6.1f}% |  {latest.input_pred_mse:8.5f} |    {latest.persist_mse:8.5f} |   {latest.pred_mse_gain_pct:+7.1f}% | {ig:+7.1f}% | {ir:+7.1f}% |   {latest.lp_active_pct:5.1f}% |   {latest.lg_active_pct:5.1f}% | {time.perf_counter() - t0:4.1f}s"
            )

    int_gain, int_rms = _interior_mse_and_rms_gain(latest)
    print(
        f"Final Dynamic Interior MSE: {latest.interior_pred_mse:.5f} vs Persistence: {latest.interior_persist_mse:.5f} ({int_gain:+.1f}% MSE gain | {int_rms:+.1f}% RMS gain)"
    )
    print(f"Dopamine events: {da_bursts} lock bursts | {da_dips} graded miss dips")

    if save_weights is not None:
        w_path = model.save(save_weights)
        print(f"Saved trained Pong model weights to: {w_path}")

    if save_gif is not None:
        gif_path = render_pong_gif(
            model, save_gif, max_speed=max_speed, seed=seed + 2026
        )
        print(f"Saved Pong animation GIF to: {gif_path}")

    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description="16x16 Cerebellar Pong training")
    parser.add_argument("--observations", type=int, default=8000)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--v1-orientations", type=int, default=8)
    parser.add_argument("--v1-2-channels", type=int, default=8)
    parser.add_argument("--v1-2-size", type=int, default=None)
    parser.add_argument(
        "--v1-mask-mode", type=str, choices=("lines", "random"), default="lines"
    )
    parser.add_argument("--granule-side", type=int, default=32)
    parser.add_argument("--purkinje-side", type=int, default=16)
    parser.add_argument("--max-speed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recurrent-granule",
        action="store_true",
        help="Enable sparse ZOH recurrent granule connections Lg[t-1] -> Lg[t]",
    )
    parser.add_argument("--save-weights", type=str, default="artifacts/pong_model.pt")
    parser.add_argument("--save-gif", type=str, default="artifacts/pong_cerebellar.gif")
    args = parser.parse_args()
    run_pong_experiment(
        observations=args.observations,
        eval_interval=args.eval_interval,
        v1_orientations=args.v1_orientations,
        v1_2_channels=args.v1_2_channels,
        v1_2_size=args.v1_2_size,
        v1_mask_mode=args.v1_mask_mode,
        granule_side=args.granule_side,
        purkinje_side=args.purkinje_side,
        max_speed=args.max_speed,
        recurrent_granule=args.recurrent_granule,
        seed=args.seed,
        save_weights=args.save_weights,
        save_gif=args.save_gif,
    )


if __name__ == "__main__":
    main()
