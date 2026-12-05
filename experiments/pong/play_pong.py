"""Play 16x16 Pong using saved cerebellar weights without retraining."""

from __future__ import annotations

import argparse

import torch

from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong
from experiments.pong.train_pong import evaluate_pong, render_pong_gif


def play_from_weights(
    weights_path: str,
    *,
    episodes: int = 12,
    steps_per_episode: int = 80,
    paddle_width: int = 2,
    max_speed: int = 1,
    seed: int = 999,
    render_ascii: bool = False,
    output_gif: str | None = None,
    gif_steps: int | None = None,
    duration_ms: int = 110,
) -> None:
    """Load saved weights and play evaluation Pong rallies."""
    torch.set_grad_enabled(False)
    model = DirectFeedbackV1CerebellarPong.load(weights_path)
    metrics = evaluate_pong(
        model,
        episodes=episodes,
        steps_per_episode=steps_per_episode,
        paddle_width=paddle_width,
        max_speed=max_speed,
        seed=seed,
    )
    int_gain = 100.0 * (
        1.0 - metrics.interior_pred_mse / max(metrics.interior_persist_mse, 1e-8)
    )
    print(f"Loaded weights: {weights_path} (max_speed={max_speed})")
    print(
        f"  Hit Rate: {metrics.hit_rate:.1f}% | Action Match: {metrics.action_match_rate:.1f}% | "
        f"Mean |LatErr|: {metrics.mean_abs_lateral_err:.2f} | Wall Supp: {100.0 * metrics.wall_suppression_ratio:.1f}%"
    )
    print(
        f"  Dynamic Interior MSE: {metrics.interior_pred_mse:.5f} vs Persist: {metrics.interior_persist_mse:.5f} ({int_gain:+.1f}%)"
    )

    if render_ascii:
        env = Pong16x16(max_speed=max_speed, seed=seed)
        info = env.reset(randomize=True)
        model.reset_state()
        for t in range(min(30, steps_per_episode)):
            rec = model.forward(info.frame)
            act = model.select_action(rec.motor_out)
            g = model.grid_size
            grid = info.frame.view(g, g)
            print(
                f"\n--- Step {t} | Cmd: {act:+d} | Ball=({info.ball_x},{info.ball_y}) v=({info.ball_vx},{info.ball_vy}) ---"
            )
            for row in range(g):
                chars = []
                for col in range(g):
                    val = float(grid[row, col].item())
                    chars.append(
                        "O"
                        if val >= 0.95
                        else ("=" if val >= 0.7 else ("#" if val >= 0.2 else "."))
                    )
                print("".join(chars))
            info = env.step(act)

    if output_gif is not None:
        gif_path = render_pong_gif(
            model,
            output_gif,
            steps=steps_per_episode if gif_steps is None else gif_steps,
            paddle_width=paddle_width,
            max_speed=max_speed,
            seed=seed + 100,
            duration_ms=duration_ms,
        )
        print(f"Saved gameplay GIF to: {gif_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 16x16 Pong from saved weights")
    parser.add_argument("--weights", type=str, default="artifacts/pong_model.pt")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--paddle-width", type=int, default=2)
    parser.add_argument("--max-speed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--render-ascii", action="store_true")
    parser.add_argument("--output-gif", type=str, default=None)
    parser.add_argument(
        "--gif-steps",
        type=int,
        default=None,
        help="Number of frames to render in --output-gif (defaults to --steps)",
    )
    parser.add_argument("--duration-ms", type=int, default=110)
    args = parser.parse_args()
    play_from_weights(
        args.weights,
        episodes=args.episodes,
        steps_per_episode=args.steps,
        paddle_width=args.paddle_width,
        max_speed=args.max_speed,
        seed=args.seed,
        render_ascii=args.render_ascii,
        output_gif=args.output_gif,
        gif_steps=args.gif_steps,
        duration_ms=args.duration_ms,
    )


if __name__ == "__main__":
    main()
