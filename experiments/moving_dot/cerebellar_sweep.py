"""Parameter sweep and observation monitoring for the cerebellar moving dot predictor."""

from __future__ import annotations

import csv
import itertools
import json
import os
import sys
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

sys.path.insert(0, os.path.abspath("."))

import torch
from torch import Tensor

from experiments.moving_dot.cerebellar_network import (
    CerebellarMovingDotPredictor,
    CerebellarRecord,
)
from experiments.moving_dot.shallow import sample_trajectory


def _integers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


@dataclass
class TrialConfig:
    grid_size: int = 4
    embedding_size: int = 36
    granule_size: int = 144
    embedding_side: int | None = None
    granule_side: int | None = None
    connectivity_ratio: float = 1.0
    granule_connectivity: float | None = None
    embedding_connectivity: float | None = None
    bias_proportional_gain: float = 1.5e-3
    bias_integral_gain: float = 1.5e-4
    bias_integral_decay: float = 0.99
    bias_integral_limit: float = 20.0
    weight_learning_rate: float = 0.05
    calibration_quantile: float = 0.70
    calibration_scenes: int = 32
    calibration_frames: int = 6
    seed: int = 42


@dataclass
class StepEvaluation:
    step: int
    elapsed_seconds: float
    pred_mse: float
    persist_mse: float
    gain_percent: float
    window_gain_percent: float
    lp_active_percent: float
    lp_mean: float
    lg_active_percent: float
    lfb_mean: float


def create_eval_scenes(
    grid_size: int,
    num_scenes: int = 20,
    frames_per_scene: int = 8,
    seed: int = 9999,
) -> list[Tensor]:
    """Generate fixed deterministic test scenes for consistent validation."""
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.stack(sample_trajectory(gen, grid_size, frames_per_scene), dim=0)
        for _ in range(num_scenes)
    ]


def evaluate_on_scenes(
    model: CerebellarMovingDotPredictor,
    eval_scenes: list[Tensor],
) -> dict[str, float]:
    """Evaluate current model prediction performance on unseen validation scenes."""
    total_pred_mse = 0.0
    total_persist_mse = 0.0
    count = 0

    lp_magnitudes: list[float] = []
    lp_actives: list[float] = []
    lg_actives: list[float] = []
    lfb_magnitudes: list[float] = []

    saved_lp = model.previous_lp.clone()
    saved_fb_err = model.previous_fb_error.clone()

    for scene in eval_scenes:
        model.prime_state(scene[0])
        for t in range(1, len(scene) - 1):
            rec = model.forward(scene[t])

            # Look ahead to ground-truth sensory velocity at t+1
            saved_0 = model.l0.previous_feedback.clone()
            saved_1 = model.l1.previous_feedback.clone()
            saved_temp_lp = model.previous_lp.clone()

            next_rec = model.forward(scene[t + 1])
            true_next_v = next_rec.velocity_l0.clone()

            # Restore state back to step t
            model.l0.previous_feedback = saved_0
            model.l1.previous_feedback = saved_1
            model.previous_lp = saved_temp_lp

            pred_v = rec.predicted_velocity_l0
            curr_v = rec.velocity_l0

            pred_mse = (pred_v - true_next_v).square().mean().item()
            persist_mse = (curr_v - true_next_v).square().mean().item()

            total_pred_mse += pred_mse
            total_persist_mse += persist_mse
            count += 1

            lp_magnitudes.append(rec.purkinje_lp.abs().mean().item())
            lp_actives.append((rec.purkinje_lp > 0).float().mean().item())
            lg_actives.append((rec.granule_lg > 0).float().mean().item())
            lfb_magnitudes.append(rec.comparator_lfb.abs().mean().item())

    model.previous_lp = saved_lp
    model.previous_fb_error = saved_fb_err

    mean_pred = total_pred_mse / max(count, 1)
    mean_persist = total_persist_mse / max(count, 1)
    gain = 1.0 - (mean_pred / max(mean_persist, 1e-12))

    return {
        "pred_mse": mean_pred,
        "persist_mse": mean_persist,
        "gain_percent": gain * 100.0,
        "lp_active_percent": (sum(lp_actives) / max(len(lp_actives), 1)) * 100.0,
        "lp_mean": sum(lp_magnitudes) / max(len(lp_magnitudes), 1),
        "lg_active_percent": (sum(lg_actives) / max(len(lg_actives), 1)) * 100.0,
        "lfb_mean": sum(lfb_magnitudes) / max(len(lfb_magnitudes), 1),
    }


def run_trial(
    config: TrialConfig,
    *,
    observations: int = 5_000,
    eval_interval: int = 500,
    trajectory_length: int = 12,
    device: str = "cpu",
    eval_scenes: list[Tensor] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[StepEvaluation]]:
    """Execute a single observation run while monitoring progress."""
    torch.manual_seed(config.seed)
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)

    try:
        dev = torch.device(device)
        model = CerebellarMovingDotPredictor(
            grid_size=config.grid_size,
            embedding_size=config.embedding_size,
            granule_size=config.granule_size,
            connectivity_ratio=config.connectivity_ratio,
            granule_connectivity=config.granule_connectivity,
            embedding_connectivity=config.embedding_connectivity,
            seed=config.seed,
            weight_learning_rate=config.weight_learning_rate,
            bias_proportional_gain=config.bias_proportional_gain,
            bias_integral_gain=config.bias_integral_gain,
            bias_integral_decay=config.bias_integral_decay,
            bias_integral_limit=config.bias_integral_limit,
        ).to(dev)

        # 1. Calibration
        calib_gen = torch.Generator().manual_seed(config.seed + 10)
        calib_scenes = [
            torch.stack(
                sample_trajectory(
                    calib_gen, config.grid_size, config.calibration_frames
                ),
                dim=0,
            )
            for _ in range(config.calibration_scenes)
        ]
        model.calibrate(calib_scenes, quantile=config.calibration_quantile)

        if eval_scenes is None:
            eval_scenes = create_eval_scenes(config.grid_size, seed=config.seed + 9999)

        # Format header for progress monitoring
        if verbose:
            print("\n" + "=" * 96)
            print(
                f"TRIAL CONFIG: Embed={config.embedding_size} | Granule={config.granule_size} | "
                f"Conn={config.connectivity_ratio:.2f} | Kp={config.bias_proportional_gain:.1e} | "
                f"Ki={config.bias_integral_gain:.1e} | LR={config.weight_learning_rate:.3f} | "
                f"Quantile={config.calibration_quantile:.2f}"
            )
            print("=" * 96)
            print(
                f"{'Step':>6} | {'Pred MSE':>10} | {'Persist MSE':>11} | {'Gain %':>8} | "
                f"{'Win Gain %':>10} | {'Lp Act %':>8} | {'Lp Mean':>9} | {'Lg Act %':>8} | {'Time':>6}"
            )
            print("-" * 96)

        # Initial zero-observation evaluation
        start_time = perf_counter()
        init_eval = evaluate_on_scenes(model, eval_scenes)
        history: list[StepEvaluation] = [
            StepEvaluation(
                step=0,
                elapsed_seconds=0.0,
                pred_mse=init_eval["pred_mse"],
                persist_mse=init_eval["persist_mse"],
                gain_percent=init_eval["gain_percent"],
                window_gain_percent=init_eval["gain_percent"],
                lp_active_percent=init_eval["lp_active_percent"],
                lp_mean=init_eval["lp_mean"],
                lg_active_percent=init_eval["lg_active_percent"],
                lfb_mean=init_eval["lfb_mean"],
            )
        ]

        if verbose:
            print(
                f"{0:>6d} | {init_eval['pred_mse']:>10.6f} | {init_eval['persist_mse']:>11.6f} | "
                f"{init_eval['gain_percent']:>+7.2f}% | {init_eval['gain_percent']:>+9.2f}% | "
                f"{init_eval['lp_active_percent']:>7.1f}% | {init_eval['lp_mean']:>9.5f} | "
                f"{init_eval['lg_active_percent']:>7.1f}% | {'0.0s':>6}"
            )

        # Online streaming observations
        train_gen = torch.Generator().manual_seed(config.seed + 1)
        current_traj: list[Tensor] = []
        traj_idx = 0
        prev_rec: CerebellarRecord | None = None

        window_pred_mse = 0.0
        window_persist_mse = 0.0
        window_steps = 0

        for step in range(1, observations + 1):
            if traj_idx + 1 >= len(current_traj):
                current_traj = sample_trajectory(
                    train_gen, config.grid_size, trajectory_length
                )
                traj_idx = 0
                model.prime_state(current_traj[0])
                prev_rec = None

            frame = current_traj[traj_idx + 1]
            traj_idx += 1

            rec = model.forward(frame)

            if prev_rec is not None:
                # Self-supervised correction against arriving physical velocity
                true_v = rec.velocity_l0
                pred_v = prev_rec.predicted_velocity_l0
                persist_v = prev_rec.velocity_l0

                window_pred_mse += (pred_v - true_v).square().mean().item()
                window_persist_mse += (persist_v - true_v).square().mean().item()
                window_steps += 1

                model.correct(prev_rec, true_v)

            prev_rec = rec

            if step % eval_interval == 0 or step == observations:
                elapsed = perf_counter() - start_time
                eval_metrics = evaluate_on_scenes(model, eval_scenes)

                win_gain = (
                    1.0 - (window_pred_mse / max(window_persist_mse, 1e-12))
                ) * 100.0

                step_eval = StepEvaluation(
                    step=step,
                    elapsed_seconds=elapsed,
                    pred_mse=eval_metrics["pred_mse"],
                    persist_mse=eval_metrics["persist_mse"],
                    gain_percent=eval_metrics["gain_percent"],
                    window_gain_percent=win_gain,
                    lp_active_percent=eval_metrics["lp_active_percent"],
                    lp_mean=eval_metrics["lp_mean"],
                    lg_active_percent=eval_metrics["lg_active_percent"],
                    lfb_mean=eval_metrics["lfb_mean"],
                )
                history.append(step_eval)

                if verbose:
                    print(
                        f"{step:>6d} | {eval_metrics['pred_mse']:>10.6f} | {eval_metrics['persist_mse']:>11.6f} | "
                        f"{eval_metrics['gain_percent']:>+7.2f}% | {win_gain:>+9.2f}% | "
                        f"{eval_metrics['lp_active_percent']:>7.1f}% | {eval_metrics['lp_mean']:>9.5f} | "
                        f"{eval_metrics['lg_active_percent']:>7.1f}% | {elapsed:>5.1f}s"
                    )

                window_pred_mse = 0.0
                window_persist_mse = 0.0
                window_steps = 0

        total_time = perf_counter() - start_time
        final_eval = history[-1]
        peak_gain = max(h.gain_percent for h in history)

        summary = {
            **asdict(config),
            "total_time_seconds": total_time,
            "initial_gain_percent": init_eval["gain_percent"],
            "final_pred_mse": final_eval.pred_mse,
            "final_persist_mse": final_eval.persist_mse,
            "final_gain_percent": final_eval.gain_percent,
            "peak_gain_percent": peak_gain,
            "final_lp_active_percent": final_eval.lp_active_percent,
            "final_lp_mean": final_eval.lp_mean,
            "final_lg_active_percent": final_eval.lg_active_percent,
        }

        if verbose:
            print("-" * 96)
            print(
                f"Finished {observations} steps in {total_time:.2f}s | "
                f"Final Gain: {final_eval.gain_percent:+.2f}% | Peak Gain: {peak_gain:+.2f}%\n"
            )

        return summary, history
    finally:
        torch.set_grad_enabled(prev_grad)


def main() -> None:
    parser = ArgumentParser(
        description="Run sweeps and observe training progress for the Cerebellar Predictive Network."
    )
    # Architecture and sizing
    parser.add_argument(
        "--grid-size",
        type=int,
        default=4,
        help="Grid side dimension (pixels = grid_size^2)",
    )
    parser.add_argument(
        "--embedding-sizes",
        type=_integers,
        default=None,
        help="Comma-separated embedding layer total neuron counts L2 (e.g. 16,36,64)",
    )
    parser.add_argument(
        "--embedding-sides",
        type=_integers,
        default=None,
        help="Comma-separated 2D side lengths for embedding layer L2 (e.g. 4,6,8 -> 16,36,64 neurons)",
    )
    parser.add_argument(
        "--granule-sizes",
        type=_integers,
        default=None,
        help="Comma-separated cerebellar granule total neuron counts Lg (e.g. 64,144,256)",
    )
    parser.add_argument(
        "--granule-sides",
        type=_integers,
        default=None,
        help="Comma-separated 2D side lengths for granule layer Lg (e.g. 8,12,16 -> 64,144,256 neurons)",
    )
    parser.add_argument(
        "--connectivity-ratios",
        type=_floats,
        default=[1.0],
        help="Comma-separated connectivity ratios for sparse layers (e.g. 0.25,0.5,1.0)",
    )
    parser.add_argument(
        "--granule-connectivities",
        type=_floats,
        default=None,
        help="Optional granular connectivity ratio override for Lg (e.g. 0.1,0.2)",
    )

    # Controller and learning parameters
    parser.add_argument(
        "--kps",
        type=_floats,
        default=[1.5e-3],
        help="Comma-separated Kp bias proportional gains (e.g. 0.0005,0.0015,0.005)",
    )
    parser.add_argument(
        "--kis",
        type=_floats,
        default=[1.5e-4],
        help="Comma-separated Ki bias integral gains (e.g. 0.00005,0.00015,0.0005)",
    )
    parser.add_argument(
        "--learning-rates",
        type=_floats,
        default=[0.05],
        help="Comma-separated weight learning rates (e.g. 0.01,0.02,0.05)",
    )
    parser.add_argument(
        "--calibration-quantiles",
        type=_floats,
        default=[0.70],
        help="Comma-separated gate calibration quantiles (e.g. 0.60,0.70,0.80)",
    )

    # Stream observation configuration
    parser.add_argument(
        "--observations",
        type=int,
        default=5_000,
        help="Total observation steps per trial",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=500,
        help="Step interval for progress evaluation",
    )
    parser.add_argument(
        "--trajectory-length",
        type=int,
        default=12,
        help="Steps per trajectory sequence",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument(
        "--device", type=str, default="cpu", help="Compute device ('cpu' or 'cuda')"
    )

    # Output persistence
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to save tabular sweep results (CSV)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to save full trial logs (JSON)",
    )

    args = parser.parse_args()

    # Resolve 2D side lengths vs total neuron sizes
    if args.embedding_sides is not None:
        embedding_sizes = [s * s for s in args.embedding_sides]
    elif args.embedding_sizes is not None:
        embedding_sizes = args.embedding_sizes
    else:
        embedding_sizes = [36]

    if args.granule_sides is not None:
        granule_sizes = [s * s for s in args.granule_sides]
    elif args.granule_sizes is not None:
        granule_sizes = args.granule_sizes
    else:
        granule_sizes = [144]

    # Create parameter grid combinations
    granule_conns = args.granule_connectivities or [None]
    combinations = list(
        itertools.product(
            embedding_sizes,
            granule_sizes,
            args.connectivity_ratios,
            granule_conns,
            args.kps,
            args.kis,
            args.learning_rates,
            args.calibration_quantiles,
        )
    )

    print("\n" + "=" * 96)
    print(f"CEREBELLAR NETWORK PARAMETER SWEEP")
    print(
        f"Grid size: {args.grid_size}x{args.grid_size} | Total trials: {len(combinations)} | Steps per trial: {args.observations}"
    )
    print(
        f"Eval interval: {args.eval_interval} | Base seed: {args.seed} | Device: {args.device}"
    )
    print("=" * 96)

    # Fixed validation set shared across all trials
    eval_scenes = create_eval_scenes(
        args.grid_size, num_scenes=24, seed=args.seed + 9999
    )

    trial_summaries: list[dict[str, Any]] = []
    full_logs: list[dict[str, Any]] = []

    for trial_idx, (
        embed_sz,
        gran_sz,
        conn_ratio,
        gran_conn,
        kp,
        ki,
        lr,
        calib_q,
    ) in enumerate(combinations, start=1):
        print(f"\n[Trial {trial_idx}/{len(combinations)}]")
        config = TrialConfig(
            grid_size=args.grid_size,
            embedding_size=embed_sz,
            granule_size=gran_sz,
            connectivity_ratio=conn_ratio,
            granule_connectivity=gran_conn,
            bias_proportional_gain=kp,
            bias_integral_gain=ki,
            weight_learning_rate=lr,
            calibration_quantile=calib_q,
            seed=args.seed,
        )

        summary, history = run_trial(
            config,
            observations=args.observations,
            eval_interval=args.eval_interval,
            trajectory_length=args.trajectory_length,
            device=args.device,
            eval_scenes=eval_scenes,
            verbose=True,
        )

        trial_summaries.append(summary)
        full_logs.append(
            {
                "trial_index": trial_idx,
                "summary": summary,
                "history": [asdict(h) for h in history],
            }
        )

    # Summary Leaderboard
    trial_summaries.sort(key=lambda s: s["final_gain_percent"], reverse=True)

    print("\n" + "=" * 96)
    print("SWEEP LEADERBOARD (Ranked by Final Gain %)")
    print("=" * 96)
    print(
        f"{'Rank':>4} | {'Embed':>5} | {'Granule':>7} | {'Conn':>5} | {'Kp':>8} | {'Ki':>8} | "
        f"{'LR':>6} | {'Final Gain %':>12} | {'Peak Gain %':>11} | {'Time':>6}"
    )
    print("-" * 96)
    for rank, s in enumerate(trial_summaries, start=1):
        print(
            f"{rank:>4d} | {s['embedding_size']:>5d} | {s['granule_size']:>7d} | "
            f"{s['connectivity_ratio']:>5.2f} | {s['bias_proportional_gain']:>8.1e} | "
            f"{s['bias_integral_gain']:>8.1e} | {s['weight_learning_rate']:>6.3f} | "
            f"{s['final_gain_percent']:>+11.2f}% | {s['peak_gain_percent']:>+10.2f}% | "
            f"{s['total_time_seconds']:>5.1f}s"
        )
    print("=" * 96 + "\n")

    # CSV Export
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(trial_summaries[0].keys())
        with args.output_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(trial_summaries)
        print(f"Saved sweep summary table to {args.output_csv}")

    # JSON Export
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w") as f:
            json.dump(full_logs, f, indent=2)
        print(f"Saved full observation logs to {args.output_json}")


if __name__ == "__main__":
    main()
