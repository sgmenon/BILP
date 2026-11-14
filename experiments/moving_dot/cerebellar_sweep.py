"""Parameter sweep and observation monitoring for the cerebellar moving dot predictor."""

from __future__ import annotations

import csv
import itertools
import json
import math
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
from experiments.moving_dot.simulator import (
    MultiDotSceneOptions,
    sample_multi_dot_clip,
    sample_trajectory,
)


def _integers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


@dataclass
class TrialConfig:
    grid_size: int = 5
    dots: int = 1
    embedding_side: int | None = None
    granule_side: int | None = None
    purkinje_side: int | None = None
    embedding_size: int | None = None
    granule_size: int | None = None
    purkinje_size: int | None = None
    connectivity_ratio: float = 0.06
    granule_connectivity: float | None = 0.04
    embedding_connectivity: float | None = 0.10
    locality_sigma: float = 0.40
    inhibitory_fraction: float = 0.06
    bias_proportional_gain: float = 1.5e-3
    bias_integral_gain: float = 1.5e-4
    bias_integral_decay: float = 0.99
    bias_integral_limit: float = 20.0
    weight_learning_rate: float = 0.05
    calibration_quantile: float = 0.70
    calibration_scenes: int = 32
    calibration_frames: int = 6
    seed: int = 42

    def __post_init__(self) -> None:
        if self.embedding_side is not None:
            if self.embedding_size is None:
                self.embedding_size = self.embedding_side * self.embedding_side
        elif self.embedding_size is not None:
            self.embedding_side = max(1, int(math.isqrt(self.embedding_size)))
        else:
            self.embedding_side = 16
            self.embedding_size = 256

        if self.granule_side is not None:
            if self.granule_size is None:
                self.granule_size = self.granule_side * self.granule_side
        elif self.granule_size is not None:
            self.granule_side = max(1, int(math.isqrt(self.granule_size)))
        else:
            self.granule_side = 40
            self.granule_size = 1600

        if self.purkinje_side is not None:
            if self.purkinje_size is None:
                self.purkinje_size = self.purkinje_side * self.purkinje_side
        elif self.purkinje_size is not None:
            self.purkinje_side = max(1, int(math.isqrt(self.purkinje_size)))
        else:
            self.purkinje_side = 16
            self.purkinje_size = 256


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
    pred_rmse: float = 0.0
    persist_rmse: float = 0.0
    mse_gain_percent: float = 0.0
    pos_acc_percent: float = 0.0


def sample_scene_frames(
    generator: torch.Generator,
    grid_size: int,
    frame_count: int,
    dots: int = 1,
) -> list[Tensor]:
    """Sample consecutive frames for single-dot or multi-dot scenes."""
    if dots <= 1:
        return sample_trajectory(generator, grid_size, frame_count)
    clip = sample_multi_dot_clip(
        generator,
        frame_count=frame_count,
        grid_size=grid_size,
        minimum_dots=dots,
        maximum_dots=dots,
        options=MultiDotSceneOptions(fixed_intensity=True),
    )
    return [clip.frames[i] for i in range(frame_count)]


def create_eval_scenes(
    grid_size: int,
    num_scenes: int = 20,
    frames_per_scene: int = 8,
    dots: int = 1,
    seed: int = 9999,
) -> list[Tensor]:
    """Generate fixed deterministic test scenes for consistent validation."""
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.stack(
            sample_scene_frames(gen, grid_size, frames_per_scene, dots=dots),
            dim=0,
        )
        for _ in range(num_scenes)
    ]


def evaluate_on_scenes(
    model: CerebellarMovingDotPredictor,
    eval_scenes: list[Tensor],
) -> dict[str, float]:
    """Evaluate current model prediction performance on unseen validation scenes."""
    total_pred_mse = 0.0
    total_persist_mse = 0.0
    pos_correct = 0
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

            pred_frame = model.predict_next_frame(scene[t], rec.predicted_velocity_l0)
            true_next_frame = scene[t + 1]
            persist_frame = scene[t]

            pred_mse = (pred_frame - true_next_frame).square().mean().item()
            persist_mse = (persist_frame - true_next_frame).square().mean().item()
            if int(pred_frame.argmax().item()) == int(true_next_frame.argmax().item()):
                pos_correct += 1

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
    pred_rmse = math.sqrt(mean_pred)
    persist_rmse = math.sqrt(mean_persist)
    rms_gain = (1.0 - (pred_rmse / max(persist_rmse, 1e-12))) * 100.0
    mse_gain = (1.0 - (mean_pred / max(mean_persist, 1e-12))) * 100.0
    pos_acc = (pos_correct / max(count, 1)) * 100.0

    return {
        "pred_mse": mean_pred,
        "persist_mse": mean_persist,
        "pred_rmse": pred_rmse,
        "persist_rmse": persist_rmse,
        "gain_percent": rms_gain,
        "mse_gain_percent": mse_gain,
        "pos_acc_percent": pos_acc,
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
    save_weights: Path | str | None = None,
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
            purkinje_size=config.purkinje_size,
            embedding_side=config.embedding_side,
            granule_side=config.granule_side,
            purkinje_side=config.purkinje_side,
            connectivity_ratio=config.connectivity_ratio,
            granule_connectivity=config.granule_connectivity,
            embedding_connectivity=config.embedding_connectivity,
            locality_sigma=config.locality_sigma,
            inhibitory_fraction=config.inhibitory_fraction,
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
                sample_scene_frames(
                    calib_gen,
                    config.grid_size,
                    config.calibration_frames,
                    dots=config.dots,
                ),
                dim=0,
            )
            for _ in range(config.calibration_scenes)
        ]
        model.calibrate(calib_scenes, quantile=config.calibration_quantile)

        if eval_scenes is None:
            eval_scenes = create_eval_scenes(
                config.grid_size, dots=config.dots, seed=config.seed + 9999
            )

        # Format header for progress monitoring
        if verbose:
            print("\n" + "=" * 116)
            print(
                f"TRIAL CONFIG: Embed={config.embedding_side}x{config.embedding_side} ({config.embedding_size}) | "
                f"Granule={config.granule_side}x{config.granule_side} ({config.granule_size}) | "
                f"Purkinje={config.purkinje_side}x{config.purkinje_side} ({config.purkinje_size}) | "
                f"Conn={config.connectivity_ratio:.2f} | Sigma={config.locality_sigma:.2f} | "
                f"Inhib={config.inhibitory_fraction:.2f} | Kp={config.bias_proportional_gain:.1e} | "
                f"LR={config.weight_learning_rate:.3f}"
            )
            print("=" * 116)
            print(
                f"{'Step':>6} | {'Pred RMSE':>10} | {'Persist RMSE':>12} | {'RMS Gain %':>10} | "
                f"{'MSE Gain %':>10} | {'Pos Acc %':>9} | {'Win Gain %':>10} | "
                f"{'Lp Act %':>8} | {'Lg Act %':>8} | {'Time':>6}"
            )
            print("-" * 116)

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
                pred_rmse=init_eval["pred_rmse"],
                persist_rmse=init_eval["persist_rmse"],
                mse_gain_percent=init_eval["mse_gain_percent"],
                pos_acc_percent=init_eval["pos_acc_percent"],
            )
        ]

        if verbose:
            print(
                f"{0:>6d} | {init_eval['pred_rmse']:>10.6f} | {init_eval['persist_rmse']:>12.6f} | "
                f"{init_eval['gain_percent']:>+9.2f}% | {init_eval['mse_gain_percent']:>+9.2f}% | "
                f"{init_eval['pos_acc_percent']:>8.1f}% | {init_eval['gain_percent']:>+9.2f}% | "
                f"{init_eval['lp_active_percent']:>7.1f}% | {init_eval['lg_active_percent']:>7.1f}% | {'0.0s':>6}"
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
                current_traj = sample_scene_frames(
                    train_gen,
                    config.grid_size,
                    trajectory_length,
                    dots=config.dots,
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
                pred_f = model.predict_next_frame(
                    current_traj[traj_idx - 1], prev_rec.predicted_velocity_l0
                )
                true_f = frame
                persist_f = current_traj[traj_idx - 1]

                window_pred_mse += (pred_f - true_f).square().mean().item()
                window_persist_mse += (persist_f - true_f).square().mean().item()
                window_steps += 1

                model.correct(
                    prev_rec, true_v, observed_next_embedding_l2=rec.embedding_l2
                )

            prev_rec = rec

            if step % eval_interval == 0 or step == observations:
                elapsed = perf_counter() - start_time
                eval_metrics = evaluate_on_scenes(model, eval_scenes)

                win_pred_rmse = math.sqrt(window_pred_mse / max(window_steps, 1))
                win_persist_rmse = math.sqrt(window_persist_mse / max(window_steps, 1))
                win_gain = (
                    1.0 - (win_pred_rmse / max(win_persist_rmse, 1e-12))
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
                    pred_rmse=eval_metrics["pred_rmse"],
                    persist_rmse=eval_metrics["persist_rmse"],
                    mse_gain_percent=eval_metrics["mse_gain_percent"],
                    pos_acc_percent=eval_metrics["pos_acc_percent"],
                )
                history.append(step_eval)

                if verbose:
                    print(
                        f"{step:>6d} | {eval_metrics['pred_rmse']:>10.6f} | {eval_metrics['persist_rmse']:>12.6f} | "
                        f"{eval_metrics['gain_percent']:>+9.2f}% | {eval_metrics['mse_gain_percent']:>+9.2f}% | "
                        f"{eval_metrics['pos_acc_percent']:>8.1f}% | {win_gain:>+9.2f}% | "
                        f"{eval_metrics['lp_active_percent']:>7.1f}% | {eval_metrics['lg_active_percent']:>7.1f}% | {elapsed:>5.1f}s"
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
            "final_pred_rmse": final_eval.pred_rmse,
            "final_persist_rmse": final_eval.persist_rmse,
            "final_gain_percent": final_eval.gain_percent,
            "final_mse_gain_percent": final_eval.mse_gain_percent,
            "final_pos_acc_percent": final_eval.pos_acc_percent,
            "peak_gain_percent": peak_gain,
            "final_lp_active_percent": final_eval.lp_active_percent,
            "final_lp_mean": final_eval.lp_mean,
            "final_lg_active_percent": final_eval.lg_active_percent,
        }

        if save_weights is not None:
            save_path = Path(save_weights)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(save_path)
            if verbose:
                print(f"Saved trained model weights to: {save_path}")

        if verbose:
            print("-" * 116)
            print(
                f"Finished {observations} steps in {total_time:.2f}s | "
                f"Final RMS Gain: {final_eval.gain_percent:+.2f}% | "
                f"MSE Gain: {final_eval.mse_gain_percent:+.2f}% | "
                f"Pos Acc: {final_eval.pos_acc_percent:.1f}% | "
                f"Peak RMS Gain: {peak_gain:+.2f}%\n"
            )

        return summary, history
    finally:
        torch.set_grad_enabled(prev_grad)


def main() -> None:
    parser = ArgumentParser(
        description="Run cerebellar predictive network training and evaluation."
    )
    # Architecture and canvas
    parser.add_argument(
        "--grid-size",
        type=int,
        default=5,
        help="Grid side dimension (pixels = grid_size^2, default: 5)",
    )
    parser.add_argument(
        "--dots",
        type=int,
        default=1,
        help="Number of moving dots in the scene (default: 1)",
    )
    parser.add_argument(
        "--embedding-side",
        type=int,
        default=16,
        help="2D side length of L2 embedding sheet (e.g. 16 -> 16x16=256 units, default: 16)",
    )
    parser.add_argument(
        "--granule-side",
        type=int,
        default=40,
        help="2D side length of Lg cerebellar granule sheet (e.g. 40 -> 40x40=1600 units, default: 40)",
    )
    parser.add_argument(
        "--purkinje-side",
        type=int,
        default=16,
        help="2D side length of Lp Purkinje sheet translated by Lout to L0 (e.g. 16 -> 16x16=256 units, default: 16)",
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        default=None,
        help="Optional total neuron count for L2 (computes embedding_side = sqrt(size))",
    )
    parser.add_argument(
        "--granule-size",
        type=int,
        default=None,
        help="Optional total neuron count for Lg (computes granule_side = sqrt(size))",
    )
    parser.add_argument(
        "--purkinje-size",
        type=int,
        default=None,
        help="Optional total neuron count for Lp (computes purkinje_side = sqrt(size))",
    )
    parser.add_argument(
        "--connectivity-ratio",
        type=float,
        default=0.06,
        help="Connectivity ratio for sparse retinotopic layers (default: 0.06)",
    )
    parser.add_argument(
        "--granule-connectivity",
        type=float,
        default=0.04,
        help="Granular connectivity ratio override for Lg (default: 0.04)",
    )
    parser.add_argument(
        "--embedding-connectivity",
        type=float,
        default=0.10,
        help="Embedding connectivity ratio override for L2 (default: 0.10)",
    )
    parser.add_argument(
        "--locality-sigma",
        type=float,
        default=0.40,
        help="Gaussian retinotopic locality width sigma (default: 0.40)",
    )
    parser.add_argument(
        "--inhibitory-fraction",
        type=float,
        default=0.06,
        help="Fraction of fixed inhibitory neurons in L2, Lg, Lp (default: 0.06)",
    )

    # Controller and learning parameters
    parser.add_argument(
        "--kp",
        type=float,
        default=1.5e-3,
        help="Controller proportional gain Kp (default: 1.5e-3)",
    )
    parser.add_argument(
        "--ki",
        type=float,
        default=1.5e-4,
        help="Controller integral gain Ki (default: 1.5e-4)",
    )
    parser.add_argument(
        "--lr",
        "--learning-rate",
        dest="learning_rate",
        type=float,
        default=0.05,
        help="Synaptic weight learning rate (default: 0.05)",
    )
    parser.add_argument(
        "--calibration-quantile",
        type=float,
        default=0.70,
        help="Gate calibration quantile (default: 0.70)",
    )

    # Stream observation configuration
    parser.add_argument(
        "--observations",
        type=int,
        default=10000,
        help="Total observation steps per trial (default: 10000)",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=1000,
        help="Step interval for progress evaluation (default: 1000)",
    )
    parser.add_argument(
        "--trajectory-length",
        type=int,
        default=12,
        help="Steps per trajectory sequence (default: 12)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Base random seed (default: 42)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device ('cpu' or 'cuda', default: cpu)",
    )

    # Persistence options
    parser.add_argument(
        "--save-weights",
        type=Path,
        default=Path("artifacts/cerebellar_model.pt"),
        help="Path to save trained weights .pt (default: artifacts/cerebellar_model.pt)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to save tabular results (CSV, default: None)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to save full trial logs (JSON, default: None)",
    )

    # Optional multi-value sweep parameters
    parser.add_argument(
        "--embedding-sizes",
        type=_integers,
        default=None,
        help="Comma-separated embedding layer neuron counts for sweep (e.g. 36,64)",
    )
    parser.add_argument(
        "--embedding-sides",
        type=_integers,
        default=None,
        help="Comma-separated embedding layer side lengths for sweep (e.g. 6,8)",
    )
    parser.add_argument(
        "--granule-sizes",
        type=_integers,
        default=None,
        help="Comma-separated granule neuron counts for sweep (e.g. 144,256)",
    )
    parser.add_argument(
        "--granule-sides",
        type=_integers,
        default=None,
        help="Comma-separated granule side lengths for sweep (e.g. 12,16)",
    )
    parser.add_argument(
        "--connectivity-ratios",
        type=_floats,
        default=None,
        help="Comma-separated connectivity ratios for sweep (e.g. 0.2,1.0)",
    )
    parser.add_argument(
        "--granule-connectivities",
        type=_floats,
        default=None,
        help="Comma-separated granular connectivity ratios for sweep",
    )
    parser.add_argument(
        "--kps",
        type=_floats,
        default=None,
        help="Comma-separated Kp gains for sweep",
    )
    parser.add_argument(
        "--kis",
        type=_floats,
        default=None,
        help="Comma-separated Ki gains for sweep",
    )
    parser.add_argument(
        "--learning-rates",
        type=_floats,
        default=None,
        help="Comma-separated learning rates for sweep",
    )
    parser.add_argument(
        "--calibration-quantiles",
        type=_floats,
        default=None,
        help="Comma-separated calibration quantiles for sweep",
    )

    args = parser.parse_args()

    # Resolve default embedding and granule side dimensions
    if args.embedding_size is not None:
        default_embed_side = max(1, int(math.isqrt(args.embedding_size)))
    elif args.embedding_sides is not None:
        default_embed_side = args.embedding_sides[0]
    elif args.embedding_sizes is not None:
        default_embed_side = max(1, int(math.isqrt(args.embedding_sizes[0])))
    else:
        default_embed_side = args.embedding_side

    if args.granule_size is not None:
        default_granule_side = max(1, int(math.isqrt(args.granule_size)))
    elif args.granule_sides is not None:
        default_granule_side = args.granule_sides[0]
    elif args.granule_sizes is not None:
        default_granule_side = max(1, int(math.isqrt(args.granule_sizes[0])))
    else:
        default_granule_side = args.granule_side

    # Check whether multi-trial sweep was explicitly requested
    sweep_options = [
        args.embedding_sizes,
        args.embedding_sides,
        args.granule_sizes,
        args.granule_sides,
        args.connectivity_ratios,
        args.granule_connectivities,
        args.kps,
        args.kis,
        args.learning_rates,
        args.calibration_quantiles,
    ]
    is_multi_sweep = any(opt is not None and len(opt) > 1 for opt in sweep_options)

    if not is_multi_sweep:
        # Standard clean single-model training run
        lr = args.learning_rates[0] if args.learning_rates else args.learning_rate
        kp = args.kps[0] if args.kps else args.kp
        ki = args.kis[0] if args.kis else args.ki
        conn = (
            args.connectivity_ratios[0]
            if args.connectivity_ratios
            else args.connectivity_ratio
        )
        calib_q = (
            args.calibration_quantiles[0]
            if args.calibration_quantiles
            else args.calibration_quantile
        )
        gran_conn = (
            args.granule_connectivities[0]
            if args.granule_connectivities
            else args.granule_connectivity
        )

        config = TrialConfig(
            grid_size=args.grid_size,
            dots=args.dots,
            embedding_side=default_embed_side,
            granule_side=default_granule_side,
            purkinje_side=args.purkinje_side,
            purkinje_size=args.purkinje_size,
            connectivity_ratio=conn,
            granule_connectivity=gran_conn,
            embedding_connectivity=args.embedding_connectivity,
            locality_sigma=args.locality_sigma,
            inhibitory_fraction=args.inhibitory_fraction,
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
            save_weights=args.save_weights,
            verbose=True,
        )

        if args.output_csv is not None:
            args.output_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.output_csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
                writer.writeheader()
                writer.writerow(summary)
            print(f"Saved summary table to {args.output_csv}")

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            with args.output_json.open("w") as f:
                json.dump(
                    [{"summary": summary, "history": [asdict(h) for h in history]}],
                    f,
                    indent=2,
                )
            print(f"Saved full observation log to {args.output_json}")
        return

    # Multi-trial Cartesian product sweep mode
    embed_side_list = (
        args.embedding_sides
        if args.embedding_sides is not None
        else (
            [max(1, int(math.isqrt(s))) for s in args.embedding_sizes]
            if args.embedding_sizes is not None
            else [default_embed_side]
        )
    )
    granule_side_list = (
        args.granule_sides
        if args.granule_sides is not None
        else (
            [max(1, int(math.isqrt(s))) for s in args.granule_sizes]
            if args.granule_sizes is not None
            else [default_granule_side]
        )
    )
    conn_list = args.connectivity_ratios or [args.connectivity_ratio]
    gran_conn_list = args.granule_connectivities or [args.granule_connectivity]
    kp_list = args.kps or [args.kp]
    ki_list = args.kis or [args.ki]
    lr_list = args.learning_rates or [args.learning_rate]
    calib_q_list = args.calibration_quantiles or [args.calibration_quantile]

    combinations = list(
        itertools.product(
            embed_side_list,
            granule_side_list,
            conn_list,
            gran_conn_list,
            kp_list,
            ki_list,
            lr_list,
            calib_q_list,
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

    eval_scenes = create_eval_scenes(
        args.grid_size, dots=args.dots, num_scenes=24, seed=args.seed + 9999
    )

    trial_summaries: list[dict[str, Any]] = []
    full_logs: list[dict[str, Any]] = []

    for trial_idx, (
        embed_s,
        gran_s,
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
            dots=args.dots,
            embedding_side=embed_s,
            granule_side=gran_s,
            purkinje_side=args.purkinje_side,
            purkinje_size=args.purkinje_size,
            connectivity_ratio=conn_ratio,
            granule_connectivity=gran_conn,
            embedding_connectivity=args.embedding_connectivity,
            locality_sigma=args.locality_sigma,
            inhibitory_fraction=args.inhibitory_fraction,
            bias_proportional_gain=kp,
            bias_integral_gain=ki,
            weight_learning_rate=lr,
            calibration_quantile=calib_q,
            seed=args.seed,
        )

        trial_save_path = None
        if args.save_weights is not None and trial_idx == 1:
            trial_save_path = args.save_weights

        summary, history = run_trial(
            config,
            observations=args.observations,
            eval_interval=args.eval_interval,
            trajectory_length=args.trajectory_length,
            device=args.device,
            eval_scenes=eval_scenes,
            save_weights=trial_save_path,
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
    print("SWEEP LEADERBOARD (Ranked by Final RMS Gain %)")
    print("=" * 96)
    print(
        f"{'Rank':>4} | {'Embed':>5} | {'Granule':>7} | {'Conn':>5} | {'Kp':>8} | {'Ki':>8} | "
        f"{'LR':>6} | {'Final RMS Gain %':>16} | {'Peak RMS Gain %':>15} | {'Time':>6}"
    )
    print("-" * 96)
    for rank, s in enumerate(trial_summaries, start=1):
        print(
            f"{rank:>4d} | {s['embedding_size']:>5d} | {s['granule_size']:>7d} | "
            f"{s['connectivity_ratio']:>5.2f} | {s['bias_proportional_gain']:>8.1e} | "
            f"{s['bias_integral_gain']:>8.1e} | {s['weight_learning_rate']:>6.3f} | "
            f"{s['final_gain_percent']:>+15.2f}% | {s['peak_gain_percent']:>+14.2f}% | "
            f"{s['total_time_seconds']:>5.1f}s"
        )
    print("=" * 96 + "\n")

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trial_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(trial_summaries)
        print(f"Saved sweep summary table to {args.output_csv}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w") as f:
            json.dump(full_logs, f, indent=2)
        print(f"Saved full observation logs to {args.output_json}")


if __name__ == "__main__":
    main()
