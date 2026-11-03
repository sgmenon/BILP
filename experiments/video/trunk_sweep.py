"""Controlled one-clip sweeps for predictive-trunk convergence."""

from __future__ import annotations

import csv
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import torch

from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    square_hidden_sides,
)
from experiments.video.physion_contact import (
    calibration_frame_pairs,
    evaluate_prediction,
    load_labeled_split,
    train_interleaved,
)
from experiments.video.task_readout import LayerTapReadout


def _integers(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item]


def _strings(value: str) -> list[str]:
    return [item for item in value.split(",") if item]


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "data_root",
        type=Path,
        nargs="?",
        default=Path("data/physion-drop/clips"),
    )
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--adapter-pool", type=int, default=4)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--clips", type=int, default=1)
    parser.add_argument("--holdout-clips", type=int, default=0)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--evaluate-validation", action="store_true")
    parser.add_argument("--validation-clips", type=int, default=16)
    parser.add_argument("--observations", type=int, default=20_000)
    parser.add_argument("--widths", type=_integers, default=[2000])
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument(
        "--input-representations",
        type=_strings,
        default=["residual"],
    )
    parser.add_argument(
        "--kp-scales",
        type=_floats,
        default=[1.0, 2.0, 4.0],
    )
    parser.add_argument(
        "--ki-scales",
        type=_floats,
        default=[1.0, 2.0, 4.0],
    )
    parser.add_argument(
        "--activity-targets",
        type=_floats,
        default=[0.10],
    )
    parser.add_argument("--local-connectivity", type=float, default=0.02)
    parser.add_argument("--local-connectivity-sigma", type=float, default=0.05)
    parser.add_argument("--inhibitory-fraction", type=float, default=0.06)
    parser.add_argument("--calibration-observations", type=int, default=128)
    parser.add_argument(
        "--no-normalize-hidden-active-fan-in",
        action="store_true",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/physion_trunk_sweep.csv"),
    )
    args = parser.parse_args()

    if args.size % args.adapter_pool:
        raise ValueError("--size must be divisible by --adapter-pool")
    if any(mode not in {"residual", "current"} for mode in args.input_representations):
        raise ValueError("Input representations must be residual or current")
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    loaded_clips = load_labeled_split(
        args.data_root,
        "train",
        size=args.size,
        frame_stride=args.frame_stride,
        max_clips=args.clips + args.holdout_clips,
        adapter_pool=args.adapter_pool,
        channels=1,
        name_contains=args.scenario,
    )
    if len(loaded_clips) < args.clips + args.holdout_clips:
        raise ValueError("Not enough clips for the requested train/holdout split")
    clips = loaded_clips[: args.clips]
    holdout_clips = loaded_clips[args.clips :]
    evaluation_clips = (
        load_labeled_split(
            args.data_root,
            "validation",
            size=args.size,
            frame_stride=args.frame_stride,
            max_clips=args.validation_clips,
            adapter_pool=args.adapter_pool,
            channels=1,
            name_contains=args.scenario,
        )
        if args.evaluate_validation
        else holdout_clips or clips
    )
    pairs = calibration_frame_pairs(clips, args.calibration_observations)
    grid_size = args.size // args.adapter_pool
    rows: list[dict[str, object]] = []

    for mode in args.input_representations:
        for width in args.widths:
            for activity in args.activity_targets:
                for kp_scale in args.kp_scales:
                    for ki_scale in args.ki_scales:
                        hidden_sides = square_hidden_sides(
                            width,
                            args.hidden_layers,
                        )
                        model = DeepMovingDotPredictor(
                            grid_size=grid_size,
                            channels=1,
                            hidden_size=width,
                            hidden_layer_count=args.hidden_layers,
                            hidden_spatial_sides=hidden_sides,
                            seed=args.seed,
                            bias_proportional_gain=4.5e-3 * kp_scale,
                            bias_integral_gain=4.5e-4 * ki_scale,
                            inhibitory_fraction=args.inhibitory_fraction,
                            local_connectivity_fraction=args.local_connectivity,
                            local_connectivity_sigma=args.local_connectivity_sigma,
                            local_connectivity_scope="all",
                            minimum_weight=1e-3,
                            pixel_residual_input=mode == "residual",
                            current_frame_input=mode == "current",
                            adaptive_weight_homeostasis=True,
                        )
                        if args.no_normalize_hidden_active_fan_in:
                            model.calibrate_biases(
                                pairs,
                                target_activity=activity,
                            )
                        else:
                            model.normalize_initial_active_fan_in(
                                pairs,
                                target_activity=activity,
                            )
                        readout = LayerTapReadout(
                            args.hidden_layers,
                            width,
                            tap_size=1,
                            seed=args.seed + 10_000,
                        )
                        started = perf_counter()
                        train_interleaved(
                            model,
                            readout,
                            clips,
                            observations=args.observations,
                            task_correction_gain=0.0,
                            pruning_interval=1000,
                            pruning_warmup=1000,
                            minimum_activity_rate=0.0,
                            minimum_weight=1e-3,
                            cumulative_activity_pruning=True,
                            seed=args.seed + 20_000,
                        )
                        elapsed = perf_counter() - started
                        metrics = evaluate_prediction(
                            model,
                            evaluation_clips,
                            rollout_horizon=8,
                        )
                        row = {
                            "input": mode,
                            "clips": args.clips,
                            "holdout_clips": args.holdout_clips,
                            "scenario": args.scenario or "all",
                            "evaluation": (
                                "validation"
                                if args.evaluate_validation
                                else ("holdout" if holdout_clips else "training")
                            ),
                            "width": width,
                            "hidden_layers": args.hidden_layers,
                            "activity": activity,
                            "kp_scale": kp_scale,
                            "ki_scale": ki_scale,
                            "kp": 4.5e-3 * kp_scale,
                            "ki": 4.5e-4 * ki_scale,
                            "observations": args.observations,
                            "seconds": elapsed,
                            "motion_precision": metrics.motion_precision,
                            "motion_recall": metrics.motion_recall,
                            "motion_f1": metrics.motion_f1,
                            "residual_mse": metrics.residual_mse,
                            "persistence_gain": (metrics.persistence_improvement),
                            "rollout_mse": metrics.rollout_mse,
                            "rollout_persistence_mse": (
                                metrics.rollout_persistence_mse
                            ),
                            "connections": model.present_connection_count(),
                            "pruned": model.total_pruned,
                            "active_input": metrics.active_edge_fractions[0],
                            "active_output": metrics.active_edge_fractions[-1],
                        }
                        rows.append(row)
                        print(
                            f"{mode} width={width} "
                            f"activity={activity:.0%} "
                            f"kp={kp_scale:g} ki={ki_scale:g} "
                            f"f1={metrics.motion_f1:.1%} "
                            f"gain={metrics.persistence_improvement:.1%}",
                            flush=True,
                        )
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        with args.output.open("w", newline="") as target:
                            writer = csv.DictWriter(
                                target,
                                fieldnames=list(rows[0]),
                            )
                            writer.writeheader()
                            writer.writerows(rows)
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
