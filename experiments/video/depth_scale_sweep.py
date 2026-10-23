"""Compare predictive depth as the number of training scenes increases."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path
from time import perf_counter

import torch

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.physion_contact import (
    LabeledTensor,
    calibration_frame_pairs,
    evaluate_prediction,
    load_labeled_split,
    train_interleaved,
)
from experiments.video.task_readout import LayerTapReadout


def _integers(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


def _metric_columns(
    prefix: str,
    model: DeepMovingDotPredictor,
    clips: list[LabeledTensor],
) -> dict[str, float]:
    metrics = evaluate_prediction(model, clips, rollout_horizon=8)
    active_connections = sum(
        layer.edge_count * fraction
        for layer, fraction in zip(
            model.layers,
            metrics.active_edge_fractions,
        )
    )
    return {
        f"{prefix}_mse": metrics.residual_mse,
        f"{prefix}_persistence_gain": metrics.persistence_improvement,
        f"{prefix}_precision": metrics.motion_precision,
        f"{prefix}_recall": metrics.motion_recall,
        f"{prefix}_f1": metrics.motion_f1,
        f"{prefix}_rollout_mse": metrics.rollout_mse,
        f"{prefix}_rollout_persistence_mse": (
            metrics.rollout_persistence_mse
        ),
        f"{prefix}_active_connections": active_connections,
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _completed_keys(path: Path) -> set[tuple[str, int, int, int, bool]]:
    if not path.exists():
        return set()
    with path.open(newline="") as source:
        return {
            (
                row["budget"],
                int(row["clips"]),
                int(row["depth"]),
                int(row.get("hidden_size", 2000)),
                row.get("fan_in_scaled", "False") == "True",
            )
            for row in csv.DictReader(source)
        }


def _existing_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(newline="") as source:
        rows = [dict(row) for row in csv.DictReader(source)]
    for row in rows:
        row.setdefault("hidden_size", "2000")
        row.setdefault("fan_in_scaled", "False")
    return rows


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "data_root",
        type=Path,
        nargs="?",
        default=Path("data/physion-drop/clips"),
    )
    parser.add_argument(
        "--clip-counts",
        type=_integers,
        default=[1, 2, 4, 8, 16],
    )
    parser.add_argument("--depths", type=_integers, default=[1, 2])
    parser.add_argument("--hidden-sizes", type=_integers, default=[2000])
    parser.add_argument(
        "--no-normalize-hidden-active-fan-in",
        action="store_true",
    )
    parser.add_argument("--fixed-observations", type=int, default=10_000)
    parser.add_argument("--observations-per-clip", type=int, default=10_000)
    parser.add_argument("--same-scenario-holdout", type=int, default=4)
    parser.add_argument("--validation-clips", type=int, default=4)
    parser.add_argument("--scenario", type=str, default="all_bowls")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--adapter-pool", type=int, default=4)
    parser.add_argument("--calibration-observations", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/physion_depth_scale_sweep.csv"),
    )
    args = parser.parse_args()

    if args.size % args.adapter_pool:
        raise ValueError("--size must be divisible by --adapter-pool")
    if not args.clip_counts or min(args.clip_counts) < 1:
        raise ValueError("Clip counts must be positive")
    if not args.depths or min(args.depths) < 1:
        raise ValueError("Depths must be positive")
    if not args.hidden_sizes or min(args.hidden_sizes) < 2:
        raise ValueError("Hidden sizes must be at least two")
    if any(hidden_size % 2 for hidden_size in args.hidden_sizes):
        raise ValueError("Hidden sizes must be even")

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    maximum_clips = max(args.clip_counts)
    scenario_clips = load_labeled_split(
        args.data_root,
        "train",
        size=args.size,
        frame_stride=1,
        max_clips=maximum_clips + args.same_scenario_holdout,
        adapter_pool=args.adapter_pool,
        channels=1,
        name_contains=args.scenario,
    )
    required = maximum_clips + args.same_scenario_holdout
    if len(scenario_clips) < required:
        raise ValueError(
            f"Need {required} {args.scenario!r} clips, found "
            f"{len(scenario_clips)}"
        )
    holdout = scenario_clips[
        maximum_clips : maximum_clips + args.same_scenario_holdout
    ]
    validation = load_labeled_split(
        args.data_root,
        "validation",
        size=args.size,
        frame_stride=1,
        max_clips=args.validation_clips,
        adapter_pool=args.adapter_pool,
        channels=1,
    )
    grid_size = args.size // args.adapter_pool
    rows = _existing_rows(args.output)
    completed = _completed_keys(args.output)
    result_cache: dict[
        tuple[int, int, int, int],
        dict[str, object],
    ] = {}

    for clip_count in args.clip_counts:
        training = scenario_clips[:clip_count]
        full_sweep_observations = sum(
            clip.shape[0] - 2 for clip, _ in training
        )
        for depth in args.depths:
            for hidden_size in args.hidden_sizes:
                budgets = (
                    ("fixed_total", args.fixed_observations),
                    (
                        "fixed_per_clip",
                        args.observations_per_clip * clip_count,
                    ),
                )
                for budget_name, observations in budgets:
                    key = (
                        budget_name,
                        clip_count,
                        depth,
                        hidden_size,
                        not args.no_normalize_hidden_active_fan_in,
                    )
                    if key in completed:
                        continue
                    cache_key = (
                        clip_count,
                        depth,
                        hidden_size,
                        observations,
                    )
                    base = result_cache.get(cache_key)
                    if base is None:
                        model = DeepMovingDotPredictor(
                            grid_size=grid_size,
                            channels=1,
                            hidden_size=hidden_size,
                            hidden_layer_count=depth,
                            seed=args.seed,
                            bias_proportional_gain=4.5e-3,
                            bias_integral_gain=4.5e-4,
                            inhibitory_fraction=0.06,
                            local_connectivity_fraction=0.02,
                            local_connectivity_sigma=0.05,
                            local_connectivity_scope="all",
                            bottleneck_fraction=None,
                            minimum_weight=1e-3,
                            pixel_residual_input=True,
                        )
                        pairs = calibration_frame_pairs(
                            training,
                            args.calibration_observations,
                        )
                        if not args.no_normalize_hidden_active_fan_in:
                            model.normalize_initial_active_fan_in(
                                pairs,
                                target_activity=0.10,
                            )
                        else:
                            model.calibrate_biases(
                                pairs,
                                target_activity=0.10,
                            )
                        readout = LayerTapReadout(
                            depth,
                            hidden_size,
                            tap_size=1,
                            seed=args.seed + 10_000,
                        )
                        initial_connections = (
                            model.present_connection_count()
                        )
                        started = perf_counter()
                        train_interleaved(
                            model,
                            readout,
                            training,
                            observations=observations,
                            task_correction_gain=0.0,
                            pruning_interval=1000,
                            pruning_warmup=max(
                                1000,
                                full_sweep_observations,
                            ),
                            minimum_activity_rate=0.001,
                            minimum_weight=1e-3,
                            homeostasis_window=32,
                            homeostasis_bias_reduction=0.1,
                            cumulative_activity_pruning=True,
                            seed=args.seed + 20_000,
                        )
                        base = {
                            "observations": observations,
                            "seconds": perf_counter() - started,
                            "initial_connections": initial_connections,
                            "connections": model.present_connection_count(),
                            "pruned": model.total_pruned,
                            "homeostatic_adjustments": (
                                model.total_homeostatic_adjustments
                            ),
                        }
                        base.update(
                            _metric_columns("train", model, training)
                        )
                        base.update(
                            _metric_columns("holdout", model, holdout)
                        )
                        base.update(
                            _metric_columns(
                                "validation",
                                model,
                                validation,
                            )
                        )
                        result_cache[cache_key] = base

                    row = {
                        "budget": budget_name,
                        "clips": clip_count,
                        "depth": depth,
                        "hidden_size": hidden_size,
                        "fan_in_scaled": (
                            not args.no_normalize_hidden_active_fan_in
                        ),
                        "scenario": args.scenario,
                        **base,
                    }
                    rows.append(row)
                    completed.add(key)
                    _write_rows(args.output, rows)
                    print(
                        f"{budget_name} clips={clip_count} "
                        f"depth={depth} width={hidden_size} "
                        f"observations={observations} "
                        f"train="
                        f"{float(base['train_persistence_gain']):.1%} "
                        f"holdout="
                        f"{float(base['holdout_persistence_gain']):.1%} "
                        f"validation="
                        f"{float(base['validation_persistence_gain']):.1%}",
                        flush=True,
                    )

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
