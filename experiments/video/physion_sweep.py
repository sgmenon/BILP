"""Staged CPU width/depth sweep for the Physion Drop pilot."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path
from time import perf_counter

import torch

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.physion_contact import (
    calibration_frame_pairs,
    evaluate_contact,
    evaluate_prediction,
    load_labeled_split,
    train_interleaved,
)
from experiments.video.task_readout import LayerTapReadout


def _integers(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item]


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
    parser.add_argument("--channels", type=int, choices=(1, 3), default=1)
    parser.add_argument(
        "--input-representation",
        choices=("residual", "current"),
        default="residual",
    )
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--widths", type=_integers, default=[96, 192, 384])
    parser.add_argument("--depths", type=_integers, default=[1, 2, 3])
    parser.add_argument("--seeds", type=_integers, default=[3])
    parser.add_argument("--observations", type=int, default=500)
    parser.add_argument("--calibration-observations", type=int, default=256)
    parser.add_argument("--initial-edge-activity", type=float, default=0.05)
    parser.add_argument("--bias-proportional-gain", type=float, default=1.5e-3)
    parser.add_argument("--bias-integral-gain", type=float, default=1.5e-4)
    parser.add_argument("--max-train-clips", type=int, default=16)
    parser.add_argument("--max-validation-clips", type=int, default=8)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument("--task-correction-gain", type=float, default=0.1)
    parser.add_argument("--local-connectivity", type=float, default=0.02)
    parser.add_argument("--local-connectivity-sigma", type=float, default=0.05)
    parser.add_argument(
        "--local-connectivity-scope",
        choices=("all", "hidden"),
        default="all",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/physion_scale_sweep.csv"),
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    train = load_labeled_split(
        args.data_root,
        "train",
        size=args.size,
        frame_stride=args.frame_stride,
        adapter_pool=args.adapter_pool,
        channels=args.channels,
        max_clips=args.max_train_clips,
    )
    validation = load_labeled_split(
        args.data_root,
        "validation",
        size=args.size,
        frame_stride=args.frame_stride,
        adapter_pool=args.adapter_pool,
        channels=args.channels,
        max_clips=args.max_validation_clips,
    )
    if args.size % args.adapter_pool:
        raise ValueError("--size must be divisible by --adapter-pool")
    adapted_size = args.size // args.adapter_pool
    rows: list[dict[str, object]] = []
    for depth in args.depths:
        for width in args.widths:
            for seed in args.seeds:
                for adapted in (False, True):
                    model = DeepMovingDotPredictor(
                        grid_size=adapted_size,
                        channels=args.channels,
                        hidden_size=width,
                        hidden_layer_count=depth,
                        seed=seed,
                        bias_proportional_gain=args.bias_proportional_gain,
                        bias_integral_gain=args.bias_integral_gain,
                        inhibitory_fraction=0.06,
                        local_connectivity_fraction=args.local_connectivity,
                        local_connectivity_sigma=args.local_connectivity_sigma,
                        local_connectivity_scope=args.local_connectivity_scope,
                        bottleneck_fraction=None,
                        pixel_residual_input=(
                            args.input_representation == "residual"
                        ),
                        current_frame_input=(
                            args.input_representation == "current"
                        ),
                    )
                    readout = LayerTapReadout(
                        depth,
                        width,
                        tap_size=args.tap_size,
                        seed=seed + 10_000,
                    )
                    pairs = calibration_frame_pairs(
                        train,
                        args.calibration_observations,
                    )
                    if pairs:
                        model.calibrate_biases(
                            pairs,
                            target_activity=args.initial_edge_activity,
                        )
                    started = perf_counter()
                    train_interleaved(
                        model,
                        readout,
                        train,
                        observations=args.observations,
                        task_correction_gain=args.task_correction_gain,
                        update_trunk_from_task=adapted,
                        seed=seed + 20_000,
                    )
                    elapsed = perf_counter() - started
                    contact = evaluate_contact(model, readout, validation)
                    prediction = evaluate_prediction(
                        model,
                        validation,
                        rollout_horizon=8,
                    )
                    row = {
                        "depth": depth,
                        "width": width,
                        "seed": seed,
                        "adapted": adapted,
                        "observations": args.observations,
                        "seconds": elapsed,
                        "observations_per_second": (
                            args.observations / elapsed
                        ),
                        "contact_accuracy": contact.accuracy,
                        "contact_recall": contact.contact_accuracy,
                        "no_contact_recall": contact.no_contact_accuracy,
                        "residual_mse": prediction.residual_mse,
                        "persistence_gain": (
                            prediction.persistence_improvement
                        ),
                        "rollout_mse": prediction.rollout_mse,
                        "rollout_persistence_mse": (
                            prediction.rollout_persistence_mse
                        ),
                        "trunk_connections": (
                            model.present_connection_count()
                        ),
                        "task_connections": (
                            readout.present_connection_count()
                        ),
                    }
                    rows.append(row)
                    print(
                        f"depth={depth} width={width} seed={seed} "
                        f"adapted={adapted} contact={contact.accuracy:.1%} "
                        f"gain={prediction.persistence_improvement:.1%} "
                        f"seconds={elapsed:.1f}"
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
