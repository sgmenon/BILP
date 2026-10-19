"""Staged CPU width/depth sweep for the Physion Drop pilot."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path
from time import perf_counter

import torch

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.physion_contact import (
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
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--widths", type=_integers, default=[96, 192, 384])
    parser.add_argument("--depths", type=_integers, default=[1, 2, 3])
    parser.add_argument("--seeds", type=_integers, default=[3])
    parser.add_argument("--observations", type=int, default=500)
    parser.add_argument("--max-train-clips", type=int, default=16)
    parser.add_argument("--max-validation-clips", type=int, default=8)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument("--task-correction-gain", type=float, default=0.1)
    parser.add_argument("--output-fan-in", type=int, default=10)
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
        max_clips=args.max_train_clips,
    )
    validation = load_labeled_split(
        args.data_root,
        "validation",
        size=args.size,
        frame_stride=args.frame_stride,
        max_clips=args.max_validation_clips,
    )
    rows: list[dict[str, object]] = []
    for depth in args.depths:
        for width in args.widths:
            for seed in args.seeds:
                for adapted in (False, True):
                    connectivity = min(
                        1.0,
                        args.output_fan_in / width,
                    )
                    model = DeepMovingDotPredictor(
                        grid_size=args.size,
                        channels=3,
                        hidden_size=width,
                        hidden_layer_count=depth,
                        seed=seed,
                        inhibitory_fraction=0.06,
                        local_connectivity_fraction=connectivity,
                        local_connectivity_sigma=connectivity,
                        local_connectivity_scope="all",
                        bottleneck_fraction=None,
                    )
                    readout = LayerTapReadout(
                        depth,
                        width,
                        tap_size=args.tap_size,
                        seed=seed + 10_000,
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
