"""Expensive per-clip structural compression probe for the Physion trunk."""

from __future__ import annotations

import csv
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    square_hidden_sides,
)
from experiments.video.physion_contact import (
    LabeledTensor,
    calibration_frame_pairs,
    evaluate_prediction,
    load_labeled_split,
)


@dataclass(frozen=True)
class CompressionResult:
    neurons_before: int
    active_neurons: int
    neurons_after: int
    inactive_pruned: int
    coactive_collapsed: int
    connections_before: int
    connections_after: int


def build_model(
    *,
    grid_size: int,
    hidden_size: int,
    seed: int,
) -> DeepMovingDotPredictor:
    """Build the current one-layer grayscale Physion baseline."""
    hidden_sides = square_hidden_sides(hidden_size, 1)
    return DeepMovingDotPredictor(
        grid_size=grid_size,
        channels=1,
        hidden_size=hidden_size,
        hidden_layer_count=1,
        hidden_spatial_sides=hidden_sides,
        seed=seed,
        bias_proportional_gain=4.5e-3,
        bias_integral_gain=4.5e-4,
        inhibitory_fraction=0.06,
        local_connectivity_fraction=0.02,
        local_connectivity_sigma=0.05,
        local_connectivity_scope="all",
        minimum_weight=1e-3,
        pixel_residual_input=True,
    )


def train_one_sweep(
    model: DeepMovingDotPredictor,
    clip: Tensor,
    *,
    homeostasis_window: int,
    homeostasis_gain: float,
    homeostasis_deadband: float,
    homeostasis_ema_gain: float,
) -> Tensor:
    """Train once through a clip and return hidden firing masks by frame."""
    device_clip = clip.to(model.device)
    model.begin_scene()
    model.prime_state(device_clip[0])
    activity: list[Tensor] = []
    for frame_index in range(1, device_clip.shape[0] - 1):
        current = device_clip[frame_index]
        following = device_clip[frame_index + 1]
        record = model.forward(current)
        activity.append(record.hidden[0] > 0)
        model.correct(record, following - current)
    if homeostasis_window > 0:
        first_probe = max(1, clip.shape[0] - 1 - homeostasis_window)
        frame_pairs = [
            (device_clip[index - 1], device_clip[index])
            for index in range(first_probe, device_clip.shape[0] - 1)
        ]
        model.apply_homeostatic_probe(
            frame_pairs,
            adjustment_gain=homeostasis_gain,
            deadband=homeostasis_deadband,
            ema_gain=homeostasis_ema_gain,
        )
    if not activity:
        raise ValueError("A sweep needs at least three clip frames")
    return torch.stack(activity)


def _coactive_groups(
    activity: Tensor,
    inhibitory: Tensor,
) -> tuple[list[list[int]], int]:
    """Group active same-sign neurons with identical per-frame firing masks."""
    active = activity.any(dim=0)
    packed = np.packbits(
        activity.detach().cpu().numpy(),
        axis=0,
    )
    grouped: dict[tuple[bool, bytes], list[int]] = {}
    for neuron in active.nonzero(as_tuple=False).flatten().tolist():
        signature = packed[:, neuron].tobytes()
        key = (bool(inhibitory[neuron].item()), signature)
        grouped.setdefault(key, []).append(neuron)
    groups = sorted(grouped.values(), key=lambda group: group[0])
    return groups, int(active.sum().item())


def _aggregate_layer(
    model: DeepMovingDotPredictor,
    layer_index: int,
    new_source_index: Tensor,
    new_target_index: Tensor,
    *,
    source_count: int,
    target_count: int,
) -> None:
    """Combine duplicate edge pairs with the experiment's additive heuristic."""
    layer = model.layers[layer_index]
    key = new_target_index * source_count + new_source_index
    unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
    edge_count = unique.numel()
    weight = layer.weight.new_zeros(edge_count)
    weighted_bias = layer.bias.new_zeros(edge_count)
    weighted_scale = layer.weight.new_zeros(edge_count)
    weighted_integral = layer.weight.new_zeros(edge_count)
    weight.scatter_add_(0, inverse, layer.weight)
    weighted_bias.scatter_add_(0, inverse, layer.weight * layer.bias)
    weighted_scale.scatter_add_(
        0,
        inverse,
        layer.weight * model.connection_update_scale[layer_index],
    )
    weighted_integral.scatter_add_(
        0,
        inverse,
        layer.weight * model.bias_controllers[layer_index].integral,
    )
    denominator = weight.clamp_min(1e-12)

    corrected = torch.zeros(
        edge_count,
        dtype=torch.int64,
        device=model.device,
    )
    corrected.scatter_add_(
        0,
        inverse,
        model.corrected_edges[layer_index].to(torch.int64),
    )
    scene_active = torch.zeros_like(corrected)
    scene_active.scatter_add_(
        0,
        inverse,
        model.scene_active_edges[layer_index].to(torch.int64),
    )

    layer.source_count = source_count
    layer.target_count = target_count
    layer.source_index = unique.remainder(source_count)
    layer.target_index = torch.div(
        unique,
        source_count,
        rounding_mode="floor",
    )
    layer.weight = weight
    layer.bias = weighted_bias / denominator
    model.connection_update_scale[layer_index] = weighted_scale / denominator
    model.bias_controllers[layer_index].integral = weighted_integral / denominator
    model.corrected_edges[layer_index] = corrected > 0
    model.scene_active_edges[layer_index] = scene_active > 0
    if layer_index < model.output_layer_index:
        model.homeostatic_target_activity[layer_index] = torch.zeros(
            target_count,
            dtype=layer.weight.dtype,
            device=model.device,
        )
        model.homeostatic_activity_ema[layer_index] = torch.zeros(
            target_count,
            dtype=layer.weight.dtype,
            device=model.device,
        )
    model.activity_counts[layer_index] = torch.zeros(
        edge_count,
        dtype=torch.int64,
        device=model.device,
    )
    model.initial_weight[layer_index] = layer.weight.clone()
    model.initial_bias[layer_index] = layer.bias.clone()


def compress_last_sweep(
    model: DeepMovingDotPredictor,
    activity: Tensor,
) -> CompressionResult:
    """Prune sweep-silent neurons and heuristically fold exact co-firers."""
    if (
        model.hidden_layer_count != 1
        or not model.direct_first_hidden
        or len(model.layers) != 2
    ):
        raise ValueError("The compression probe supports one direct hidden layer only")
    if activity.ndim != 2 or activity.shape[1] != model.hidden_size:
        raise ValueError("Activity must be frames by current hidden neurons")

    neurons_before = model.hidden_size
    connections_before = model.present_connection_count()
    groups, active_neurons = _coactive_groups(
        activity,
        model.hidden_inhibitory[0],
    )
    if not groups:
        raise ValueError("Compression removed every hidden neuron")

    old_to_new = torch.full(
        (neurons_before,),
        -1,
        dtype=torch.long,
        device=model.device,
    )
    representatives: list[int] = []
    for new_index, group in enumerate(groups):
        old_to_new[group] = new_index
        representatives.append(group[0])
    neurons_after = len(groups)

    incoming = model.layers[0]
    incoming_keep = old_to_new[incoming.target_index] >= 0
    _filter_model_edges(model, 0, incoming_keep)
    incoming = model.layers[0]
    _aggregate_layer(
        model,
        0,
        incoming.source_index,
        old_to_new[incoming.target_index],
        source_count=incoming.source_count,
        target_count=neurons_after,
    )

    outgoing = model.layers[1]
    outgoing_keep = old_to_new[outgoing.source_index] >= 0
    _filter_model_edges(model, 1, outgoing_keep)
    outgoing = model.layers[1]
    _aggregate_layer(
        model,
        1,
        old_to_new[outgoing.source_index],
        outgoing.target_index,
        source_count=neurons_after,
        target_count=outgoing.target_count,
    )

    representative_index = torch.tensor(
        representatives,
        dtype=torch.long,
        device=model.device,
    )
    new_inhibitory = model.hidden_inhibitory[0][representative_index]
    model.hidden_inhibitory = (new_inhibitory,)
    model.hidden_output_sign = (
        torch.where(
            new_inhibitory,
            -torch.ones(
                neurons_after,
                dtype=model.layers[0].weight.dtype,
                device=model.device,
            ),
            torch.ones(
                neurons_after,
                dtype=model.layers[0].weight.dtype,
                device=model.device,
            ),
        ),
    )
    model.hidden_size = neurons_after
    model.first_raw_size = neurons_after
    model.previous_first_raw = model.previous_first_raw.new_zeros(neurons_after)
    model.activity_observations = 0

    return CompressionResult(
        neurons_before=neurons_before,
        active_neurons=active_neurons,
        neurons_after=neurons_after,
        inactive_pruned=neurons_before - active_neurons,
        coactive_collapsed=active_neurons - neurons_after,
        connections_before=connections_before,
        connections_after=model.present_connection_count(),
    )


def _filter_model_edges(
    model: DeepMovingDotPredictor,
    layer_index: int,
    keep: Tensor,
) -> None:
    """Filter every piece of per-edge state in lockstep."""
    model.layers[layer_index].filter_edges(keep)
    model.bias_controllers[layer_index].filter_connections(keep)
    model.connection_update_scale[layer_index] = model.connection_update_scale[
        layer_index
    ][keep]
    model.initial_weight[layer_index] = model.initial_weight[layer_index][keep]
    model.initial_bias[layer_index] = model.initial_bias[layer_index][keep]
    model.activity_counts[layer_index] = model.activity_counts[layer_index][keep]
    model.corrected_edges[layer_index] = model.corrected_edges[layer_index][keep]
    model.scene_active_edges[layer_index] = model.scene_active_edges[layer_index][keep]


def _active_connections_per_frame(
    model: DeepMovingDotPredictor,
    fractions: tuple[float, ...],
) -> float:
    return sum(
        layer.edge_count * fraction for layer, fraction in zip(model.layers, fractions)
    )


def _metric_columns(
    prefix: str,
    model: DeepMovingDotPredictor,
    clips: list[LabeledTensor],
) -> dict[str, float]:
    metrics = evaluate_prediction(model, clips, rollout_horizon=8)
    return {
        f"{prefix}_mse": metrics.residual_mse,
        f"{prefix}_persistence_gain": metrics.persistence_improvement,
        f"{prefix}_f1": metrics.motion_f1,
        f"{prefix}_rollout_mse": metrics.rollout_mse,
        f"{prefix}_active_connections": _active_connections_per_frame(
            model,
            metrics.active_edge_fractions,
        ),
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "data_root",
        type=Path,
        nargs="?",
        default=Path("data/physion-drop/clips"),
    )
    parser.add_argument("--clips", type=int, default=10)
    parser.add_argument("--validation-clips", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=10)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--adapter-pool", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=2000)
    parser.add_argument("--calibration-observations", type=int, default=256)
    parser.add_argument("--homeostasis-window", type=int, default=32)
    parser.add_argument("--homeostasis-gain", type=float, default=0.001)
    parser.add_argument("--homeostasis-deadband", type=float, default=0.02)
    parser.add_argument("--homeostasis-ema-gain", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/physion_clip_sweep_compression.csv"),
    )
    args = parser.parse_args()

    if args.size % args.adapter_pool:
        raise ValueError("--size must be divisible by --adapter-pool")
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    training = load_labeled_split(
        args.data_root,
        "train",
        size=args.size,
        frame_stride=1,
        max_clips=args.clips,
        adapter_pool=args.adapter_pool,
        channels=1,
    )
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
    rows: list[dict[str, object]] = []

    for clip_index, labeled_clip in enumerate(training):
        clip = labeled_clip[0]
        pairs = calibration_frame_pairs(
            [labeled_clip],
            args.calibration_observations,
        )
        compressed = build_model(
            grid_size=grid_size,
            hidden_size=args.hidden_size,
            seed=args.seed,
        )
        control = build_model(
            grid_size=grid_size,
            hidden_size=args.hidden_size,
            seed=args.seed,
        )
        compressed.calibrate_biases(pairs, target_activity=0.10)
        control.calibrate_biases(pairs, target_activity=0.10)

        for sweep in range(1, args.sweeps + 1):
            compressed_activity = train_one_sweep(
                compressed,
                clip,
                homeostasis_window=args.homeostasis_window,
                homeostasis_gain=args.homeostasis_gain,
                homeostasis_deadband=args.homeostasis_deadband,
                homeostasis_ema_gain=args.homeostasis_ema_gain,
            )
            control_activity = train_one_sweep(
                control,
                clip,
                homeostasis_window=args.homeostasis_window,
                homeostasis_gain=args.homeostasis_gain,
                homeostasis_deadband=args.homeostasis_deadband,
                homeostasis_ema_gain=args.homeostasis_ema_gain,
            )
            before = _metric_columns(
                "train",
                compressed,
                [labeled_clip],
            )
            before.update(_metric_columns("validation", compressed, validation))
            result = compress_last_sweep(compressed, compressed_activity)
            after = _metric_columns(
                "train",
                compressed,
                [labeled_clip],
            )
            after.update(_metric_columns("validation", compressed, validation))
            control_metrics = _metric_columns(
                "train",
                control,
                [labeled_clip],
            )
            control_metrics.update(_metric_columns("validation", control, validation))

            common = {
                "clip": clip_index,
                "sweep": sweep,
                "frames": clip.shape[0],
                "mean_active_neurons": float(
                    compressed_activity.sum(dim=1).float().mean().item()
                ),
                "control_active_neurons": int(control_activity.any(dim=0).sum().item()),
                "neurons_before": result.neurons_before,
                "active_neurons": result.active_neurons,
                "neurons_after": result.neurons_after,
                "inactive_pruned": result.inactive_pruned,
                "coactive_collapsed": result.coactive_collapsed,
                "connections_before": result.connections_before,
                "connections_after": result.connections_after,
            }
            for phase, metrics in (
                ("before", before),
                ("after", after),
                ("control", control_metrics),
            ):
                row = {**common, "phase": phase, **metrics}
                rows.append(row)
            _write_rows(args.output, rows)
            print(
                f"clip={clip_index} sweep={sweep} "
                f"neurons={result.neurons_before}->{result.neurons_after} "
                f"inactive={result.inactive_pruned} "
                f"collapsed={result.coactive_collapsed} "
                f"train-gain={after['train_persistence_gain']:.1%} "
                f"validation-gain={after['validation_persistence_gain']:.1%}",
                flush=True,
            )

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
