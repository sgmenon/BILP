"""CPU-first Physion Drop prediction and contact-learning pilot."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.video.data import load_clip
from experiments.video.physion_data import load_manifest
from experiments.video.prediction import (
    VideoMetrics,
    evaluate_video,
    resolve_device,
    save_one_step_prediction_preview,
)
from experiments.video.spatial_adapter import spatially_pool_clip
from experiments.video.task_readout import LayerTapReadout

LabeledTensor = tuple[Tensor, bool]


@dataclass(frozen=True)
class ContactMetrics:
    accuracy: float
    contact_accuracy: float
    no_contact_accuracy: float
    examples: int


def task_frame_indices(frame_count: int, samples: int = 4) -> set[int]:
    """Choose evenly spaced current-frame indices from an observed clip."""
    if frame_count < 3:
        raise ValueError("A clip needs at least three frames")
    available = torch.arange(1, frame_count - 1)
    count = min(samples, available.numel())
    offsets = torch.linspace(0, available.numel() - 1, count).round().long()
    return {int(available[offset].item()) for offset in offsets}


def calibration_frame_pairs(
    clips: list[LabeledTensor],
    maximum_pairs: int,
) -> list[tuple[Tensor, Tensor]]:
    """Sample frame pairs evenly across the available training clips."""
    if maximum_pairs < 1 or not clips:
        return []
    pairs: list[tuple[Tensor, Tensor]] = []
    pairs_per_clip = max(1, maximum_pairs // len(clips))
    for clip, _ in clips:
        available = clip.shape[0] - 1
        count = min(pairs_per_clip, available)
        indices = torch.linspace(0, available - 1, count).round().long()
        pairs.extend((clip[index], clip[index + 1]) for index in indices.tolist())
    return pairs[:maximum_pairs]


def balanced_subset(
    clips: list[LabeledTensor],
    max_clips: int | None,
) -> list[LabeledTensor]:
    """Select an interleaved, approximately balanced prefix."""
    if max_clips is None:
        return clips
    contact = [clip for clip in clips if clip[1]]
    no_contact = [clip for clip in clips if not clip[1]]
    contact_count = min(len(contact), (max_clips + 1) // 2)
    no_contact_count = min(len(no_contact), max_clips // 2)
    selected: list[LabeledTensor] = []
    for index in range(max(contact_count, no_contact_count)):
        if index < contact_count:
            selected.append(contact[index])
        if index < no_contact_count:
            selected.append(no_contact[index])
    if len(selected) < max_clips:
        needed = max_clips - len(selected)
        selected.extend(contact[contact_count : contact_count + needed])
    if len(selected) < max_clips:
        needed = max_clips - len(selected)
        selected.extend(no_contact[no_contact_count : no_contact_count + needed])
    return selected


def load_labeled_split(
    root: Path,
    split: str,
    *,
    size: int,
    frame_stride: int,
    max_clips: int | None,
    adapter_pool: int = 1,
    channels: int = 3,
    name_contains: str | None = None,
) -> list[LabeledTensor]:
    clips = load_manifest(root, split)
    if name_contains is not None:
        clips = [clip for clip in clips if name_contains in clip.name]
    if max_clips is not None:
        contact = [clip for clip in clips if clip.contact]
        no_contact = [clip for clip in clips if not clip.contact]
        contact_count = min(len(contact), (max_clips + 1) // 2)
        no_contact_count = min(len(no_contact), max_clips // 2)
        clips = []
        for index in range(max(contact_count, no_contact_count)):
            if index < contact_count:
                clips.append(contact[index])
            if index < no_contact_count:
                clips.append(no_contact[index])
        if len(clips) < max_clips:
            needed = max_clips - len(clips)
            clips.extend(contact[contact_count : contact_count + needed])
        if len(clips) < max_clips:
            needed = max_clips - len(clips)
            clips.extend(no_contact[no_contact_count : no_contact_count + needed])
    return [
        (
            spatially_pool_clip(
                load_clip(
                    clip.directory,
                    size=size,
                    channels=channels,
                    frame_stride=frame_stride,
                ),
                adapter_pool,
            ),
            clip.contact,
        )
        for clip in clips
    ]


def train_interleaved(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    clips: list[LabeledTensor],
    *,
    observations: int,
    task_samples: int = 4,
    task_correction_gain: float = 0.1,
    update_trunk_from_task: bool = True,
    pruning_interval: int | None = None,
    pruning_warmup: int = 0,
    minimum_activity_rate: float = 0.0,
    minimum_weight: float = 0.0,
    homeostasis_window: int = 0,
    homeostasis_gain: float = 0.001,
    homeostasis_deadband: float = 0.02,
    homeostasis_ema_gain: float = 0.1,
    cumulative_activity_pruning: bool = False,
    seed: int = 17,
    progress_interval: int | None = None,
    progress_callback: Callable[[int], None] | None = None,
) -> None:
    if not clips:
        raise ValueError("At least one labeled clip is required")
    generator = torch.Generator().manual_seed(seed)
    observation = 0
    while observation < observations:
        order = torch.randperm(len(clips), generator=generator).tolist()
        for clip_index in order:
            cpu_clip, contact = clips[clip_index]
            clip = cpu_clip.to(model.device)
            model.begin_scene()
            model.prime_state(clip[0])
            task_indices = (
                task_frame_indices(
                    clip.shape[0],
                    samples=task_samples,
                )
                if task_correction_gain > 0
                else set()
            )
            for frame_index in range(1, clip.shape[0] - 1):
                current = clip[frame_index]
                following = clip[frame_index + 1]
                record = model.forward(current)
                if frame_index in task_indices:
                    readout.correct_model(
                        model,
                        record,
                        contact=contact,
                        correction_gain=task_correction_gain,
                        update_trunk=update_trunk_from_task,
                    )
                model.correct(record, following - current)
                observation += 1
                if (
                    pruning_interval is not None
                    and observation >= pruning_warmup
                    and observation % pruning_interval == 0
                ):
                    if homeostasis_window > 0:
                        first_probe = max(
                            1,
                            frame_index - homeostasis_window + 1,
                        )
                        frame_pairs = [
                            (clip[index - 1], clip[index])
                            for index in range(
                                first_probe,
                                frame_index + 1,
                            )
                        ]
                        model.apply_homeostatic_probe(
                            frame_pairs,
                            adjustment_gain=homeostasis_gain,
                            deadband=homeostasis_deadband,
                            ema_gain=homeostasis_ema_gain,
                        )
                    model.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                        reset_activity=not cumulative_activity_pruning,
                    )
                    readout.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                    )
                if (
                    progress_interval is not None
                    and progress_callback is not None
                    and observation % progress_interval == 0
                ):
                    progress_callback(observation)
                if observation >= observations:
                    return


def evaluate_contact(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    clips: list[LabeledTensor],
    *,
    task_samples: int = 4,
) -> ContactMetrics:
    saved_state = model.previous_first_raw.clone()
    saved_input_frame = model.previous_input_frame.clone()
    correct = {False: 0, True: 0}
    totals = {False: 0, True: 0}
    try:
        for cpu_clip, contact in clips:
            clip = cpu_clip.to(model.device)
            model.prime_state(clip[0])
            indices = task_frame_indices(clip.shape[0], samples=task_samples)
            scores: list[Tensor] = []
            for frame_index in range(1, clip.shape[0] - 1):
                record = model.forward(clip[frame_index])
                if frame_index in indices:
                    scores.append(readout.forward(record.hidden).output)
            mean_score = torch.stack(scores).mean(dim=0)
            predicted_contact = int(mean_score.argmax().item()) == 0
            totals[contact] += 1
            correct[contact] += int(predicted_contact == contact)
    finally:
        model.previous_first_raw = saved_state
        model.previous_input_frame = saved_input_frame
    examples = sum(totals.values())
    return ContactMetrics(
        accuracy=sum(correct.values()) / examples,
        contact_accuracy=correct[True] / max(totals[True], 1),
        no_contact_accuracy=correct[False] / max(totals[False], 1),
        examples=examples,
    )


def evaluate_prediction(
    model: DeepMovingDotPredictor,
    clips: list[LabeledTensor],
    *,
    rollout_horizon: int,
) -> VideoMetrics:
    return evaluate_video(
        model,
        [clip for clip, _ in clips],
        rollout_horizon=rollout_horizon,
    )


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
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--max-train-clips", type=int, default=None)
    parser.add_argument("--max-validation-clips", type=int, default=None)
    parser.add_argument("--same-scenario-holdout", type=int, default=0)
    parser.add_argument("--observations", type=int, default=10000)
    parser.add_argument("--calibration-observations", type=int, default=256)
    parser.add_argument("--initial-edge-activity", type=float, default=0.10)
    parser.add_argument(
        "--no-normalize-hidden-active-fan-in",
        action="store_true",
    )
    parser.add_argument("--bias-proportional-gain", type=float, default=4.5e-3)
    parser.add_argument("--bias-integral-gain", type=float, default=4.5e-4)
    parser.add_argument("--hidden-size", type=int, default=2000)
    parser.add_argument("--hidden-layers", type=int, default=1)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument("--task-samples", type=int, default=4)
    parser.add_argument("--task-correction-gain", type=float, default=0.0)
    parser.add_argument("--update-trunk-from-task", action="store_true")
    parser.add_argument("--local-connectivity", type=float, default=0.02)
    parser.add_argument("--local-connectivity-sigma", type=float, default=0.05)
    parser.add_argument(
        "--local-connectivity-scope",
        choices=("all", "hidden"),
        default="all",
    )
    parser.add_argument("--inhibitory-fraction", type=float, default=0.06)
    parser.add_argument("--pruning-interval", type=int, default=1000)
    parser.add_argument("--pruning-warmup", type=int, default=1000)
    parser.add_argument("--minimum-activity-rate", type=float, default=0.001)
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--homeostasis-window", type=int, default=32)
    parser.add_argument("--homeostasis-gain", type=float, default=0.001)
    parser.add_argument("--homeostasis-deadband", type=float, default=0.02)
    parser.add_argument("--homeostasis-ema-gain", type=float, default=0.1)
    parser.add_argument("--rollout-horizon", type=int, default=8)
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--progress-validation-clips", type=int, default=8)
    parser.add_argument("--prediction-preview", type=Path)
    parser.add_argument("--prediction-preview-clip", type=int, default=0)
    parser.add_argument("--prediction-preview-stride", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    requested_training_clips = (
        args.max_train_clips + args.same_scenario_holdout
        if args.max_train_clips is not None and args.same_scenario_holdout > 0
        else args.max_train_clips
    )
    loaded_training = load_labeled_split(
        args.data_root,
        "train",
        size=args.size,
        frame_stride=args.frame_stride,
        max_clips=requested_training_clips,
        adapter_pool=args.adapter_pool,
        channels=args.channels,
        name_contains=args.scenario,
    )
    if args.same_scenario_holdout > 0:
        if len(loaded_training) <= args.same_scenario_holdout:
            raise ValueError("Not enough clips for the same-scenario holdout")
        if args.max_train_clips is None:
            split = len(loaded_training) - args.same_scenario_holdout
        else:
            split = args.max_train_clips
        train = loaded_training[:split]
        validation = loaded_training[split : split + args.same_scenario_holdout]
    else:
        train = loaded_training
        validation = load_labeled_split(
            args.data_root,
            "validation",
            size=args.size,
            frame_stride=args.frame_stride,
            max_clips=args.max_validation_clips,
            adapter_pool=args.adapter_pool,
            channels=args.channels,
        )
    print(
        f"Data split: training={len(train)} validation={len(validation)} "
        f"scenario={args.scenario or 'all'} "
        f"same-scenario={args.same_scenario_holdout > 0}",
        flush=True,
    )
    if args.size % args.adapter_pool:
        raise ValueError("--size must be divisible by --adapter-pool")
    adapted_size = args.size // args.adapter_pool
    model = DeepMovingDotPredictor(
        grid_size=adapted_size,
        channels=args.channels,
        hidden_size=args.hidden_size,
        hidden_layer_count=args.hidden_layers,
        seed=args.seed,
        bias_proportional_gain=args.bias_proportional_gain,
        bias_integral_gain=args.bias_integral_gain,
        inhibitory_fraction=args.inhibitory_fraction,
        local_connectivity_fraction=args.local_connectivity,
        local_connectivity_sigma=args.local_connectivity_sigma,
        local_connectivity_scope=args.local_connectivity_scope,
        bottleneck_fraction=None,
        minimum_weight=args.minimum_weight,
        pixel_residual_input=args.input_representation == "residual",
        current_frame_input=args.input_representation == "current",
    ).to(device)
    readout = LayerTapReadout(
        args.hidden_layers,
        args.hidden_size,
        tap_size=args.tap_size,
        seed=args.seed + 10_000,
    ).to(device)
    calibration_pairs = calibration_frame_pairs(
        train,
        args.calibration_observations,
    )
    if calibration_pairs:
        if args.no_normalize_hidden_active_fan_in:
            thresholds = model.calibrate_biases(
                calibration_pairs,
                target_activity=args.initial_edge_activity,
            )
            print(
                "Calibrated median source thresholds: "
                + ", ".join(f"{value:.6f}" for value in thresholds),
                flush=True,
            )
        else:
            active_fan_in = model.normalize_initial_active_fan_in(
                calibration_pairs,
                target_activity=args.initial_edge_activity,
            )
            print(
                "Initial active fan-in: "
                + ", ".join(f"{value:.2f}" for value in active_fan_in),
                flush=True,
            )
    progress_validation = balanced_subset(
        validation,
        args.progress_validation_clips,
    )

    def print_layer_diagnostics(
        active_edge_fractions: tuple[float, ...],
        active_neuron_fractions: tuple[float, ...],
    ) -> None:
        for index, (weights, active_edges, active_neurons) in enumerate(
            zip(
                model.layer_weight_diagnostics(),
                active_edge_fractions,
                active_neuron_fractions,
            )
        ):
            print(
                f"           layer {index}: "
                f"edges-active={active_edges:.1%} "
                f"neurons-active={active_neurons:.1%} "
                f"weights-up={weights.increased_fraction:.1%} "
                f"weights-down={weights.decreased_fraction:.1%} "
                f"mean-|dw|={weights.mean_absolute_change:.6f} "
                f"bias-up={weights.bias_increased_fraction:.1%} "
                f"bias-down={weights.bias_decreased_fraction:.1%} "
                f"mean-|db|={weights.mean_absolute_bias_change:.6f} "
                f"w10/50/90={weights.weight_p10:.4f}/"
                f"{weights.weight_median:.4f}/{weights.weight_p90:.4f}",
                flush=True,
            )

    def report_progress(observation: int) -> None:
        frame_metrics = evaluate_prediction(
            model,
            progress_validation,
            rollout_horizon=args.rollout_horizon,
        )
        task_summary = ""
        if args.task_correction_gain > 0:
            contact_metrics = evaluate_contact(
                model,
                readout,
                progress_validation,
                task_samples=args.task_samples,
            )
            task_summary = (
                f"label={contact_metrics.accuracy:.1%} "
                f"contact={contact_metrics.contact_accuracy:.1%} "
                f"no-contact={contact_metrics.no_contact_accuracy:.1%} | "
            )
        task_connections = (
            f" task={readout.present_connection_count()}"
            if args.task_correction_gain > 0
            else ""
        )
        print(
            f"{observation:>8} observations | "
            f"{task_summary}"
            f"motion-p/r/f1={frame_metrics.motion_precision:.1%}/"
            f"{frame_metrics.motion_recall:.1%}/"
            f"{frame_metrics.motion_f1:.1%} "
            f"mse={frame_metrics.residual_mse:.6f} "
            f"(persistence={frame_metrics.persistence_mse:.6f}) | "
            f"trunk={model.present_connection_count()} "
            f"trunk-zero={model.zero_weight_connection_count()} "
            f"trunk-pruned={model.total_pruned} "
            f"homeostatic={model.total_homeostatic_adjustments}"
            f"{task_connections}",
            flush=True,
        )
        print_layer_diagnostics(
            frame_metrics.active_edge_fractions,
            frame_metrics.active_neuron_fractions,
        )

    started = perf_counter()
    train_interleaved(
        model,
        readout,
        train,
        observations=args.observations,
        task_samples=args.task_samples,
        task_correction_gain=args.task_correction_gain,
        update_trunk_from_task=args.update_trunk_from_task,
        pruning_interval=args.pruning_interval,
        pruning_warmup=args.pruning_warmup,
        minimum_activity_rate=args.minimum_activity_rate,
        minimum_weight=args.minimum_weight,
        homeostasis_window=args.homeostasis_window,
        homeostasis_gain=args.homeostasis_gain,
        homeostasis_deadband=args.homeostasis_deadband,
        homeostasis_ema_gain=args.homeostasis_ema_gain,
        cumulative_activity_pruning=True,
        seed=args.seed + 20_000,
        progress_interval=(
            args.progress_interval if args.progress_interval > 0 else None
        ),
        progress_callback=report_progress,
    )
    elapsed = perf_counter() - started
    if args.prediction_preview is not None:
        if not 0 <= args.prediction_preview_clip < len(train):
            raise ValueError("--prediction-preview-clip is out of range")
        save_one_step_prediction_preview(
            model,
            train[args.prediction_preview_clip][0],
            args.prediction_preview,
            frame_stride=args.prediction_preview_stride,
        )
        print(f"Prediction preview:     {args.prediction_preview}")
    contact = (
        evaluate_contact(
            model,
            readout,
            validation,
            task_samples=args.task_samples,
        )
        if args.task_correction_gain > 0
        else None
    )
    prediction = evaluate_prediction(
        model,
        validation,
        rollout_horizon=args.rollout_horizon,
    )
    print(f"Training seconds:       {elapsed:.2f}")
    print(f"Observations/second:    {args.observations / elapsed:.2f}")
    if contact is not None:
        print(f"Contact accuracy:       {contact.accuracy:.1%}")
        print(f"  Contact recall:       {contact.contact_accuracy:.1%}")
        print(f"  No-contact recall:    {contact.no_contact_accuracy:.1%}")
    else:
        print("Task readout:           disabled")
    print(f"Motion precision:       {prediction.motion_precision:.1%}")
    print(f"Motion recall:          {prediction.motion_recall:.1%}")
    print(f"Motion F1:              {prediction.motion_f1:.1%}")
    print(f"Residual MSE:           {prediction.residual_mse:.6f}")
    print(f"Persistence gain:       {prediction.persistence_improvement:.1%}")
    print(f"Rollout MSE:            {prediction.rollout_mse:.6f}")
    print(f"Rollout persistence:    {prediction.rollout_persistence_mse:.6f}")
    print(f"Trunk connections:      {model.present_connection_count()}")
    print(f"Trunk zero-gain:        {model.zero_weight_connection_count()}")
    print(f"Trunk pruned:           {model.total_pruned}")
    print_layer_diagnostics(
        prediction.active_edge_fractions,
        prediction.active_neuron_fractions,
    )
    if contact is not None:
        print(f"Task connections:       {readout.present_connection_count()}")
        print(f"Task pruned:            {readout.total_pruned}")


if __name__ == "__main__":
    main()
