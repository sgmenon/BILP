"""CPU-first Physion Drop prediction and contact-learning pilot."""

from __future__ import annotations

from argparse import ArgumentParser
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
)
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


def load_labeled_split(
    root: Path,
    split: str,
    *,
    size: int,
    frame_stride: int,
    max_clips: int | None,
) -> list[LabeledTensor]:
    clips = load_manifest(root, split)
    if max_clips is not None:
        contact = [clip for clip in clips if clip.contact]
        no_contact = [clip for clip in clips if not clip.contact]
        contact_count = min(len(contact), (max_clips + 1) // 2)
        no_contact_count = min(len(no_contact), max_clips // 2)
        clips = [
            item
            for pair in zip(
                contact[:contact_count],
                no_contact[:no_contact_count],
            )
            for item in pair
        ]
        if len(clips) < max_clips:
            clips.extend(contact[contact_count:max_clips - len(clips)])
        if len(clips) < max_clips:
            clips.extend(no_contact[no_contact_count:max_clips - len(clips)])
    return [
        (
            load_clip(
                clip.directory,
                size=size,
                channels=3,
                frame_stride=frame_stride,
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
    minimum_activity_rate: float = 0.001,
    minimum_weight: float = 1e-3,
    seed: int = 17,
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
            model.prime_state(clip[0])
            task_indices = task_frame_indices(
                clip.shape[0],
                samples=task_samples,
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
                    model.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                    )
                    readout.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                    )
                if observation >= observations:
                    return


def evaluate_contact(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    clips: list[LabeledTensor],
    *,
    task_samples: int = 4,
) -> ContactMetrics:
    correct = {False: 0, True: 0}
    totals = {False: 0, True: 0}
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
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--max-train-clips", type=int, default=None)
    parser.add_argument("--max-validation-clips", type=int, default=None)
    parser.add_argument("--observations", type=int, default=500)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--hidden-layers", type=int, default=1)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument("--task-samples", type=int, default=4)
    parser.add_argument("--task-correction-gain", type=float, default=0.1)
    parser.add_argument("--update-trunk-from-task", action="store_true")
    parser.add_argument("--output-fan-in", type=int, default=10)
    parser.add_argument("--inhibitory-fraction", type=float, default=0.06)
    parser.add_argument("--pruning-interval", type=int, default=None)
    parser.add_argument("--pruning-warmup", type=int, default=1000)
    parser.add_argument("--minimum-activity-rate", type=float, default=0.001)
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--rollout-horizon", type=int, default=8)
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
    connectivity = min(1.0, args.output_fan_in / args.hidden_size)
    model = DeepMovingDotPredictor(
        grid_size=args.size,
        channels=3,
        hidden_size=args.hidden_size,
        hidden_layer_count=args.hidden_layers,
        seed=args.seed,
        inhibitory_fraction=args.inhibitory_fraction,
        local_connectivity_fraction=connectivity,
        local_connectivity_sigma=connectivity,
        local_connectivity_scope="all",
        bottleneck_fraction=None,
        minimum_weight=args.minimum_weight,
    ).to(device)
    readout = LayerTapReadout(
        args.hidden_layers,
        args.hidden_size,
        tap_size=args.tap_size,
        seed=args.seed + 10_000,
    ).to(device)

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
        seed=args.seed + 20_000,
    )
    elapsed = perf_counter() - started
    contact = evaluate_contact(
        model,
        readout,
        validation,
        task_samples=args.task_samples,
    )
    prediction = evaluate_prediction(
        model,
        validation,
        rollout_horizon=args.rollout_horizon,
    )
    print(f"Training seconds:       {elapsed:.2f}")
    print(f"Observations/second:    {args.observations / elapsed:.2f}")
    print(f"Contact accuracy:       {contact.accuracy:.1%}")
    print(f"  Contact recall:       {contact.contact_accuracy:.1%}")
    print(f"  No-contact recall:    {contact.no_contact_accuracy:.1%}")
    print(f"Residual MSE:           {prediction.residual_mse:.6f}")
    print(f"Persistence gain:       {prediction.persistence_improvement:.1%}")
    print(f"Rollout MSE:            {prediction.rollout_mse:.6f}")
    print(f"Rollout persistence:    {prediction.rollout_persistence_mse:.6f}")
    print(f"Trunk connections:      {model.present_connection_count()}")
    print(f"Task connections:       {readout.present_connection_count()}")
    print(f"Trunk pruned:           {model.total_pruned}")
    print(f"Task pruned:            {readout.total_pruned}")


if __name__ == "__main__":
    main()
