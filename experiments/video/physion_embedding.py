"""Train Physion prediction with a Purkinje-like physics embedding."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    square_hidden_sides,
)
from experiments.video.data import load_clip
from experiments.video.physics_embedding import PhysicsEmbeddingSpec
from experiments.video.physion_cli import add_common_physion_arguments
from experiments.video.physion_contact import (
    calibration_frame_pairs,
    task_frame_indices,
)
from experiments.video.physion_data import (
    PhysicsSequence,
    balanced_clip_subset,
    load_manifest,
    load_physics_sequence,
    stride_physics_sequence,
)
from experiments.video.prediction import evaluate_video, resolve_device
from experiments.video.spatial_adapter import spatially_pool_clip
from experiments.video.task_readout import LayerTapReadout


@dataclass(frozen=True)
class PhysicsVideo:
    frames: Tensor
    contact: bool
    physics: PhysicsSequence


@dataclass(frozen=True)
class EmbeddingMetrics:
    group_mae: dict[str, float]
    contact_accuracy: float
    count_mae: float
    normal_angle_degrees: float
    high_correction_activity: tuple[float, ...]
    low_correction_activity: tuple[float, ...]


def load_physics_split(
    root: Path,
    split: str,
    *,
    size: int,
    frame_stride: int,
    max_clips: int | None,
    adapter_pool: int,
    channels: int,
    name_contains: str | None = None,
) -> list[PhysicsVideo]:
    clips = load_manifest(root, split)
    if name_contains is not None:
        clips = [clip for clip in clips if name_contains in clip.name]
    clips = balanced_clip_subset(clips, max_clips)
    loaded: list[PhysicsVideo] = []
    for clip in clips:
        frames = spatially_pool_clip(
            load_clip(
                clip.directory,
                size=size,
                channels=channels,
                frame_stride=frame_stride,
            ),
            adapter_pool,
        )
        physics = stride_physics_sequence(
            load_physics_sequence(clip.directory),
            frame_stride,
        )
        frame_count = min(frames.shape[0], physics.positions.shape[0])
        loaded.append(
            PhysicsVideo(
                frames=frames[:frame_count],
                contact=clip.contact,
                physics=PhysicsSequence(
                    object_ids=physics.object_ids,
                    positions=physics.positions[:frame_count],
                    velocities=physics.velocities[:frame_count],
                    depths=physics.depths[:frame_count],
                    normals=physics.normals[:frame_count],
                    touching=physics.touching[:frame_count],
                    target_contacting_zone=(
                        physics.target_contacting_zone[:frame_count]
                    ),
                ),
            )
        )
    return loaded


def _sample_indices(frame_count: int, samples: int) -> set[int]:
    if samples == 0:
        return set(range(1, frame_count - 1))
    return task_frame_indices(frame_count, samples=samples)


def hidden_calibration_samples(
    model: DeepMovingDotPredictor,
    videos: list[PhysicsVideo],
    maximum_samples: int = 64,
) -> list[tuple[Tensor, ...]]:
    """Collect representative hidden states without applying corrections."""
    samples: list[tuple[Tensor, ...]] = []
    per_video = max(1, maximum_samples // len(videos))
    for video in videos:
        clip = video.frames.to(model.device)
        model.prime_state(clip[0])
        available = torch.arange(1, clip.shape[0] - 1)
        count = min(per_video, available.numel())
        selected = set(
            available[
                torch.linspace(0, available.numel() - 1, count).round().long()
            ].tolist()
        )
        for frame_index in range(1, clip.shape[0] - 1):
            record = model.forward(clip[frame_index])
            if frame_index in selected:
                samples.append(tuple(value.detach().clone() for value in record.hidden))
    return samples[:maximum_samples]


def train_embedding(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: PhysicsEmbeddingSpec,
    videos: list[PhysicsVideo],
    *,
    observations: int,
    task_samples: int,
    task_correction_budget: float,
    update_trunk: bool,
    joint_task_updates: bool,
    pruning_interval: int,
    minimum_activity_rate: float,
    minimum_weight: float,
    output_weight: Tensor,
    seed: int,
) -> None:
    generator = torch.Generator().manual_seed(seed)
    observation = 0
    while observation < observations:
        for video_index in torch.randperm(
            len(videos),
            generator=generator,
        ).tolist():
            video = videos[video_index]
            clip = video.frames.to(model.device)
            model.begin_scene()
            model.prime_state(clip[0])
            indices = _sample_indices(clip.shape[0], task_samples)
            event_gain = task_correction_budget / max(len(indices), 1)
            for frame_index in range(1, clip.shape[0] - 1):
                current = clip[frame_index]
                following = clip[frame_index + 1]
                record = model.forward(current)
                task_update = frame_index in indices and task_correction_budget > 0
                if task_update:
                    task_record = readout.forward(
                        record.hidden,
                        advance_learning_cycle=True,
                    )
                    target = spec.target(
                        video.physics,
                        frame_index,
                        contact_outcome=video.contact,
                        prediction=task_record.output,
                    )
                    desired_hidden = readout.correct_target(
                        task_record,
                        record.hidden,
                        desired_output=target.values,
                        output_valid=target.valid,
                        output_weight=output_weight,
                        correction_gain=event_gain,
                    )
                    if update_trunk:
                        model.correct_hidden_requests(record, desired_hidden)
                else:
                    readout.advance_learning_cycle()
                if not task_update or joint_task_updates:
                    model.correct(record, following - current)
                observation += 1
                if pruning_interval > 0 and observation % pruning_interval == 0:
                    model.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                        reset_activity=False,
                    )
                    readout.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                    )
                if observation >= observations:
                    return


def evaluate_embedding(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: PhysicsEmbeddingSpec,
    videos: list[PhysicsVideo],
    *,
    task_samples: int,
) -> EmbeddingMetrics:
    group_error = {name: 0.0 for name in spec.group_indices()}
    group_count = {name: 0 for name in spec.group_indices()}
    contact_correct = 0
    count_error = 0.0
    examples = 0
    normal_angles: list[Tensor] = []
    active_sum = [
        torch.zeros(model.hidden_size, device=model.device)
        for _ in range(model.hidden_layer_count)
    ]
    active_observations = 0
    for video in videos:
        clip = video.frames.to(model.device)
        model.prime_state(clip[0])
        outputs: list[Tensor] = []
        indices = _sample_indices(clip.shape[0], task_samples)
        for frame_index in range(1, clip.shape[0] - 1):
            record = model.forward(clip[frame_index])
            for layer, hidden in enumerate(record.hidden):
                active_sum[layer] += (hidden > 0).float()
            active_observations += 1
            if frame_index not in indices:
                continue
            output = readout.forward(record.hidden).output
            target = spec.target(
                video.physics,
                frame_index,
                contact_outcome=video.contact,
                prediction=output,
            )
            target_values = target.values.to(output.device)
            valid = target.valid.to(output.device)
            for name, dimensions in spec.group_indices().items():
                index = torch.tensor(dimensions, device=output.device)
                selected_valid = valid[index]
                if selected_valid.any():
                    error = (output[index] - target_values[index]).abs()
                    group_error[name] += float(error[selected_valid].sum().item())
                    group_count[name] += int(selected_valid.sum().item())
            for slot in range(spec.max_objects):
                normal_start = spec.normal_start(slot)
                if not valid[normal_start : normal_start + 6].all():
                    continue
                predicted = (
                    output[normal_start : normal_start + 3]
                    - output[normal_start + 3 : normal_start + 6]
                )
                desired = (
                    target_values[normal_start : normal_start + 3]
                    - target_values[normal_start + 3 : normal_start + 6]
                )
                cosine = torch.nn.functional.cosine_similarity(
                    predicted.unsqueeze(0),
                    desired.unsqueeze(0),
                ).clamp(-1.0, 1.0)
                normal_angles.append(torch.rad2deg(torch.acos(cosine))[0])
            outputs.append(output)
        mean_output = torch.stack(outputs).mean(dim=0)
        global_start = spec.max_objects * spec.object_width
        predicted_contact = (
            int(mean_output[global_start + 2 : global_start + 4].argmax()) == 0
        )
        contact_correct += int(predicted_contact == video.contact)
        desired_count = min(
            video.physics.object_ids.shape[0],
            spec.max_objects,
        )
        count_error += abs(
            float(mean_output[global_start].item()) * spec.max_objects - desired_count
        )
        examples += 1
    corrected = readout.hidden_correction_sum
    high_correction_activity: list[float] = []
    low_correction_activity: list[float] = []
    for layer, correction in enumerate(corrected):
        activity = active_sum[layer] / max(active_observations, 1)
        order = correction.argsort()
        quartile = max(1, correction.numel() // 4)
        low_correction_activity.append(float(activity[order[:quartile]].mean().item()))
        high_correction_activity.append(
            float(activity[order[-quartile:]].mean().item())
        )
    return EmbeddingMetrics(
        group_mae={
            name: group_error[name] / max(group_count[name], 1) for name in group_error
        },
        contact_accuracy=contact_correct / max(examples, 1),
        count_mae=count_error / max(examples, 1),
        normal_angle_degrees=(
            float(torch.stack(normal_angles).mean().item()) if normal_angles else 0.0
        ),
        high_correction_activity=tuple(high_correction_activity),
        low_correction_activity=tuple(low_correction_activity),
    )


def main() -> None:
    parser = ArgumentParser()
    add_common_physion_arguments(
        parser,
        max_train_clips=4,
        max_validation_clips=2,
        hidden_size=2000,
        hidden_layers=3,
        local_connectivity=0.02,
        local_connectivity_sigma=0.05,
        inhibitory_fraction=0.06,
    )
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument(
        "--trajectory-horizons", type=int, nargs="+", default=[4, 8, 16]
    )
    parser.add_argument("--task-samples", type=int, default=4)
    parser.add_argument("--task-correction-budget", type=float, default=10.0)
    parser.add_argument("--frozen-task-boundary", action="store_true")
    parser.add_argument(
        "--joint-task-updates",
        action="store_true",
        help="Apply prediction correction after sampled task correction",
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    common = dict(
        size=args.size,
        frame_stride=args.frame_stride,
        adapter_pool=args.adapter_pool,
        channels=args.channels,
        name_contains=args.scenario,
    )
    train = load_physics_split(
        args.data_root,
        "train",
        max_clips=args.max_train_clips,
        **common,
    )
    validation = load_physics_split(
        args.data_root,
        "validation",
        max_clips=args.max_validation_clips,
        **common,
    )
    if not train or not validation:
        raise ValueError("Need nonempty physics train and validation splits")
    spec = PhysicsEmbeddingSpec.from_sequences(
        [video.physics for video in train],
        max_objects=args.max_objects,
        horizons=tuple(args.trajectory_horizons),
    )
    adapted_size = args.size // args.adapter_pool
    hidden_sides = square_hidden_sides(args.hidden_size, args.hidden_layers)
    model = DeepMovingDotPredictor(
        grid_size=adapted_size,
        channels=args.channels,
        hidden_size=args.hidden_size,
        hidden_layer_count=args.hidden_layers,
        hidden_spatial_sides=hidden_sides,
        seed=args.seed,
        inhibitory_fraction=args.inhibitory_fraction,
        local_connectivity_fraction=args.local_connectivity,
        local_connectivity_sigma=args.local_connectivity_sigma,
        local_connectivity_scope="all",
        minimum_weight=args.minimum_weight,
        pixel_residual_input=True,
        adaptive_weight_homeostasis=True,
    ).to(device)
    readout = LayerTapReadout(
        args.hidden_layers,
        model.hidden_widths,
        hidden_spatial_shapes=model.hidden_spatial_shapes,
        tap_size=args.tap_size,
        output_size=spec.output_size,
        seed=args.seed + 10_000,
    ).to(device)
    pairs = calibration_frame_pairs(
        [(video.frames, video.contact) for video in train],
        256,
    )
    model.normalize_initial_active_fan_in(pairs, target_activity=0.10)
    readout_fan_in = readout.normalize_initial_active_fan_in(
        hidden_calibration_samples(model, train),
        target_activity=0.10,
    )
    print(
        "Readout initial active fan-in: "
        + ", ".join(f"{value:.2f}" for value in readout_fan_in)
    )
    output_weight = spec.group_weights()
    started = perf_counter()
    train_embedding(
        model,
        readout,
        spec,
        train,
        observations=args.observations,
        task_samples=args.task_samples,
        task_correction_budget=args.task_correction_budget,
        update_trunk=not args.frozen_task_boundary,
        joint_task_updates=args.joint_task_updates,
        pruning_interval=args.pruning_interval,
        minimum_activity_rate=args.minimum_activity_rate,
        minimum_weight=args.minimum_weight,
        output_weight=output_weight,
        seed=args.seed + 20_000,
    )
    elapsed = perf_counter() - started
    embedding = evaluate_embedding(
        model,
        readout,
        spec,
        validation,
        task_samples=args.task_samples,
    )
    prediction = evaluate_video(
        model,
        [video.frames for video in validation],
        rollout_horizon=8,
    )
    diagnostics = readout.correction_diagnostics()
    print(f"Embedding dimensions:   {spec.output_size}")
    print(f"Training seconds:       {elapsed:.2f}")
    print(f"Observations/second:    {args.observations / elapsed:.2f}")
    for name, error in embedding.group_mae.items():
        print(f"{name.title()} normalized MAE: {error:.4f}")
    print(f"Contact accuracy:       {embedding.contact_accuracy:.1%}")
    print(f"Object count MAE:       {embedding.count_mae:.3f}")
    print(f"Normal angular error:   {embedding.normal_angle_degrees:.1f} deg")
    print(f"Residual MSE:           {prediction.residual_mse:.6f}")
    print(f"Persistence MSE:        {prediction.persistence_mse:.6f}")
    print(f"Persistence gain:       {prediction.persistence_improvement:.1%}")
    print(f"Motion F1:              {prediction.motion_f1:.1%}")
    for index, (magnitude, coverage, active, inactive) in enumerate(
        zip(
            diagnostics.mean_absolute_correction,
            diagnostics.corrected_neuron_fraction,
            embedding.high_correction_activity,
            embedding.low_correction_activity,
        )
    ):
        print(
            f"Layer {index} task correction: mean={magnitude:.6f} "
            f"coverage={coverage:.1%} high-correction-activity={active:.1%} "
            f"low-correction-activity={inactive:.1%}"
        )


if __name__ == "__main__":
    main()
