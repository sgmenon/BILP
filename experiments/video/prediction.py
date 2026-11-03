"""Online thumbnail-video prediction harness for extracted frame clips."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from math import log10
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    square_hidden_sides,
)
from experiments.video.data import iter_clips


@dataclass(frozen=True)
class VideoMetrics:
    residual_mse: float
    persistence_mse: float
    persistence_improvement: float
    motion_precision: float
    motion_recall: float
    motion_f1: float
    psnr: float
    rollout_mse: float
    rollout_persistence_mse: float
    frame_count: int
    active_edge_fractions: tuple[float, ...]
    active_neuron_fractions: tuple[float, ...]


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_online(
    model: DeepMovingDotPredictor,
    clips: list[Tensor],
    *,
    observations: int,
    pruning_interval: int | None,
    minimum_activity_rate: float,
    minimum_weight: float,
) -> None:
    if not clips:
        raise ValueError("At least one training clip is required")
    observation = 0
    while observation < observations:
        for cpu_clip in clips:
            clip = cpu_clip.to(model.device)
            model.prime_state(clip[0])
            for frame_index in range(1, clip.shape[0] - 1):
                current = clip[frame_index]
                following = clip[frame_index + 1]
                record = model.forward(current)
                model.correct(record, following - current)
                observation += 1
                if pruning_interval is not None and observation % pruning_interval == 0:
                    model.prune_inactive(
                        minimum_activity_rate=minimum_activity_rate,
                        minimum_weight=minimum_weight,
                    )
                if observation >= observations:
                    return


def evaluate_video(
    model: DeepMovingDotPredictor,
    clips: list[Tensor],
    *,
    rollout_horizon: int = 8,
    change_threshold: float = 2 / 255,
) -> VideoMetrics:
    saved_state = model.previous_first_raw.clone()
    saved_input_frame = model.previous_input_frame.clone()
    squared_error = 0.0
    persistence_error = 0.0
    pixel_count = 0
    motion_true_positive = 0
    motion_false_positive = 0
    motion_false_negative = 0
    rollout_error = 0.0
    rollout_persistence_error = 0.0
    rollout_pixel_count = 0
    frame_count = 0
    active_edge_counts = [0 for _ in model.layers]
    possible_edge_counts = [0 for _ in model.layers]
    active_neuron_counts = [0 for _ in model.layers]
    possible_neuron_counts = [0 for _ in model.layers]
    try:
        for cpu_clip in clips:
            clip = cpu_clip.to(model.device)
            for frame_index in range(1, clip.shape[0] - 1):
                previous = clip[frame_index - 1]
                current = clip[frame_index]
                following = clip[frame_index + 1]
                record = model.record_from_pair(previous, current)
                for index, active in enumerate(record.edge_active):
                    active_edge_counts[index] += int(active.sum().item())
                    possible_edge_counts[index] += active.numel()
                for index, target in enumerate(record.layer_target):
                    active_neuron_counts[index] += int((target > 0).sum().item())
                    possible_neuron_counts[index] += target.numel()
                target_delta = following - current
                error = target_delta - record.predicted_delta
                squared_error += error.square().sum().item()
                persistence_error += target_delta.square().sum().item()
                pixel_count += following.numel()
                target_changed = target_delta.abs() > change_threshold
                predicted_changed = record.predicted_delta.abs() > change_threshold
                if model.channels > 1:
                    target_changed = target_changed.any(dim=-1)
                    predicted_changed = predicted_changed.any(dim=-1)
                motion_true_positive += int(
                    (target_changed & predicted_changed).sum().item()
                )
                motion_false_positive += int(
                    ((~target_changed) & predicted_changed).sum().item()
                )
                motion_false_negative += int(
                    (target_changed & (~predicted_changed)).sum().item()
                )
                frame_count += 1

            horizon = min(rollout_horizon, clip.shape[0] - 2)
            if horizon < 1:
                continue
            current = clip[1]
            persistence = current
            model.prime_state(clip[0])
            for offset in range(horizon):
                following = clip[offset + 2]
                current = model.predict_next(current)
                rollout_error += (following - current).square().sum().item()
                rollout_persistence_error += (
                    (following - persistence).square().sum().item()
                )
                rollout_pixel_count += following.numel()
    finally:
        model.previous_first_raw = saved_state
        model.previous_input_frame = saved_input_frame

    if not pixel_count or not rollout_pixel_count:
        raise ValueError("Evaluation needs clips with at least three frames")
    mse = squared_error / pixel_count
    persistence_mse = persistence_error / pixel_count
    rollout_mse = rollout_error / rollout_pixel_count
    return VideoMetrics(
        residual_mse=mse,
        persistence_mse=persistence_mse,
        persistence_improvement=(
            (persistence_mse - mse) / persistence_mse if persistence_mse else 0.0
        ),
        motion_precision=(
            motion_true_positive / (motion_true_positive + motion_false_positive)
            if motion_true_positive or motion_false_positive
            else 1.0
        ),
        motion_recall=(
            motion_true_positive / (motion_true_positive + motion_false_negative)
            if motion_true_positive or motion_false_negative
            else 1.0
        ),
        motion_f1=(
            2
            * motion_true_positive
            / (2 * motion_true_positive + motion_false_positive + motion_false_negative)
            if (motion_true_positive or motion_false_positive or motion_false_negative)
            else 1.0
        ),
        psnr=float("inf") if mse == 0 else 10 * log10(1.0 / mse),
        rollout_mse=rollout_mse,
        rollout_persistence_mse=(rollout_persistence_error / rollout_pixel_count),
        frame_count=frame_count,
        active_edge_fractions=tuple(
            active / possible if possible else 0.0
            for active, possible in zip(
                active_edge_counts,
                possible_edge_counts,
            )
        ),
        active_neuron_fractions=tuple(
            active / possible if possible else 0.0
            for active, possible in zip(
                active_neuron_counts,
                possible_neuron_counts,
            )
        ),
    )


def save_prediction_example(
    model: DeepMovingDotPredictor,
    clip: Tensor,
    path: Path,
) -> None:
    device_clip = clip.to(model.device)
    record = model.record_from_pair(device_clip[0], device_clip[1])
    prediction = (device_clip[1] + record.predicted_delta).clamp(0.0, 1.0)
    target = device_clip[2]
    error = (prediction - target).abs()
    panels = torch.cat(
        [device_clip[1], target, prediction, error],
        dim=1,
    )
    image = Image.fromarray(
        (panels.detach().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8),
        mode="L" if panels.ndim == 2 else "RGB",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_one_step_prediction_preview(
    model: DeepMovingDotPredictor,
    clip: Tensor,
    path: Path,
    *,
    frame_stride: int = 1,
    display_scale: int = 4,
    residual_scale: float = 8.0,
    duration_ms: int = 100,
) -> None:
    """Save an animated comparison of every one-step frame prediction."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    if display_scale < 1:
        raise ValueError("display_scale must be positive")
    if residual_scale <= 0:
        raise ValueError("residual_scale must be positive")

    device_clip = clip.to(model.device)
    labels = (
        "current",
        "true next",
        "predicted next",
        "true residual",
        "predicted residual",
        "absolute error",
    )
    frames: list[Image.Image] = []
    for frame_index in range(1, clip.shape[0] - 1, frame_stride):
        previous = device_clip[frame_index - 1]
        current = device_clip[frame_index]
        target = device_clip[frame_index + 1]
        record = model.record_from_pair(previous, current)
        predicted = (current + record.predicted_delta).clamp(0.0, 1.0)
        target_delta = target - current
        error = (predicted - target).abs()
        tensors = (
            current,
            target,
            predicted,
            (0.5 + residual_scale * target_delta).clamp(0.0, 1.0),
            (0.5 + residual_scale * record.predicted_delta).clamp(0.0, 1.0),
            (residual_scale * error).clamp(0.0, 1.0),
        )
        panels: list[Image.Image] = []
        for tensor in tensors:
            array = (
                (tensor.detach().cpu().numpy() * 255)
                .round()
                .clip(0, 255)
                .astype(np.uint8)
            )
            panel = Image.fromarray(
                array,
                mode="L" if tensor.ndim == 2 else "RGB",
            ).convert("RGB")
            panels.append(
                panel.resize(
                    (
                        panel.width * display_scale,
                        panel.height * display_scale,
                    ),
                    Image.Resampling.NEAREST,
                )
            )

        header_height = 28
        footer_height = 20
        canvas = Image.new(
            "RGB",
            (
                sum(panel.width for panel in panels),
                header_height + panels[0].height + footer_height,
            ),
            "black",
        )
        draw = ImageDraw.Draw(canvas)
        left = 0
        for label, panel in zip(labels, panels):
            draw.text((left + 4, 7), label, fill="white")
            canvas.paste(panel, (left, header_height))
            left += panel.width
        mse = error.square().mean().item()
        persistence_mse = target_delta.square().mean().item()
        draw.text(
            (4, header_height + panels[0].height + 3),
            (
                f"frame {frame_index + 1}  mse={mse:.7f}  "
                f"persistence={persistence_mse:.7f}"
            ),
            fill="white",
        )
        frames.append(canvas)

    if not frames:
        raise ValueError("Prediction preview needs at least three frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--thumbnail-size", type=int, default=32)
    parser.add_argument("--channels", type=int, choices=[1, 3], default=1)
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-train-clips", type=int, default=32)
    parser.add_argument("--max-test-clips", type=int, default=8)
    parser.add_argument("--observations", type=int, default=10_000)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--inhibitory-fraction", type=float, default=0.06)
    parser.add_argument("--local-connectivity", type=float, default=0.03)
    parser.add_argument("--local-connectivity-sigma", type=float, default=0.03)
    parser.add_argument("--pruning-interval", type=int, default=1000)
    parser.add_argument("--minimum-activity-rate", type=float, default=0.001)
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--rollout-horizon", type=int, default=8)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--example-output",
        type=Path,
        default=Path("artifacts/video_prediction_example.png"),
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    train_clips = [
        clip
        for _, clip in iter_clips(
            args.data_root,
            "train",
            size=args.thumbnail_size,
            channels=args.channels,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            max_clips=args.max_train_clips,
        )
    ]
    test_clips = [
        clip
        for _, clip in iter_clips(
            args.data_root,
            "test",
            size=args.thumbnail_size,
            channels=args.channels,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            max_clips=args.max_test_clips,
        )
    ]
    hidden_sides = square_hidden_sides(args.hidden_size, args.hidden_layers)
    model = DeepMovingDotPredictor(
        grid_size=args.thumbnail_size,
        channels=args.channels,
        hidden_size=args.hidden_size,
        hidden_layer_count=args.hidden_layers,
        hidden_spatial_sides=hidden_sides,
        inhibitory_fraction=args.inhibitory_fraction,
        local_connectivity_fraction=args.local_connectivity,
        local_connectivity_sigma=args.local_connectivity_sigma,
        local_connectivity_scope="all",
        minimum_weight=args.minimum_weight,
        pixel_residual_input=True,
        adaptive_weight_homeostasis=True,
    ).to(device)

    started = perf_counter()
    train_online(
        model,
        train_clips,
        observations=args.observations,
        pruning_interval=args.pruning_interval,
        minimum_activity_rate=args.minimum_activity_rate,
        minimum_weight=args.minimum_weight,
    )
    elapsed = perf_counter() - started
    metrics = evaluate_video(
        model,
        test_clips,
        rollout_horizon=args.rollout_horizon,
    )
    save_prediction_example(model, test_clips[0], args.example_output)

    print(f"Device:                {device}")
    print(f"Training clips:        {len(train_clips)}")
    print(f"Test clips:            {len(test_clips)}")
    print(f"Evaluated frames:      {metrics.frame_count}")
    print(f"Residual MSE:          {metrics.residual_mse:.6f}")
    print(f"Persistence MSE:       {metrics.persistence_mse:.6f}")
    print("Persistence gain:      " f"{metrics.persistence_improvement:.1%}")
    print(f"PSNR:                  {metrics.psnr:.2f} dB")
    print(f"Rollout MSE:           {metrics.rollout_mse:.6f}")
    print("Rollout persistence:   " f"{metrics.rollout_persistence_mse:.6f}")
    print(f"Connections present:   {model.present_connection_count()}")
    print(f"Connections pruned:    {model.total_pruned}")
    print(f"Training seconds:      {elapsed:.2f}")
    print(f"Example:               {args.example_output}")


if __name__ == "__main__":
    main()
