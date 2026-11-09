"""Deep mixed-physics multi-dot prediction with a supervised side embedding."""

from __future__ import annotations

import os
from argparse import ArgumentParser
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from experiments.common.checkpoints import (
    load_experiment_checkpoint,
    save_experiment_checkpoint,
)
from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    contracting_hidden_sides,
)
from experiments.moving_dot.multi_dot_data import (
    MultiDotClip,
    MultiDotEmbeddingSpec,
    MultiDotSceneOptions,
    MultiDotState,
    sample_multi_dot_clip,
)
from experiments.video.task_readout import LayerTapReadout


@dataclass(frozen=True)
class MultiDotMetrics:
    residual_mse: float
    persistence_mse: float
    rollout_mse: float
    rollout_persistence_mse: float
    bouncing_target_mae: float
    wrapping_target_mae: float
    count_accuracy: float
    count_mae: float
    velocity_accuracy: float
    velocity_mae: float
    continuous_velocity_mae: float
    opacity_mae: float
    physics_accuracy: float
    feature_mae: float
    hidden_activity: tuple[float, ...]
    edge_activity: tuple[float, ...]


@dataclass
class MaturationGate:
    """Require sustained predictive and feature competence before pruning."""

    consecutive_mature_probes: int = 0
    mature: bool = False

    def update(self, granule_score: float, purkinje_accuracy: float) -> bool:
        if granule_score >= 0.90 and purkinje_accuracy >= 0.90:
            self.consecutive_mature_probes += 1
        else:
            self.consecutive_mature_probes = 0
        self.mature = self.consecutive_mature_probes >= 3
        return self.mature


@dataclass
class PlateauDetector:
    """Stop after sustained lack of meaningful held-out improvement."""

    granule_best: float = float("-inf")
    purkinje_best: float = float("-inf")
    granule_stale_probes: int = 0
    purkinje_stale_probes: int = 0
    probes: int = 0

    def update(self, granule_score: float, purkinje_accuracy: float) -> bool:
        self.probes += 1
        if granule_score >= self.granule_best + 0.005:
            self.granule_best = granule_score
            self.granule_stale_probes = 0
        else:
            self.granule_stale_probes += 1
        if purkinje_accuracy >= self.purkinje_best + 0.005:
            self.purkinje_best = purkinje_accuracy
            self.purkinje_stale_probes = 0
        else:
            self.purkinje_stale_probes += 1
        return (
            self.probes >= 10
            and self.granule_stale_probes >= 10
            and self.purkinje_stale_probes >= 10
        )

    def plateaued(self, *, require_purkinje: bool) -> bool:
        if self.probes < 10 or self.granule_stale_probes < 10:
            return False
        return not require_purkinje or self.purkinje_stale_probes >= 10


def never_active_threshold(observations: int) -> float:
    """Smallest observed nonzero activity rate in an observation window."""
    if observations < 1:
        raise ValueError("Activity threshold requires observations")
    return 1.0 / observations


def calibration_scenes(
    clips: list[MultiDotClip],
    maximum_transitions: int = 256,
) -> list[Tensor]:
    """Extract multi-frame scene trajectories up to a transition budget."""
    scenes: list[Tensor] = []
    transitions = 0
    for clip in clips:
        available = clip.frames.shape[0] - 1
        if available < 1:
            continue
        remaining = maximum_transitions - transitions
        if remaining <= 0:
            break
        take_transitions = min(available, remaining)
        scenes.append(clip.frames[: take_transitions + 1])
        transitions += take_transitions
    return scenes


def hidden_samples(
    model: DeepMovingDotPredictor,
    scenes: list[tuple[Tensor, Tensor]] | list[Tensor],
    *,
    maximum_samples: int | None = None,
) -> list[tuple[Tensor, ...]]:
    records = model.record_from_scenes(scenes)
    if maximum_samples is not None:
        records = records[:maximum_samples]
    return [
        tuple(value.detach().clone() for value in record.hidden) for record in records
    ]


def _task_indices(frame_count: int, samples: int) -> set[int]:
    available = torch.arange(1, frame_count - 1)
    if samples == 0 or samples >= available.numel():
        return set(available.tolist())
    offsets = torch.linspace(0, available.numel() - 1, samples).round().long()
    return set(available[offsets].tolist())


def train(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: MultiDotEmbeddingSpec,
    *,
    observations: int,
    frame_count: int,
    minimum_dots: int,
    task_samples: int,
    task_correction_budget: float,
    update_trunk_from_task: bool,
    seed: int,
    scene_options: MultiDotSceneOptions = MultiDotSceneOptions(),
    start_observation: int = 0,
    generator: torch.Generator | None = None,
    progress_interval: int | None = None,
    progress_callback: Callable[[int], None] | None = None,
    pruning_ready: Callable[[], bool] | None = None,
    stop_ready: Callable[[], bool] | None = None,
    pruning_interval: int = 0,
    pruning_warmup: int = 0,
    pruning_minimum_conditional_activity: float = 0.0,
    pruning_minimum_source_opportunities: int = 1,
) -> int:
    if generator is None:
        generator = torch.Generator().manual_seed(seed)
    observation = start_observation
    maturity_pruned = False
    output_weight = spec.group_weights().to(model.device)
    while observation < observations:
        clip = sample_multi_dot_clip(
            generator,
            frame_count=frame_count,
            grid_size=model.grid_size,
            minimum_dots=minimum_dots,
            maximum_dots=spec.max_dots,
            maximum_speed=spec.maximum_speed,
            options=scene_options,
        )
        frames = clip.frames.to(model.device)
        model.begin_scene()
        model.prime_state(frames[0])
        readout.reset_state()
        indices = _task_indices(frame_count, task_samples)
        event_gain = task_correction_budget / max(len(indices), 1)
        for frame_index in range(1, frame_count - 1):
            current = frames[frame_index]
            following = frames[frame_index + 1]
            record = model.forward(current)
            task_record = readout.forward(
                record.hidden,
                advance_learning_cycle=True,
            )
            if frame_index in indices and task_correction_budget > 0:
                target, valid = spec.target(
                    clip.states[frame_index],
                    task_record.output,
                )
                desired_hidden = readout.correct_target(
                    task_record,
                    record.hidden,
                    desired_output=target,
                    output_valid=valid,
                    output_weight=output_weight,
                    correction_gain=event_gain,
                )
                if update_trunk_from_task:
                    model.correct_hidden_requests(record, desired_hidden)
            model.correct(record, following - current)
            observation += 1
            if (
                pruning_interval > 0
                and observation >= pruning_warmup
                and (observation - pruning_warmup) % pruning_interval == 0
            ):
                trunk_pruned = model.prune_inactive(
                    minimum_activity_rate=pruning_minimum_conditional_activity,
                    minimum_weight=0.0,
                    conditional_on_source=True,
                    minimum_source_opportunities=pruning_minimum_source_opportunities,
                )
                print(
                    f"{observation:>8} observations | conditional pruning "
                    f"trunk={trunk_pruned}",
                    flush=True,
                )
            if (
                progress_interval is not None
                and progress_callback is not None
                and observation % progress_interval == 0
            ):
                progress_callback(observation)
                if (
                    not maturity_pruned
                    and pruning_ready is not None
                    and pruning_ready()
                ):
                    trunk_pruned = model.prune_inactive(
                        minimum_activity_rate=never_active_threshold(
                            model.activity_observations
                        ),
                        minimum_weight=0.0,
                        reset_activity=False,
                    )
                    task_pruned = (
                        readout.prune_inactive(
                            minimum_activity_rate=never_active_threshold(
                                readout.activity_observations
                            ),
                            minimum_weight=0.0,
                        )
                        if readout.activity_observations
                        else 0
                    )
                    maturity_pruned = True
                    print(
                        f"{observation:>8} observations | maturity pruning "
                        f"trunk={trunk_pruned} task={task_pruned}",
                        flush=True,
                    )
                if stop_ready is not None and stop_ready():
                    print(
                        f"{observation:>8} observations | held-out scores plateaued",
                        flush=True,
                    )
                    return observation
            if observation >= observations:
                return observation
    return observation


def _velocity_values(
    output: Tensor,
    spec: MultiDotEmbeddingSpec,
    slot: int,
) -> Tensor:
    start = 1 + spec.slot_size * slot + 4
    encoded = output[start : start + 4] * spec.maximum_speed
    return torch.stack([encoded[2] - encoded[3], encoded[0] - encoded[1]])


def evaluate(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: MultiDotEmbeddingSpec,
    *,
    clips: int = 64,
    frame_count: int = 12,
    minimum_dots: int = 2,
    scene_options: MultiDotSceneOptions = MultiDotSceneOptions(),
    rollout_horizon: int = 8,
    seed: int = 30_003,
) -> MultiDotMetrics:
    generator = torch.Generator().manual_seed(seed)
    residual_error = 0.0
    persistence_error = 0.0
    one_step_count = 0
    rollout_error = 0.0
    rollout_persistence = 0.0
    rollout_count = 0
    rule_error = {False: 0.0, True: 0.0}
    rule_count = {False: 0, True: 0}
    count_correct = 0
    count_error = 0.0
    velocity_correct = 0
    velocity_error = 0.0
    continuous_velocity_error = 0.0
    velocity_count = 0
    opacity_error = 0.0
    opacity_count = 0
    physics_correct = 0
    physics_count = 0
    feature_error = 0.0
    feature_count = 0
    feature_weights = spec.group_weights().to(model.device)
    hidden_active = [0.0] * model.hidden_layer_count
    edge_active = [0.0] * len(model.layers)
    hidden_total = 0
    for _ in range(clips):
        clip = sample_multi_dot_clip(
            generator,
            frame_count=max(frame_count, rollout_horizon + 2),
            grid_size=model.grid_size,
            minimum_dots=minimum_dots,
            maximum_dots=spec.max_dots,
            maximum_speed=spec.maximum_speed,
            options=scene_options,
        )
        frames = clip.frames.to(model.device)
        model.prime_state(frames[0])
        readout.reset_state()
        for frame_index in range(1, frame_count - 1):
            record = model.forward(frames[frame_index])
            target_delta = frames[frame_index + 1] - frames[frame_index]
            residual_error += float(
                (record.predicted_delta - target_delta).square().mean().item()
            )
            persistence_error += float(target_delta.square().mean().item())
            one_step_count += 1
            for index, hidden in enumerate(record.hidden):
                hidden_active[index] += float((hidden > 0).float().mean().item())
            for index, active in enumerate(record.edge_active):
                edge_active[index] += float(active.float().mean().item())
            hidden_total += 1
            output = readout.forward(record.hidden).output
            slots = spec.assignment(clip.states[frame_index], output)
            feature_target, feature_valid = spec.target(
                clip.states[frame_index],
                output,
            )
            feature_target = feature_target.to(output.device)
            feature_valid = feature_valid.to(output.device)
            valid_weight = feature_weights * feature_valid
            feature_error += float(
                ((output.clamp(0.0, 1.0) - feature_target).abs() * valid_weight)
                .sum()
                .item()
                / valid_weight.sum().clamp_min(1e-12).item()
            )
            feature_count += 1
            predicted_count = round(float(output[0].item()) * spec.max_dots)
            count_correct += int(predicted_count == len(clip.states[frame_index]))
            count_error += abs(
                float(output[0].item()) * spec.max_dots - len(clip.states[frame_index])
            )
            for state, slot in zip(clip.states[frame_index], slots):
                continuous_velocity = _velocity_values(output, spec, slot)
                predicted_velocity = continuous_velocity.round()
                desired_velocity = torch.tensor(
                    [state.row_velocity, state.column_velocity],
                    device=output.device,
                )
                velocity_correct += int(
                    torch.equal(predicted_velocity, desired_velocity)
                )
                velocity_error += float(
                    (predicted_velocity - desired_velocity).abs().mean().item()
                )
                continuous_velocity_error += float(
                    (continuous_velocity - desired_velocity).abs().mean().item()
                )
                velocity_count += 1
                cursor = 1 + spec.slot_size * slot
                predicted_opacity = output[cursor + 1].clamp(0.0, 1.0)
                desired_opacity = (state.intensity - 200) / 55.0
                opacity_error += abs(float(predicted_opacity.item()) - desired_opacity)
                opacity_count += 1
                predicted_wraps = int(output[cursor + 8 : cursor + 10].argmax()) == 1
                physics_correct += int(predicted_wraps == state.wraps)
                physics_count += 1

        model.prime_state(frames[0])
        predicted = frames[1]
        persisted = frames[1]
        for step in range(rollout_horizon):
            predicted = model.predict_next(predicted)
            actual = frames[step + 2]
            rollout_error += float((predicted - actual).square().mean().item())
            rollout_persistence += float((persisted - actual).square().mean().item())
            rollout_count += 1
            for state in clip.states[step + 2]:
                rule_error[state.wraps] += abs(
                    float(predicted[state.row, state.column].item())
                    - state.intensity / 255.0
                )
                rule_count[state.wraps] += 1
    return MultiDotMetrics(
        residual_mse=residual_error / one_step_count,
        persistence_mse=persistence_error / one_step_count,
        rollout_mse=rollout_error / rollout_count,
        rollout_persistence_mse=rollout_persistence / rollout_count,
        bouncing_target_mae=rule_error[False] / max(rule_count[False], 1),
        wrapping_target_mae=rule_error[True] / max(rule_count[True], 1),
        count_accuracy=count_correct / one_step_count,
        count_mae=count_error / one_step_count,
        velocity_accuracy=velocity_correct / velocity_count,
        velocity_mae=velocity_error / velocity_count,
        continuous_velocity_mae=continuous_velocity_error / velocity_count,
        opacity_mae=opacity_error / opacity_count,
        physics_accuracy=physics_correct / physics_count,
        feature_mae=feature_error / feature_count,
        hidden_activity=tuple(value / hidden_total for value in hidden_active),
        edge_activity=tuple(value / hidden_total for value in edge_active),
    )


def evaluate_preserving_state(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: MultiDotEmbeddingSpec,
    **arguments: int | MultiDotSceneOptions,
) -> MultiDotMetrics:
    """Evaluate without disturbing temporal state inside a training clip."""
    saved_first_raw = model.previous_first_raw.clone()
    saved_input_frame = model.previous_input_frame.clone()
    saved_readout_state = getattr(
        readout,
        "previous_combined",
        torch.zeros(readout.hidden_layer_count * readout.tap_size),
    ).clone()
    try:
        return evaluate(model, readout, spec, **arguments)
    finally:
        model.previous_first_raw = saved_first_raw
        model.previous_input_frame = saved_input_frame
        readout.previous_combined = saved_readout_state


def save_task_focus_animation(
    model: DeepMovingDotPredictor,
    readout: LayerTapReadout,
    spec: MultiDotEmbeddingSpec,
    *,
    path: str,
    frame_count: int,
    minimum_dots: int,
    task_correction_gain: float,
    seed: int,
    scene_options: MultiDotSceneOptions = MultiDotSceneOptions(),
) -> str:
    """Visualize prediction and the first-layer request induced by task feedback."""
    cache = Path(path).parent / ".visualization-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    generator = torch.Generator().manual_seed(seed)
    clip = sample_multi_dot_clip(
        generator,
        frame_count=frame_count,
        grid_size=model.grid_size,
        minimum_dots=minimum_dots,
        maximum_dots=spec.max_dots,
        maximum_speed=spec.maximum_speed,
        options=scene_options,
    )
    frames = clip.frames.to(model.device)
    feature_weight = spec.group_weights().to(model.device)
    panels: list[tuple[Tensor, ...]] = []
    model.prime_state(frames[0])
    readout.reset_state()
    first_layer = model.layers[0]
    for frame_index in range(1, frame_count - 1):
        current = frames[frame_index]
        following = frames[frame_index + 1]
        record = model.forward(current)
        predicted = (current + record.predicted_delta).clamp(0.0, 1.0)

        task_record = readout.forward(record.hidden)
        target, valid = spec.target(
            clip.states[frame_index],
            task_record.output,
        )
        probe_readout = deepcopy(readout)
        desired_hidden = probe_readout.correct_target(
            task_record,
            record.hidden,
            desired_output=target,
            output_valid=valid,
            output_weight=feature_weight,
            correction_gain=task_correction_gain,
        )
        desired_first = desired_hidden[0]
        target_correction = (desired_first - record.layer_target[0]).abs()
        contribution = record.edge_contribution[0]
        contribution_sum = contribution.new_zeros(first_layer.target_count)
        contribution_sum.scatter_add_(
            0,
            first_layer.target_index,
            contribution,
        )
        allocated = contribution / contribution_sum[first_layer.target_index].clamp_min(
            1e-12
        )
        input_request = contribution.new_zeros(first_layer.source_count)
        input_request.scatter_add_(
            0,
            first_layer.source_index,
            allocated * target_correction[first_layer.target_index],
        )
        panels.append(
            (
                current.cpu(),
                following.cpu(),
                predicted.cpu(),
                input_request[: model.pixel_count]
                .reshape(model.grid_size, model.grid_size)
                .cpu(),
                (following - current).cpu(),
                record.predicted_delta.cpu(),
                (following - current).abs().cpu(),
                (following - predicted).abs().cpu(),
            )
        )

    request_max = max(max(float(panel[3].max().item()), 1e-12) for panel in panels)
    figure, axes = plt.subplots(2, 4, figsize=(10, 5.4), constrained_layout=True)
    titles = (
        "Current",
        "True next",
        "Predicted next",
        "Purkinje request",
        "True residual",
        "Predicted residual",
        "Persistence error",
        "Model error",
    )
    images = []
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    for index, (axis, value) in enumerate(zip(axes.flat, panels[0])):
        if index in (0, 1, 2, 6, 7):
            image = axis.imshow(value, cmap="gray", vmin=0.0, vmax=1.0)
        elif index in (4, 5):
            image = axis.imshow(value, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        else:
            image = axis.imshow(value, cmap="inferno", vmin=0.0, vmax=request_max)
        images.append(image)

    def update(frame_index: int):
        for image, value in zip(images, panels[frame_index]):
            image.set_data(value)
        figure.suptitle(f"Held-out transition {frame_index + 1}")
        return images

    animation = FuncAnimation(
        figure,
        update,
        frames=len(panels),
        interval=600,
        blit=False,
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=2))
    plt.close(figure)
    return str(output)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--minimum-dots", type=int, default=2)
    parser.add_argument("--maximum-dots", type=int, default=6)
    parser.add_argument("--maximum-speed", type=int, default=3)
    parser.add_argument("--fixed-intensity", action="store_true")
    parser.add_argument(
        "--boundary-mode",
        choices=("mixed", "reflect", "wrap"),
        default="mixed",
    )
    parser.add_argument("--fixed-velocities", action="store_true")
    parser.add_argument("--disallow-overlaps", action="store_true")
    parser.add_argument("--frame-count", type=int, default=12)
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=32,
        help="peak hidden-map side length, not total neuron count",
    )
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument(
        "--observations",
        type=int,
        default=100_000,
        help="hard safety cap; training stops earlier when held-out scores plateau",
    )
    parser.add_argument("--task-samples", type=int, default=4)
    parser.add_argument("--task-correction-budget", type=float, default=0.1)
    parser.add_argument("--frozen-task-boundary", action="store_true")
    parser.add_argument("--local-connectivity", type=float, default=0.02)
    parser.add_argument("--local-connectivity-sigma", type=float, default=0.1)
    parser.add_argument("--input-connectivity", type=float)
    parser.add_argument("--output-connectivity", type=float, default=0.16)
    parser.add_argument(
        "--output-from-all-hidden",
        action="store_true",
        help="connect every hidden granule map directly to the predictive output",
    )
    parser.add_argument("--inhibitory-fraction", type=float, default=0.10)
    parser.add_argument("--weight-learning-rate", type=float, default=0.4)
    parser.add_argument("--bias-proportional-gain", type=float, default=1.875e-4)
    parser.add_argument("--bias-integral-gain", type=float, default=1.875e-5)
    parser.add_argument("--disable-dendritic-plasticity", action="store_true")
    parser.add_argument("--disable-ais-homeostasis", action="store_true")
    parser.add_argument("--sliding-threshold-gain", type=float, default=2e-5)
    parser.add_argument("--minimum-ais-gain-ratio", type=float, default=0.25)
    parser.add_argument(
        "--correction-gain-adaptation-rate",
        type=float,
        default=3e-4,
        help=(
            "additive dendritic Kp adaptation rate from correction-integral "
            "persistence; zero keeps fixed gains"
        ),
    )
    parser.add_argument("--minimum-dendritic-gain-ratio", type=float, default=0.25)
    parser.add_argument("--maximum-dendritic-gain-ratio", type=float, default=4.0)
    parser.add_argument(
        "--plasticity-replay-signal",
        choices=("requested", "applied"),
        default="requested",
    )
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--evaluation-clips", type=int, default=64)
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--progress-evaluation-clips", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--visualization-path")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--load-checkpoint")
    parser.add_argument("--checkpoint-interval", type=int, default=10_000)
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument(
        "--pruning-interval",
        type=int,
        default=0,
        help="periodic source-conditional trunk pruning interval; zero disables it",
    )
    parser.add_argument("--pruning-warmup", type=int, default=10_000)
    parser.add_argument(
        "--pruning-minimum-conditional-activity",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--pruning-minimum-source-opportunities",
        type=int,
        default=100,
    )
    parser.add_argument("--disable-plateau-stop", action="store_true")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    if args.checkpoint_interval < 0:
        parser.error("--checkpoint-interval must be nonnegative")
    if args.pruning_interval < 0:
        parser.error("--pruning-interval must be nonnegative")
    if args.pruning_warmup < 0:
        parser.error("--pruning-warmup must be nonnegative")
    if not 0 <= args.pruning_minimum_conditional_activity <= 1:
        parser.error("--pruning-minimum-conditional-activity must be in [0, 1]")
    if args.pruning_minimum_source_opportunities < 1:
        parser.error("--pruning-minimum-source-opportunities must be positive")
    if not 0 < args.sliding_threshold_gain <= 1:
        parser.error("--sliding-threshold-gain must be in (0, 1]")
    if not 0 <= args.minimum_ais_gain_ratio <= 1:
        parser.error("--minimum-ais-gain-ratio must be in [0, 1]")
    if args.correction_gain_adaptation_rate < 0:
        parser.error("--correction-gain-adaptation-rate must be nonnegative")
    if not 0 <= args.minimum_dendritic_gain_ratio <= 1:
        parser.error("--minimum-dendritic-gain-ratio must be in [0, 1]")
    if args.maximum_dendritic_gain_ratio < 1:
        parser.error("--maximum-dendritic-gain-ratio must be at least one")
    if args.output_connectivity is not None and not (0 < args.output_connectivity <= 1):
        parser.error("--output-connectivity must be in (0, 1]")
    if args.input_connectivity is not None and not (0 < args.input_connectivity <= 1):
        parser.error("--input-connectivity must be in (0, 1]")
    if args.fixed_velocities and args.maximum_dots > 2:
        parser.error("--fixed-velocities supports at most two dots")
    scene_options = MultiDotSceneOptions(
        fixed_intensity=args.fixed_intensity,
        boundary_mode=args.boundary_mode,
        fixed_velocities=args.fixed_velocities,
        allow_overlaps=not args.disallow_overlaps,
    )
    if args.load_checkpoint:
        checkpoint = load_experiment_checkpoint(args.load_checkpoint)
        if checkpoint.get("format_version") != 2:
            raise ValueError(
                "Checkpoint predates the position-aware Purkinje embedding and "
                "cannot continue with the changed embedding"
            )
        model = checkpoint["model"]
        readout = checkpoint["readout"]
        spec = checkpoint["spec"]
        initial = checkpoint["initial_metrics"]
        maturation = checkpoint.get("maturation", MaturationGate())
        plateau = checkpoint.get("plateau", PlateauDetector())
        start_observation = int(checkpoint.get("observation", 0))
        training_generator = torch.Generator()
        training_generator.set_state(checkpoint["training_generator_state"])
        saved_arguments = checkpoint.get("arguments", {})
        for name in (
            "frame_count",
            "minimum_dots",
            "task_samples",
            "task_correction_budget",
            "frozen_task_boundary",
            "plasticity_replay_signal",
            "disable_dendritic_plasticity",
            "disable_ais_homeostasis",
            "sliding_threshold_gain",
            "minimum_ais_gain_ratio",
            "correction_gain_adaptation_rate",
            "minimum_dendritic_gain_ratio",
            "maximum_dendritic_gain_ratio",
            "output_from_all_hidden",
            "fixed_intensity",
            "boundary_mode",
            "fixed_velocities",
            "disallow_overlaps",
        ):
            if name in saved_arguments:
                setattr(args, name, saved_arguments[name])
        scene_options = MultiDotSceneOptions(
            fixed_intensity=args.fixed_intensity,
            boundary_mode=args.boundary_mode,
            fixed_velocities=args.fixed_velocities,
            allow_overlaps=not args.disallow_overlaps,
        )
        if (
            "minimum_ais_gain_ratio" not in saved_arguments
            and "minimum_homeostatic_gain_ratio" in saved_arguments
        ):
            args.minimum_ais_gain_ratio = saved_arguments[
                "minimum_homeostatic_gain_ratio"
            ]
        if "ais_activity_homeostasis" in saved_arguments:
            args.disable_ais_homeostasis = not saved_arguments[
                "ais_activity_homeostasis"
            ]
        if args.plasticity_replay_signal == "bounded":
            args.plasticity_replay_signal = "requested"
        model.plasticity_replay_signal = args.plasticity_replay_signal
        model.dendritic_plasticity = not args.disable_dendritic_plasticity
        model.ais_activity_homeostasis = not args.disable_ais_homeostasis
        model.sliding_threshold_gain = args.sliding_threshold_gain
        model.minimum_ais_gain_ratio = args.minimum_ais_gain_ratio
        model.correction_gain_adaptation_rate = args.correction_gain_adaptation_rate
        model.minimum_dendritic_gain_ratio = args.minimum_dendritic_gain_ratio
        model.maximum_dendritic_gain_ratio = args.maximum_dendritic_gain_ratio
        model._ensure_bcm_state()
        model._ensure_correction_gain_state()
        model._ensure_ais_state()
        print(
            f"Loaded checkpoint:      {args.load_checkpoint} "
            f"({start_observation} observations)"
        )
    else:
        spec = MultiDotEmbeddingSpec(
            max_dots=args.maximum_dots,
            maximum_speed=args.maximum_speed,
            grid_size=args.grid_size,
        )
        hidden_sides = contracting_hidden_sides(
            args.grid_size,
            args.hidden_size,
            args.hidden_layers,
        )
        model = DeepMovingDotPredictor(
            grid_size=args.grid_size,
            hidden_size=args.hidden_size,
            hidden_layer_count=args.hidden_layers,
            hidden_spatial_sides=hidden_sides,
            seed=args.seed,
            weight_learning_rate=args.weight_learning_rate,
            bias_proportional_gain=args.bias_proportional_gain,
            bias_integral_gain=args.bias_integral_gain,
            dendritic_plasticity=not args.disable_dendritic_plasticity,
            ais_activity_homeostasis=not args.disable_ais_homeostasis,
            minimum_ais_gain_ratio=args.minimum_ais_gain_ratio,
            sliding_threshold_gain=args.sliding_threshold_gain,
            correction_gain_adaptation_rate=(args.correction_gain_adaptation_rate),
            minimum_dendritic_gain_ratio=args.minimum_dendritic_gain_ratio,
            maximum_dendritic_gain_ratio=args.maximum_dendritic_gain_ratio,
            inhibitory_fraction=args.inhibitory_fraction,
            local_connectivity_fraction=args.local_connectivity,
            local_connectivity_sigma=args.local_connectivity_sigma,
            local_connectivity_scope="all",
            input_connectivity_fraction=args.input_connectivity,
            output_connectivity_fraction=args.output_connectivity,
            output_from_all_hidden=args.output_from_all_hidden,
            minimum_weight=args.minimum_weight,
            plasticity_replay_signal=args.plasticity_replay_signal,
        )
        readout = LayerTapReadout(
            args.hidden_layers,
            model.hidden_widths,
            hidden_spatial_shapes=model.hidden_spatial_shapes,
            tap_size=args.tap_size,
            output_size=spec.output_size,
            temporal_output_indices=spec.velocity_indices,
            seed=args.seed + 10_000,
            minimum_weight=args.minimum_weight,
        )
        calibration_generator = torch.Generator().manual_seed(args.seed + 1)
        calibration_clips = [
            sample_multi_dot_clip(
                calibration_generator,
                frame_count=args.frame_count,
                grid_size=args.grid_size,
                minimum_dots=args.minimum_dots,
                maximum_dots=args.maximum_dots,
                maximum_speed=args.maximum_speed,
                options=scene_options,
            )
            for _ in range(32)
        ]
        scenes = calibration_scenes(calibration_clips, 256)
        trunk_fan_in = model.normalize_initial_active_fan_in(
            scenes,
            target_activity=0.10,
        )
        inhibitory_scales = model.normalize_initial_inhibitory_balance(scenes)
        task_fan_in = readout.normalize_initial_active_fan_in(
            hidden_samples(model, scenes, maximum_samples=64),
            target_activity=0.10,
        )
        print(
            "Initial active fan-in: "
            + ", ".join(f"{value:.2f}" for value in trunk_fan_in)
        )
        print(
            "Inhibitory balance:    "
            + ", ".join(f"{value:.2f}x" for value in inhibitory_scales)
        )
        print(
            "Readout active fan-in: "
            + ", ".join(f"{value:.2f}" for value in task_fan_in)
        )
        print(
            "Hidden sides:           "
            + ", ".join(str(side) for side in model.hidden_spatial_sides or ())
        )
        print(
            "Hidden neurons:         "
            + ", ".join(str(width) for width in model.hidden_widths)
        )
        initial = evaluate_preserving_state(
            model,
            readout,
            spec,
            clips=args.evaluation_clips,
            frame_count=args.frame_count,
            minimum_dots=args.minimum_dots,
            scene_options=scene_options,
        )
        maturation = MaturationGate()
        plateau = PlateauDetector()
        start_observation = 0
        training_generator = torch.Generator().manual_seed(args.seed + 20_000)
    started = perf_counter()

    def save_checkpoint(
        observation: int,
        path: str | None = None,
    ) -> None:
        output_path = path or args.checkpoint_path
        if not output_path:
            return
        save_experiment_checkpoint(
            output_path,
            {
                "format_version": 2,
                "model": model,
                "readout": readout,
                "spec": spec,
                "initial_metrics": initial,
                "maturation": maturation,
                "plateau": plateau,
                "observation": observation,
                "training_generator_state": training_generator.get_state(),
                "arguments": vars(args),
            },
        )

    def report_progress(observation: int) -> None:
        progress = evaluate_preserving_state(
            model,
            readout,
            spec,
            clips=args.progress_evaluation_clips,
            frame_count=args.frame_count,
            minimum_dots=args.minimum_dots,
            scene_options=scene_options,
        )
        granule_score = 1.0 - (progress.residual_mse / progress.persistence_mse)
        purkinje_accuracy = 1.0 - progress.feature_mae
        purkinje_gain = 1.0 - progress.feature_mae / initial.feature_mae
        maturation.update(granule_score, purkinje_accuracy)
        granule_improved = granule_score >= plateau.granule_best + 0.005
        plateau.update(granule_score, purkinje_accuracy)
        elapsed = perf_counter() - started
        print(
            f"{observation:>8} observations | "
            f"granule={granule_score:.1%} "
            f"purkinje={purkinje_accuracy:.1%} "
            f"purkinje-gain={purkinje_gain:.1%} "
            f"count={progress.count_accuracy:.1%} "
            f"velocity={progress.velocity_accuracy:.1%} "
            f"activity="
            + "/".join(f"{value:.1%}" for value in progress.hidden_activity)
            + f" | {observation / elapsed:.1f} obs/s",
            flush=True,
        )
        if (
            args.checkpoint_path
            and args.checkpoint_interval
            and observation % args.checkpoint_interval == 0
        ):
            save_checkpoint(observation)
        if args.checkpoint_path and granule_improved:
            latest = Path(args.checkpoint_path)
            best = latest.with_name(f"{latest.stem}.best{latest.suffix}")
            save_checkpoint(observation, str(best))

    if args.evaluation_only:
        trained_observations = start_observation
    else:
        trained_observations = train(
            model,
            readout,
            spec,
            observations=args.observations,
            frame_count=args.frame_count,
            minimum_dots=args.minimum_dots,
            scene_options=scene_options,
            task_samples=args.task_samples,
            task_correction_budget=args.task_correction_budget,
            update_trunk_from_task=not args.frozen_task_boundary,
            seed=args.seed + 20_000,
            start_observation=start_observation,
            generator=training_generator,
            progress_interval=(
                args.progress_interval if args.progress_interval > 0 else None
            ),
            progress_callback=report_progress,
            pruning_ready=(
                None if args.pruning_interval else lambda: maturation.mature
            ),
            stop_ready=(
                None
                if args.disable_plateau_stop
                else lambda: plateau.plateaued(
                    require_purkinje=args.task_correction_budget > 0
                )
            ),
            pruning_interval=args.pruning_interval,
            pruning_warmup=args.pruning_warmup,
            pruning_minimum_conditional_activity=(
                args.pruning_minimum_conditional_activity
            ),
            pruning_minimum_source_opportunities=(
                args.pruning_minimum_source_opportunities
            ),
        )
        save_checkpoint(trained_observations)
    elapsed = perf_counter() - started
    metrics = evaluate_preserving_state(
        model,
        readout,
        spec,
        clips=args.evaluation_clips,
        frame_count=args.frame_count,
        minimum_dots=args.minimum_dots,
        scene_options=scene_options,
    )
    persistence_gain = 1.0 - metrics.residual_mse / metrics.persistence_mse
    feature_accuracy = 1.0 - metrics.feature_mae
    feature_gain = 1.0 - metrics.feature_mae / initial.feature_mae
    rollout_gain = 1.0 - (metrics.rollout_mse / metrics.rollout_persistence_mse)
    print(f"Embedding dimensions:   {spec.output_size}")
    print(f"Training observations:  {trained_observations}")
    print(f"Training seconds:       {elapsed:.2f}")
    if not args.evaluation_only:
        print(f"Observations/second:    {trained_observations / elapsed:.2f}")
    print(f"Residual MSE:           {metrics.residual_mse:.6f}")
    print(f"Granule score:          {persistence_gain:.1%}")
    print(f"Rollout MSE:            {metrics.rollout_mse:.6f}")
    print(f"Rollout gain:           {rollout_gain:.1%}")
    print(f"Bounce target MAE:      {metrics.bouncing_target_mae:.3f}")
    print(f"Wrap target MAE:        {metrics.wrapping_target_mae:.3f}")
    print(f"Count accuracy:         {metrics.count_accuracy:.1%}")
    print(f"Count MAE:              {metrics.count_mae:.3f}")
    print(f"Velocity accuracy:      {metrics.velocity_accuracy:.1%}")
    print(f"Velocity MAE:           {metrics.velocity_mae:.3f}")
    print(f"Continuous velocity MAE:{metrics.continuous_velocity_mae:>8.3f}")
    print(f"Opacity MAE:            {metrics.opacity_mae:.3f}")
    print(f"Physics accuracy:       {metrics.physics_accuracy:.1%}")
    print(f"Purkinje accuracy:      {feature_accuracy:.1%}")
    print(f"Purkinje gain:          {feature_gain:.1%}")
    print(
        "Initial task metrics:  "
        f"count={initial.count_accuracy:.1%} "
        f"count-mae={initial.count_mae:.3f} "
        f"velocity={initial.velocity_accuracy:.1%} "
        f"velocity-mae={initial.velocity_mae:.3f} "
        f"continuous-velocity-mae={initial.continuous_velocity_mae:.3f} "
        f"opacity-mae={initial.opacity_mae:.3f} "
        f"physics={initial.physics_accuracy:.1%} "
        f"feature-accuracy={1.0 - initial.feature_mae:.1%}"
    )
    print(
        "Hidden activity:       "
        + ", ".join(f"{value:.1%}" for value in metrics.hidden_activity)
    )
    print(
        "Edge activity:         "
        + ", ".join(f"{value:.1%}" for value in metrics.edge_activity)
    )
    diagnostics = readout.correction_diagnostics()
    print(
        "Task correction mean:  "
        + ", ".join(f"{value:.6f}" for value in diagnostics.mean_absolute_correction)
    )
    for index, (layer, weight) in enumerate(
        zip(model.layers, model.layer_weight_diagnostics())
    ):
        nonpositive = float((layer.weight <= 0).float().mean().item())
        print(
            f"Layer {index} weights:    "
            f"mean-|dw|={weight.mean_absolute_change:.6f} "
            f"nonpositive={nonpositive:.1%} "
            f"p10/50/90={weight.weight_p10:.4f}/"
            f"{weight.weight_median:.4f}/{weight.weight_p90:.4f}"
        )
    if not args.disable_ais_homeostasis:
        for index, threshold in enumerate(model.ais_threshold):
            threshold_quantiles = torch.quantile(
                threshold,
                threshold.new_tensor([0.5, 0.9]),
            )
            print(
                f"Layer {index} AIS:        "
                f"threshold-p50/90={threshold_quantiles[0]:.4f}/"
                f"{threshold_quantiles[1]:.4f}"
            )
    if args.correction_gain_adaptation_rate > 0:
        for index, (bias_gain, weight_gain) in enumerate(
            zip(
                model.neuron_dendritic_bias_gain,
                model.neuron_dendritic_weight_gain,
            )
        ):
            bias_ratio = bias_gain / model.bias_proportional_gain
            weight_ratio = weight_gain / model.weight_learning_rate
            print(
                f"Layer {index} dendritic Kp: "
                f"bias-ratio-p50/90={torch.quantile(bias_ratio, 0.5):.2f}/"
                f"{torch.quantile(bias_ratio, 0.9):.2f} "
                f"weight-ratio-p50/90={torch.quantile(weight_ratio, 0.5):.2f}/"
                f"{torch.quantile(weight_ratio, 0.9):.2f}"
            )
    if args.visualization_path:
        path = save_task_focus_animation(
            model,
            readout,
            spec,
            path=args.visualization_path,
            frame_count=args.frame_count,
            minimum_dots=args.minimum_dots,
            task_correction_gain=args.task_correction_budget
            / max(args.task_samples, 1),
            seed=args.seed + 40_000,
            scene_options=scene_options,
        )
        print(f"Task focus animation:   {path}")


if __name__ == "__main__":
    main()
