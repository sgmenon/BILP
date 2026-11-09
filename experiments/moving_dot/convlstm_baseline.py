"""Parameter-matched ConvLSTM baseline for the multi-dot experiment."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from experiments.moving_dot.multi_dot_data import (
    MultiDotEmbeddingSpec,
    MultiDotState,
    sample_multi_dot_clip,
)


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        value: Tensor,
        state: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, Tensor]:
        if state is None:
            shape = (
                value.shape[0],
                self.hidden_channels,
                value.shape[2],
                value.shape[3],
            )
            hidden = value.new_zeros(shape)
            memory = value.new_zeros(shape)
        else:
            hidden, memory = state
        input_gate, forget_gate, candidate, output_gate = self.gates(
            torch.cat([value, hidden], dim=1)
        ).chunk(4, dim=1)
        memory = torch.sigmoid(forget_gate) * memory + torch.sigmoid(
            input_gate
        ) * torch.tanh(candidate)
        hidden = torch.sigmoid(output_gate) * torch.tanh(memory)
        return hidden, memory


class MultiDotConvLSTM(nn.Module):
    def __init__(
        self,
        *,
        hidden_channels: int,
        embedding_size: int,
        embedding_pool_size: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.embedding_pool_size = embedding_pool_size
        self.cell = ConvLSTMCell(1, hidden_channels)
        self.embedding_head = nn.Linear(
            hidden_channels * embedding_pool_size**2,
            embedding_size,
        )

    def forward_step(
        self,
        frame: Tensor,
        state: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        hidden, memory = self.cell(frame, state)
        pooled = nn.functional.adaptive_max_pool2d(
            hidden,
            self.embedding_pool_size,
        )
        embedding = torch.sigmoid(self.embedding_head(pooled.flatten(1)))
        return embedding, (hidden, memory)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_matched_model(
    *,
    target_parameters: int,
    embedding_size: int,
) -> MultiDotConvLSTM:
    if target_parameters < 1:
        raise ValueError("target_parameters must be positive")
    candidates = [
        MultiDotConvLSTM(
            hidden_channels=channels,
            embedding_size=embedding_size,
        )
        for channels in range(1, 257)
    ]
    return min(
        candidates,
        key=lambda model: abs(parameter_count(model) - target_parameters),
    )


def _embedding_targets(
    spec: MultiDotEmbeddingSpec,
    states: list[tuple[MultiDotState, ...]],
    prediction: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    targets = []
    valid = []
    for item_states, item_prediction in zip(states, prediction):
        target, item_valid = spec.target(item_states, item_prediction)
        targets.append(target)
        valid.append(item_valid)
    return torch.stack(targets).to(device), torch.stack(valid).to(device)


def structured_embedding_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    spec: MultiDotEmbeddingSpec,
) -> Tensor:
    """Balance semantic groups and sparse signed velocity classes."""
    appearance_indices = []
    position_indices = []
    velocity_indices = []
    physics_indices = []
    for slot in range(spec.max_dots):
        cursor = 1 + spec.slot_size * slot
        appearance_indices.extend((cursor, cursor + 1))
        position_indices.extend((cursor + 2, cursor + 3))
        velocity_indices.extend(range(cursor + 4, cursor + 8))
        physics_indices.extend((cursor + 8, cursor + 9))

    def masked_mean(value: Tensor, indices: list[int]) -> Tensor:
        selected_valid = valid[:, indices]
        return (
            value[:, indices] * selected_valid
        ).sum() / selected_valid.sum().clamp_min(1)

    square_error = (prediction - target).square()
    count_loss = square_error[:, 0].mean()
    appearance_loss = masked_mean(square_error, appearance_indices)
    position_loss = masked_mean(square_error, position_indices)
    velocity_bce = nn.functional.binary_cross_entropy(
        prediction[:, velocity_indices],
        target[:, velocity_indices],
        reduction="none",
    )
    velocity_positive_weight = torch.where(
        target[:, velocity_indices] > 0.5,
        4.0,
        1.0,
    )
    velocity_loss = (
        velocity_bce * velocity_positive_weight * valid[:, velocity_indices]
    ).sum() / valid[:, velocity_indices].sum().clamp_min(1)
    physics_bce = nn.functional.binary_cross_entropy(
        prediction[:, physics_indices],
        target[:, physics_indices],
        reduction="none",
    )
    physics_valid = valid[:, physics_indices]
    physics_loss = (physics_bce * physics_valid).sum() / physics_valid.sum().clamp_min(
        1
    )
    return (
        count_loss + appearance_loss + position_loss + velocity_loss + physics_loss
    ) / 5


def train(
    model: MultiDotConvLSTM,
    spec: MultiDotEmbeddingSpec,
    *,
    observations: int,
    batch_size: int,
    frame_count: int,
    grid_size: int,
    minimum_dots: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
    progress_interval: int = 10_000,
) -> int:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    completed = 0
    next_progress = progress_interval
    model.train()
    while completed < observations:
        transitions_per_clip = frame_count - 2
        remaining_clips = max(
            1,
            (observations - completed + transitions_per_clip - 1)
            // transitions_per_clip,
        )
        current_batch = min(batch_size, remaining_clips)
        clips = [
            sample_multi_dot_clip(
                generator,
                frame_count=frame_count,
                grid_size=grid_size,
                minimum_dots=minimum_dots,
                maximum_dots=spec.max_dots,
                maximum_speed=spec.maximum_speed,
            )
            for _ in range(current_batch)
        ]
        frames = torch.stack([clip.frames for clip in clips]).to(device).unsqueeze(2)
        state: tuple[Tensor, Tensor] | None = None
        _, state = model.forward_step(frames[:, 0], state)
        embedding_losses = []
        used_transitions = min(
            transitions_per_clip,
            max(1, (observations - completed) // current_batch),
        )
        for frame_index in range(1, 1 + used_transitions):
            embedding, state = model.forward_step(
                frames[:, frame_index],
                state,
            )
            targets, valid = _embedding_targets(
                spec,
                [clip.states[frame_index] for clip in clips],
                embedding.detach(),
                device,
            )
            embedding_losses.append(
                structured_embedding_loss(embedding, targets, valid, spec)
            )
        embedding_loss = torch.stack(embedding_losses).mean()
        optimizer.zero_grad()
        embedding_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        completed += current_batch * used_transitions
        if progress_interval and completed >= next_progress:
            print(
                f"{completed:>8} observations | "
                f"embedding-loss={embedding_loss.item():.4f}",
                flush=True,
            )
            while next_progress <= completed:
                next_progress += progress_interval
    return completed


@dataclass(frozen=True)
class ConvLSTMMetrics:
    feature_mae: float
    count_accuracy: float
    count_mae: float
    velocity_accuracy: float
    velocity_mae: float
    opacity_mae: float
    physics_accuracy: float


def _velocity(output: Tensor, spec: MultiDotEmbeddingSpec, slot: int) -> Tensor:
    start = 1 + spec.slot_size * slot + 4
    encoded = output[start : start + 4] * spec.maximum_speed
    return torch.stack([encoded[2] - encoded[3], encoded[0] - encoded[1]])


@torch.no_grad()
def evaluate(
    model: MultiDotConvLSTM,
    spec: MultiDotEmbeddingSpec,
    *,
    clips: int,
    frame_count: int,
    grid_size: int,
    minimum_dots: int,
    seed: int,
    device: torch.device,
) -> ConvLSTMMetrics:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    group_weights = spec.group_weights().to(device)
    feature_error = 0.0
    feature_count = 0
    count_error = velocity_error = opacity_error = 0.0
    opacity_count = 0
    count_correct = velocity_correct = velocity_count = 0
    physics_correct = physics_count = 0
    for _ in range(clips):
        clip = sample_multi_dot_clip(
            generator,
            frame_count=frame_count,
            grid_size=grid_size,
            minimum_dots=minimum_dots,
            maximum_dots=spec.max_dots,
            maximum_speed=spec.maximum_speed,
        )
        frames = clip.frames.to(device).unsqueeze(1)
        state: tuple[Tensor, Tensor] | None = None
        _, state = model.forward_step(frames[0:1], state)
        for frame_index in range(1, frame_count - 1):
            embedding_batch, state = model.forward_step(
                frames[frame_index : frame_index + 1],
                state,
            )
            embedding = embedding_batch[0]
            target, valid = spec.target(clip.states[frame_index], embedding)
            target = target.to(device)
            valid = valid.to(device)
            weights = valid * group_weights
            feature_error += float(
                ((embedding - target).abs() * weights).sum().item()
                / weights.sum().clamp_min(1e-12).item()
            )
            feature_count += 1
            count_correct += int(
                round(float(embedding[0].item()) * spec.max_dots)
                == len(clip.states[frame_index])
            )
            count_error += abs(
                float(embedding[0].item()) * spec.max_dots
                - len(clip.states[frame_index])
            )
            slots = spec.assignment(clip.states[frame_index], embedding)
            for dot, slot in zip(clip.states[frame_index], slots):
                desired_velocity = torch.tensor(
                    [dot.row_velocity, dot.column_velocity],
                    device=device,
                )
                velocity_correct += int(
                    torch.equal(
                        _velocity(embedding, spec, slot).round(), desired_velocity
                    )
                )
                velocity_error += float(
                    (_velocity(embedding, spec, slot).round() - desired_velocity)
                    .abs()
                    .mean()
                    .item()
                )
                velocity_count += 1
                cursor = 1 + spec.slot_size * slot
                opacity_error += abs(
                    float(embedding[cursor + 1].item()) - (dot.intensity - 200) / 55.0
                )
                opacity_count += 1
                predicted_wraps = int(embedding[cursor + 8 : cursor + 10].argmax()) == 1
                physics_correct += int(predicted_wraps == dot.wraps)
                physics_count += 1
    return ConvLSTMMetrics(
        feature_mae=feature_error / feature_count,
        count_accuracy=count_correct / feature_count,
        count_mae=count_error / feature_count,
        velocity_accuracy=velocity_correct / velocity_count,
        velocity_mae=velocity_error / velocity_count,
        opacity_mae=opacity_error / opacity_count,
        physics_accuracy=physics_correct / physics_count,
    )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--minimum-dots", type=int, default=2)
    parser.add_argument("--maximum-dots", type=int, default=2)
    parser.add_argument("--maximum-speed", type=int, default=1)
    parser.add_argument("--frame-count", type=int, default=12)
    parser.add_argument("--observations", type=int, default=45_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-parameters", type=int, default=25_000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--evaluation-clips", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    spec = MultiDotEmbeddingSpec(
        max_dots=args.maximum_dots,
        maximum_speed=args.maximum_speed,
        grid_size=args.grid_size,
    )
    model = parameter_matched_model(
        target_parameters=args.target_parameters,
        embedding_size=spec.output_size,
    ).to(device)
    print(f"Hidden channels:        {model.hidden_channels}")
    print(f"Trainable parameters:   {parameter_count(model)}")
    initial = evaluate(
        model,
        spec,
        clips=args.evaluation_clips,
        frame_count=args.frame_count,
        grid_size=args.grid_size,
        minimum_dots=args.minimum_dots,
        seed=30_003,
        device=device,
    )
    trained = train(
        model,
        spec,
        observations=args.observations,
        batch_size=args.batch_size,
        frame_count=args.frame_count,
        grid_size=args.grid_size,
        minimum_dots=args.minimum_dots,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=device,
    )
    metrics = evaluate(
        model,
        spec,
        clips=args.evaluation_clips,
        frame_count=args.frame_count,
        grid_size=args.grid_size,
        minimum_dots=args.minimum_dots,
        seed=30_003,
        device=device,
    )
    print(f"Training observations:  {trained}")
    print(f"Purkinje accuracy:      {1.0 - metrics.feature_mae:.1%}")
    print(
        "Purkinje gain:          "
        f"{1.0 - metrics.feature_mae / initial.feature_mae:.1%}"
    )
    print(f"Count accuracy:         {metrics.count_accuracy:.1%}")
    print(f"Count MAE:              {metrics.count_mae:.3f}")
    print(f"Velocity accuracy:      {metrics.velocity_accuracy:.1%}")
    print(f"Velocity MAE:           {metrics.velocity_mae:.3f}")
    print(f"Opacity MAE:            {metrics.opacity_mae:.3f}")
    print(f"Physics accuracy:       {metrics.physics_accuracy:.1%}")


if __name__ == "__main__":
    main()
