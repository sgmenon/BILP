"""Small multi-object video generator with mixed boundary physics."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from experiments.common.unordered_slots import minimum_cost_assignment


@dataclass(frozen=True)
class MultiDotState:
    row: int
    column: int
    row_velocity: int
    column_velocity: int
    intensity: int
    wraps: bool

    @property
    def speed_squared(self) -> int:
        return self.row_velocity**2 + self.column_velocity**2


@dataclass(frozen=True)
class MultiDotClip:
    frames: Tensor
    states: tuple[tuple[MultiDotState, ...], ...]


def _reflect(position: int, velocity: int, grid_size: int) -> tuple[int, int]:
    next_position = position + velocity
    while next_position < 0 or next_position >= grid_size:
        if next_position < 0:
            next_position = -next_position
            velocity = -velocity
        if next_position >= grid_size:
            next_position = 2 * (grid_size - 1) - next_position
            velocity = -velocity
    return next_position, velocity


def advance_dot(state: MultiDotState, grid_size: int) -> MultiDotState:
    """Advance one dot using toroidal wrapping or elastic reflection."""
    if state.wraps:
        row = (state.row + state.row_velocity) % grid_size
        column = (state.column + state.column_velocity) % grid_size
        row_velocity = state.row_velocity
        column_velocity = state.column_velocity
    else:
        row, row_velocity = _reflect(
            state.row,
            state.row_velocity,
            grid_size,
        )
        column, column_velocity = _reflect(
            state.column,
            state.column_velocity,
            grid_size,
        )
    return MultiDotState(
        row=row,
        column=column,
        row_velocity=row_velocity,
        column_velocity=column_velocity,
        intensity=state.intensity,
        wraps=state.wraps,
    )


def frame_from_dots(
    states: tuple[MultiDotState, ...],
    grid_size: int,
) -> Tensor:
    """Render overlapping dots with maximum, rather than additive, intensity."""
    frame = torch.zeros(grid_size, grid_size)
    for state in states:
        frame[state.row, state.column] = max(
            float(frame[state.row, state.column]),
            state.intensity / 255.0,
        )
    return frame


def random_scene(
    generator: torch.Generator,
    *,
    grid_size: int = 16,
    minimum_dots: int = 2,
    maximum_dots: int = 6,
    maximum_speed: int = 3,
) -> tuple[MultiDotState, ...]:
    """Sample speed-ranked dots with unique magnitudes and mixed physics."""
    if not 2 <= minimum_dots <= maximum_dots:
        raise ValueError("Need between two and maximum_dots dots")
    candidates: dict[int, list[tuple[int, int]]] = {}
    for row_velocity in range(-maximum_speed, maximum_speed + 1):
        for column_velocity in range(-maximum_speed, maximum_speed + 1):
            speed_squared = row_velocity**2 + column_velocity**2
            if speed_squared:
                candidates.setdefault(speed_squared, []).append(
                    (row_velocity, column_velocity)
                )
    if len(candidates) < maximum_dots:
        raise ValueError("maximum_speed does not provide enough unique speeds")
    dot_count = int(
        torch.randint(
            minimum_dots,
            maximum_dots + 1,
            (),
            generator=generator,
        ).item()
    )
    magnitudes = sorted(candidates)
    chosen = torch.randperm(len(magnitudes), generator=generator)[:dot_count]
    states: list[MultiDotState] = []
    for index, magnitude_index in enumerate(chosen.tolist()):
        velocities = candidates[magnitudes[magnitude_index]]
        velocity = velocities[
            int(torch.randint(len(velocities), (), generator=generator).item())
        ]
        states.append(
            MultiDotState(
                row=int(torch.randint(grid_size, (), generator=generator).item()),
                column=int(torch.randint(grid_size, (), generator=generator).item()),
                row_velocity=velocity[0],
                column_velocity=velocity[1],
                intensity=int(torch.randint(200, 256, (), generator=generator).item()),
                wraps=(
                    index == 1
                    or (
                        index > 1
                        and bool(torch.randint(2, (), generator=generator).item())
                    )
                ),
            )
        )
    # The first sampled dot reflects and the second wraps. Object order carries
    # no learning meaning; embedding targets are matched as an unordered set.
    return tuple(states)


def sample_multi_dot_clip(
    generator: torch.Generator,
    *,
    frame_count: int = 12,
    grid_size: int = 16,
    minimum_dots: int = 2,
    maximum_dots: int = 6,
    maximum_speed: int = 3,
) -> MultiDotClip:
    if frame_count < 3:
        raise ValueError("A clip needs at least three frames")
    states = random_scene(
        generator,
        grid_size=grid_size,
        minimum_dots=minimum_dots,
        maximum_dots=maximum_dots,
        maximum_speed=maximum_speed,
    )
    state_history = [states]
    frames = [frame_from_dots(states, grid_size)]
    for _ in range(frame_count - 1):
        states = tuple(advance_dot(state, grid_size) for state in states)
        state_history.append(states)
        frames.append(frame_from_dots(states, grid_size))
    return MultiDotClip(
        frames=torch.stack(frames),
        states=tuple(state_history),
    )


@dataclass(frozen=True)
class MultiDotEmbeddingSpec:
    max_dots: int = 6
    maximum_speed: int = 3

    @property
    def output_size(self) -> int:
        # Count plus presence, opacity, signed x/y velocity, and two boundary
        # physics channels for every object slot.
        return 1 + 8 * self.max_dots

    @property
    def velocity_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for slot in range(self.max_dots)
            for index in range(1 + 8 * slot + 2, 1 + 8 * slot + 6)
        )

    @staticmethod
    def _object_tensor(
        state: MultiDotState,
        maximum_speed: int,
    ) -> Tensor:
        return torch.tensor(
            [
                1.0,
                (state.intensity - 200) / 55.0,
                max(state.column_velocity, 0) / maximum_speed,
                max(-state.column_velocity, 0) / maximum_speed,
                max(state.row_velocity, 0) / maximum_speed,
                max(-state.row_velocity, 0) / maximum_speed,
                float(not state.wraps),
                float(state.wraps),
            ],
            dtype=torch.float32,
        )

    def assignment(
        self,
        states: tuple[MultiDotState, ...],
        prediction: Tensor,
    ) -> tuple[int, ...]:
        """Minimum-cost assignment from unordered objects to output slots."""
        object_count = min(len(states), self.max_dots)
        predicted_slots = prediction[1:].reshape(self.max_dots, 8).detach().cpu()
        desired = torch.stack(
            [
                self._object_tensor(state, self.maximum_speed)
                for state in states[:object_count]
            ]
        )
        return minimum_cost_assignment(torch.cdist(desired, predicted_slots, p=1))

    def target(
        self,
        states: tuple[MultiDotState, ...],
        prediction: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        values = torch.zeros(self.output_size)
        valid = torch.zeros(self.output_size, dtype=torch.bool)
        dot_count = min(len(states), self.max_dots)
        values[0] = dot_count / self.max_dots
        valid[0] = True
        valid[1::8] = True
        slots = (
            self.assignment(states, prediction)
            if prediction is not None
            else tuple(range(dot_count))
        )
        for state, slot in zip(states[:dot_count], slots):
            cursor = 1 + 8 * slot
            values[cursor : cursor + 8] = self._object_tensor(
                state,
                self.maximum_speed,
            )
            valid[cursor : cursor + 8] = True
        return values, valid

    def group_weights(self) -> Tensor:
        """Give count, appearance, velocity, and physics equal budgets."""
        weights = torch.zeros(self.output_size)
        weights[0] = 1.0
        for slot in range(self.max_dots):
            cursor = 1 + 8 * slot
            weights[cursor : cursor + 2] = 1.0 / (2 * self.max_dots)
            weights[cursor + 2 : cursor + 6] = 1.0 / (4 * self.max_dots)
            weights[cursor + 6 : cursor + 8] = 1.0 / (2 * self.max_dots)
        return weights
