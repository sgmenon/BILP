"""Unified simulation and trajectory sampling for moving-dot environments.

Provides single-dot and multi-dot 2D motion simulators with elastic reflection,
toroidal wrapping, and multi-object scene generation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from experiments.common.unordered_slots import minimum_cost_assignment

# -----------------------------------------------------------------------------
# Single Moving Dot Simulation
# -----------------------------------------------------------------------------

DIRECTIONS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass(frozen=True)
class DotState:
    row: int
    column: int
    row_velocity: int
    column_velocity: int


def frame_from_state(state: DotState, grid_size: int) -> Tensor:
    """Render a single dot at (state.row, state.column) on a grid_size x grid_size frame."""
    frame = torch.zeros(grid_size, grid_size)
    frame[state.row, state.column] = 1.0
    return frame


def advance(state: DotState, grid_size: int) -> DotState:
    """Advance a single dot by its velocity with elastic boundary reflection."""
    row_velocity = state.row_velocity
    column_velocity = state.column_velocity
    next_row = state.row + row_velocity
    next_column = state.column + column_velocity

    if next_row < 0 or next_row >= grid_size:
        row_velocity *= -1
        next_row = state.row + row_velocity
    if next_column < 0 or next_column >= grid_size:
        column_velocity *= -1
        next_column = state.column + column_velocity

    return DotState(
        row=next_row,
        column=next_column,
        row_velocity=row_velocity,
        column_velocity=column_velocity,
    )


def random_state(generator: torch.Generator, grid_size: int) -> DotState:
    """Sample a random initial position and velocity for a single dot."""
    direction_index = int(
        torch.randint(len(DIRECTIONS), (), generator=generator).item()
    )
    row_velocity, column_velocity = DIRECTIONS[direction_index]
    return DotState(
        row=int(torch.randint(grid_size, (), generator=generator).item()),
        column=int(torch.randint(grid_size, (), generator=generator).item()),
        row_velocity=row_velocity,
        column_velocity=column_velocity,
    )


def sample_transition(
    generator: torch.Generator,
    grid_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample a 3-frame transition (previous, current, next) from a random start."""
    previous_state = random_state(generator, grid_size)
    current_state = advance(previous_state, grid_size)
    next_state = advance(current_state, grid_size)
    return (
        frame_from_state(previous_state, grid_size),
        frame_from_state(current_state, grid_size),
        frame_from_state(next_state, grid_size),
    )


def sample_trajectory(
    generator: torch.Generator,
    grid_size: int,
    frame_count: int = 10,
) -> list[Tensor]:
    """Generate consecutive frames from one randomly chosen initial state."""
    if frame_count < 3:
        raise ValueError("A training trajectory needs at least three frames")

    state = random_state(generator, grid_size)
    frames = [frame_from_state(state, grid_size)]
    for _ in range(frame_count - 1):
        state = advance(state, grid_size)
        frames.append(frame_from_state(state, grid_size))
    return frames


# -----------------------------------------------------------------------------
# Multi Moving Dot Simulation
# -----------------------------------------------------------------------------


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


@dataclass(frozen=True)
class MultiDotSceneOptions:
    fixed_intensity: bool = False
    boundary_mode: str = "mixed"
    fixed_velocities: bool = False
    allow_overlaps: bool = True

    def __post_init__(self) -> None:
        if self.boundary_mode not in {"mixed", "reflect", "wrap"}:
            raise ValueError("boundary_mode must be mixed, reflect, or wrap")


def _reflect(position: int, velocity: int, grid_size: int) -> tuple[int, int]:
    """Reflect a coordinate with velocity within [0, grid_size - 1]."""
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
    options: MultiDotSceneOptions = MultiDotSceneOptions(),
) -> tuple[MultiDotState, ...]:
    """Sample speed-ranked dots with unique magnitudes and mixed physics."""
    if not 1 <= minimum_dots <= maximum_dots:
        raise ValueError("Need between one and maximum_dots dots")
    candidates: dict[int, list[tuple[int, int]]] = {}
    for row_velocity in range(-maximum_speed, maximum_speed + 1):
        for column_velocity in range(-maximum_speed, maximum_speed + 1):
            speed_squared = row_velocity**2 + column_velocity**2
            if speed_squared:
                candidates.setdefault(speed_squared, []).append(
                    (row_velocity, column_velocity)
                )
    if not options.fixed_velocities and len(candidates) < maximum_dots:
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
    fixed_velocities = ((0, 1), (1, 0))
    if options.fixed_velocities and dot_count > len(fixed_velocities):
        raise ValueError("Fixed-velocity scenes support at most two dots")
    states: list[MultiDotState] = []
    for index, magnitude_index in enumerate(chosen.tolist()):
        if options.fixed_velocities:
            velocity = fixed_velocities[index]
        else:
            velocities = candidates[magnitudes[magnitude_index]]
            velocity = velocities[
                int(torch.randint(len(velocities), (), generator=generator).item())
            ]
        if options.boundary_mode == "reflect":
            wraps = False
        elif options.boundary_mode == "wrap":
            wraps = True
        else:
            wraps = index == 1 or (
                index > 1 and bool(torch.randint(2, (), generator=generator).item())
            )
        states.append(
            MultiDotState(
                row=int(torch.randint(grid_size, (), generator=generator).item()),
                column=int(torch.randint(grid_size, (), generator=generator).item()),
                row_velocity=velocity[0],
                column_velocity=velocity[1],
                intensity=(
                    255
                    if options.fixed_intensity
                    else int(torch.randint(200, 256, (), generator=generator).item())
                ),
                wraps=wraps,
            )
        )
    return tuple(states)


def sample_multi_dot_clip(
    generator: torch.Generator,
    *,
    frame_count: int = 12,
    grid_size: int = 16,
    minimum_dots: int = 2,
    maximum_dots: int = 6,
    maximum_speed: int = 3,
    options: MultiDotSceneOptions = MultiDotSceneOptions(),
) -> MultiDotClip:
    """Sample a sequence of frames with multiple dots obeying reflection or wrapping."""
    if frame_count < 3:
        raise ValueError("A clip needs at least three frames")
    for _ in range(1_000):
        states = random_scene(
            generator,
            grid_size=grid_size,
            minimum_dots=minimum_dots,
            maximum_dots=maximum_dots,
            maximum_speed=maximum_speed,
            options=options,
        )
        state_history = [states]
        frames = [frame_from_dots(states, grid_size)]
        for _ in range(frame_count - 1):
            states = tuple(advance_dot(state, grid_size) for state in states)
            state_history.append(states)
            frames.append(frame_from_dots(states, grid_size))
        if options.allow_overlaps or all(
            len({(state.row, state.column) for state in scene}) == len(scene)
            for scene in state_history
        ):
            return MultiDotClip(
                frames=torch.stack(frames),
                states=tuple(state_history),
            )
    raise RuntimeError("Could not sample a non-overlapping clip")


@dataclass(frozen=True)
class MultiDotEmbeddingSpec:
    max_dots: int = 6
    maximum_speed: int = 3
    grid_size: int = 16

    slot_size = 10

    @property
    def output_size(self) -> int:
        return 1 + self.slot_size * self.max_dots

    @property
    def velocity_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for slot in range(self.max_dots)
            for index in range(
                1 + self.slot_size * slot + 4,
                1 + self.slot_size * slot + 8,
            )
        )

    def _object_tensor(
        self,
        state: MultiDotState,
    ) -> Tensor:
        position_scale = max(self.grid_size - 1, 1)
        return torch.tensor(
            [
                1.0,
                (state.intensity - 200) / 55.0,
                state.column / position_scale,
                state.row / position_scale,
                max(state.column_velocity, 0) / self.maximum_speed,
                max(-state.column_velocity, 0) / self.maximum_speed,
                max(state.row_velocity, 0) / self.maximum_speed,
                max(-state.row_velocity, 0) / self.maximum_speed,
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
        predicted_slots = (
            prediction[1:].reshape(self.max_dots, self.slot_size).detach().cpu()
        )
        desired = torch.stack(
            [self._object_tensor(state) for state in states[:object_count]]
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
        valid[1 :: self.slot_size] = True
        slots = (
            self.assignment(states, prediction)
            if prediction is not None
            else tuple(range(dot_count))
        )
        for state, slot in zip(states[:dot_count], slots):
            cursor = 1 + self.slot_size * slot
            values[cursor : cursor + self.slot_size] = self._object_tensor(state)
            valid[cursor : cursor + self.slot_size] = True
        return values, valid

    def group_weights(self) -> Tensor:
        """Give count, appearance, position, velocity, and physics equal budgets."""
        weights = torch.zeros(self.output_size)
        weights[0] = 1.0
        for slot in range(self.max_dots):
            cursor = 1 + self.slot_size * slot
            weights[cursor : cursor + 2] = 1.0 / (2 * self.max_dots)
            weights[cursor + 2 : cursor + 4] = 1.0 / (2 * self.max_dots)
            weights[cursor + 4 : cursor + 8] = 1.0 / (4 * self.max_dots)
            weights[cursor + 8 : cursor + 10] = 1.0 / (2 * self.max_dots)
        return weights
