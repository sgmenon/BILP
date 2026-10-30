"""Fixed-width object-state targets for Purkinje-like side readouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from experiments.common.unordered_slots import minimum_cost_assignment
from experiments.video.physion_data import PhysicsSequence


@dataclass(frozen=True)
class EmbeddingTarget:
    values: Tensor
    valid: Tensor


@dataclass(frozen=True)
class PhysicsEmbeddingSpec:
    max_objects: int
    horizons: tuple[int, ...]
    position_scale: float
    velocity_scale: float
    depth_scale: float
    trajectory_scale: float

    @property
    def object_width(self) -> int:
        # Presence, target/zone roles, depth, position +/-, velocity +/-,
        # future displacement +/-, forward orientation +/-, and touching.
        return 4 + 6 + 6 + 6 * len(self.horizons) + 6 + 1

    @property
    def output_size(self) -> int:
        # Object slots plus count, instantaneous target-zone contact, and
        # two-value eventual contact outcome.
        return self.max_objects * self.object_width + 4

    @classmethod
    def from_sequences(
        cls,
        sequences: list[PhysicsSequence],
        *,
        max_objects: int,
        horizons: tuple[int, ...],
    ) -> PhysicsEmbeddingSpec:
        if not sequences or max_objects < 1:
            raise ValueError("Need physics sequences and at least one object slot")
        if any(horizon < 1 for horizon in horizons):
            raise ValueError("Trajectory horizons must be positive")

        def maximum(arrays: list[np.ndarray]) -> float:
            return max(1e-6, max(float(np.abs(array).max()) for array in arrays))

        trajectory: list[np.ndarray] = []
        for sequence in sequences:
            for horizon in horizons:
                if sequence.positions.shape[0] > horizon:
                    trajectory.append(
                        sequence.positions[horizon:] - sequence.positions[:-horizon]
                    )
        return cls(
            max_objects=max_objects,
            horizons=horizons,
            position_scale=maximum([sequence.positions for sequence in sequences]),
            velocity_scale=maximum([sequence.velocities for sequence in sequences]),
            depth_scale=maximum([sequence.depths for sequence in sequences]),
            trajectory_scale=maximum(trajectory) if trajectory else 1.0,
        )

    @staticmethod
    def _signed(values: np.ndarray, scale: float) -> np.ndarray:
        normalized = np.clip(values / scale, -1.0, 1.0)
        return np.concatenate(
            [np.maximum(normalized, 0.0), np.maximum(-normalized, 0.0)]
        )

    def _object_target(
        self,
        sequence: PhysicsSequence,
        frame_index: int,
        object_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros(self.object_width, dtype=np.float32)
        valid = np.zeros(self.object_width, dtype=np.bool_)
        cursor = 0
        values[cursor] = 1.0
        valid[cursor] = True
        cursor += 1
        values[cursor] = float(object_index == 0)
        values[cursor + 1] = float(object_index == 1)
        valid[cursor : cursor + 2] = True
        cursor += 2
        values[cursor] = np.clip(
            sequence.depths[frame_index, object_index] / self.depth_scale,
            0.0,
            1.0,
        )
        valid[cursor] = True
        cursor += 1
        for vector, scale in (
            (sequence.positions[frame_index, object_index], self.position_scale),
            (sequence.velocities[frame_index, object_index], self.velocity_scale),
        ):
            values[cursor : cursor + 6] = self._signed(vector, scale)
            valid[cursor : cursor + 6] = True
            cursor += 6
        for horizon in self.horizons:
            future = frame_index + horizon
            if future < sequence.positions.shape[0]:
                displacement = (
                    sequence.positions[future, object_index]
                    - sequence.positions[frame_index, object_index]
                )
                values[cursor : cursor + 6] = self._signed(
                    displacement,
                    self.trajectory_scale,
                )
                valid[cursor : cursor + 6] = True
            cursor += 6
        values[cursor : cursor + 6] = self._signed(
            sequence.normals[frame_index, object_index],
            1.0,
        )
        valid[cursor : cursor + 6] = True
        cursor += 6
        values[cursor] = float(sequence.touching[frame_index, object_index])
        valid[cursor] = True
        return values, valid

    def assignment(
        self,
        object_values: list[np.ndarray],
        object_valid: list[np.ndarray],
        prediction: Tensor,
    ) -> tuple[int, ...]:
        """Match unordered labeled objects to unordered output slots."""
        predicted_slots = (
            prediction[: self.max_objects * self.object_width]
            .reshape(self.max_objects, self.object_width)
            .detach()
            .cpu()
        )
        cost = torch.zeros(len(object_values), self.max_objects)
        for object_index, (values, valid) in enumerate(
            zip(object_values, object_valid)
        ):
            desired = torch.from_numpy(values)
            mask = torch.from_numpy(valid)
            cost[object_index] = (
                (predicted_slots[:, mask] - desired[mask]).abs().mean(dim=1)
            )
        return minimum_cost_assignment(cost)

    def normal_start(self, slot: int) -> int:
        """Return the first normal dimension for one output slot."""
        return slot * self.object_width + 4 + 12 + 6 * len(self.horizons)

    def target(
        self,
        sequence: PhysicsSequence,
        frame_index: int,
        *,
        contact_outcome: bool,
        prediction: Tensor | None = None,
    ) -> EmbeddingTarget:
        if not 0 <= frame_index < sequence.positions.shape[0]:
            raise IndexError("Physics target frame is out of range")
        values = np.zeros(self.output_size, dtype=np.float32)
        valid = np.zeros(self.output_size, dtype=np.bool_)
        object_count = min(sequence.object_ids.shape[0], self.max_objects)
        for slot in range(self.max_objects):
            valid[slot * self.object_width] = True
        object_targets = [
            self._object_target(sequence, frame_index, object_index)
            for object_index in range(object_count)
        ]
        slots = (
            self.assignment(
                [target[0] for target in object_targets],
                [target[1] for target in object_targets],
                prediction,
            )
            if prediction is not None
            else tuple(range(object_count))
        )
        for (object_values, object_valid), slot in zip(object_targets, slots):
            cursor = slot * self.object_width
            values[cursor : cursor + self.object_width] = object_values
            valid[cursor : cursor + self.object_width] = object_valid

        cursor = self.max_objects * self.object_width
        values[cursor] = object_count / self.max_objects
        valid[cursor] = True
        values[cursor + 1] = float(sequence.target_contacting_zone[frame_index])
        valid[cursor + 1] = True
        values[cursor + 2 : cursor + 4] = (1.0, 0.0) if contact_outcome else (0.0, 1.0)
        valid[cursor + 2 : cursor + 4] = True
        return EmbeddingTarget(
            values=torch.from_numpy(values),
            valid=torch.from_numpy(valid),
        )

    def group_weights(
        self,
        *,
        depth: float = 1.0,
        trajectory: float = 1.0,
        contact: float = 1.0,
        count: float = 1.0,
        normal: float = 1.0,
    ) -> Tensor:
        """Return per-dimension weights normalized within semantic groups."""
        weights = torch.ones(self.output_size)
        group_indices = self.group_indices()
        gains = {
            "state": 1.0,
            "depth": depth,
            "trajectory": trajectory,
            "contact": contact,
            "count": count,
            "normal": normal,
        }
        for name, indices in group_indices.items():
            if indices:
                weights[indices] = gains[name] / len(indices)
        return weights

    def group_indices(self) -> dict[str, list[int]]:
        """Map semantic groups to embedding dimensions."""
        group_indices: dict[str, list[int]] = {
            "state": [],
            "depth": [],
            "trajectory": [],
            "contact": [],
            "count": [],
            "normal": [],
        }
        for slot in range(self.max_objects):
            cursor = slot * self.object_width
            group_indices["state"].extend(range(cursor, cursor + 3))
            cursor += 3
            group_indices["depth"].append(cursor)
            cursor += 1
            group_indices["state"].extend(range(cursor, cursor + 12))
            cursor += 12
            for _ in self.horizons:
                group_indices["trajectory"].extend(range(cursor, cursor + 6))
                cursor += 6
            group_indices["normal"].extend(range(cursor, cursor + 6))
            cursor += 6
            group_indices["contact"].append(cursor)
        global_start = self.max_objects * self.object_width
        group_indices["count"].append(global_start)
        group_indices["contact"].extend(range(global_start + 1, global_start + 4))
        return group_indices
