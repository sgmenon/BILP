"""Purkinje-like side taps for terminal video-task correction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from experiments.common.adaptive_correction import PICorrection
from experiments.common.sparse_connections import SparseConnectionLayer
from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    DeepVideoRecord,
)


@dataclass(frozen=True)
class TaskReadoutRecord:
    tap_output: tuple[Tensor, ...]
    tap_active: tuple[Tensor, ...]
    tap_contribution: tuple[Tensor, ...]
    combined: Tensor
    output: Tensor
    output_active: Tensor
    output_contribution: Tensor


class LayerTapReadout:
    """Fully connected per-layer taps feeding one binary task head."""

    def __init__(
        self,
        hidden_layer_count: int,
        hidden_size: int,
        *,
        tap_size: int = 10,
        seed: int = 101,
        weight_learning_rate: float = 5e-2,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
    ) -> None:
        if hidden_layer_count < 1 or hidden_size < 1 or tap_size < 1:
            raise ValueError("layer count, hidden size, and tap size must be positive")
        generator = torch.Generator().manual_seed(seed)
        self.hidden_layer_count = hidden_layer_count
        self.hidden_size = hidden_size
        self.tap_size = tap_size
        self.weight_learning_rate = weight_learning_rate
        self.tap_layers = [
            SparseConnectionLayer(
                hidden_size,
                tap_size,
                generator=generator,
                weight_low=0.08,
                weight_high=0.20,
                bias_low=0.005,
                bias_high=0.02,
            )
            for _ in range(hidden_layer_count)
        ]
        self.output_layer = SparseConnectionLayer(
            hidden_layer_count * tap_size,
            2,
            generator=generator,
            weight_low=0.08,
            weight_high=0.20,
            bias_low=0.0,
            bias_high=1e-4,
        )
        self.layers = [*self.tap_layers, self.output_layer]
        self.controllers = [
            PICorrection(
                layer.edge_count,
                proportional_gain=bias_proportional_gain,
                integral_gain=bias_integral_gain,
                integral_decay=bias_integral_decay,
                integral_limit=bias_integral_limit,
            )
            for layer in self.layers
        ]
        self.activity_counts = [
            torch.zeros(layer.edge_count, dtype=torch.int64)
            for layer in self.layers
        ]
        self.activity_observations = 0
        self.total_pruned = 0
        self.device = torch.device("cpu")

    def to(self, device: torch.device | str) -> LayerTapReadout:
        self.device = torch.device(device)
        for layer in self.layers:
            layer.to(self.device)
        for controller in self.controllers:
            controller.to(self.device)
        self.activity_counts = [
            counts.to(self.device) for counts in self.activity_counts
        ]
        return self

    def forward(self, hidden: tuple[Tensor, ...]) -> TaskReadoutRecord:
        if len(hidden) != self.hidden_layer_count:
            raise ValueError("Need one hidden state per task tap")
        tap_output: list[Tensor] = []
        tap_active: list[Tensor] = []
        tap_contribution: list[Tensor] = []
        for layer, source in zip(self.tap_layers, hidden):
            output, active = layer.forward(source)
            tap_output.append(output)
            tap_active.append(active)
            tap_contribution.append(layer.edge_contribution(source))
        combined = torch.cat(tap_output)
        output, output_active = self.output_layer.forward(combined)
        return TaskReadoutRecord(
            tap_output=tuple(tap_output),
            tap_active=tuple(tap_active),
            tap_contribution=tuple(tap_contribution),
            combined=combined,
            output=output,
            output_active=output_active,
            output_contribution=self.output_layer.edge_contribution(combined),
        )

    def _update_layer(
        self,
        layer_index: int,
        source: Tensor,
        target_correction: Tensor,
        recorded_active: Tensor,
    ) -> None:
        layer = self.layers[layer_index]
        edge_correction = (
            target_correction[layer.target_index] * recorded_active
        )
        layer.bias.sub_(self.controllers[layer_index].update(edge_correction))
        layer.bias.clamp_(min=0.0)
        final_active = (
            layer.edge_contribution(source) > 0
        ) & recorded_active
        layer.weight.add_(
            self.weight_learning_rate
            * target_correction[layer.target_index]
            * source[layer.source_index]
            * final_active
        )
        layer.weight.clamp_(min=0.0)

    @staticmethod
    def _desired_source(
        layer: SparseConnectionLayer,
        source: Tensor,
        target_correction: Tensor,
        active: Tensor,
        contribution: Tensor,
    ) -> Tensor:
        edge_correction = target_correction[layer.target_index] * active
        correction_sum = source.new_zeros(layer.source_count)
        contribution_sum = source.new_zeros(layer.source_count)
        correction_sum.scatter_add_(
            0,
            layer.source_index,
            edge_correction * contribution,
        )
        contribution_sum.scatter_add_(
            0,
            layer.source_index,
            contribution,
        )
        source_correction = (
            correction_sum / contribution_sum.clamp_min(1e-12)
        )
        source_correction *= source > 0
        return (source + source_correction).clamp_min(0.0)

    def correct(
        self,
        record: TaskReadoutRecord,
        hidden: tuple[Tensor, ...],
        *,
        contact: bool,
        correction_gain: float = 1.0,
    ) -> tuple[Tensor, ...]:
        """Correct the binary head and return desired trunk hidden states."""
        if correction_gain < 0:
            raise ValueError("correction_gain must be nonnegative")
        desired_output = record.output.new_tensor(
            [1.0, 0.0] if contact else [0.0, 1.0]
        )
        output_correction = correction_gain * (
            desired_output - record.output
        )
        output_index = self.hidden_layer_count
        self._update_layer(
            output_index,
            record.combined,
            output_correction,
            record.output_active,
        )
        desired_combined = self._desired_source(
            self.output_layer,
            record.combined,
            output_correction,
            record.output_active,
            record.output_contribution,
        )

        desired_hidden: list[Tensor] = []
        for index, (layer, source) in enumerate(
            zip(self.tap_layers, hidden)
        ):
            start = index * self.tap_size
            desired_tap = desired_combined[start : start + self.tap_size]
            tap_correction = desired_tap - record.tap_output[index]
            self._update_layer(
                index,
                source,
                tap_correction,
                record.tap_active[index],
            )
            desired_hidden.append(
                self._desired_source(
                    layer,
                    source,
                    tap_correction,
                    record.tap_active[index],
                    record.tap_contribution[index],
                )
            )

        for index, active in enumerate(
            [*record.tap_active, record.output_active]
        ):
            self.activity_counts[index] += active.to(torch.int64)
        self.activity_observations += 1
        return tuple(desired_hidden)

    def correct_model(
        self,
        model: DeepMovingDotPredictor,
        video_record: DeepVideoRecord,
        *,
        contact: bool,
        correction_gain: float = 1.0,
        update_trunk: bool = True,
    ) -> Tensor:
        """Correct task layers and optionally propagate into the trunk."""
        record = self.forward(video_record.hidden)
        desired_hidden = self.correct(
            record,
            video_record.hidden,
            contact=contact,
            correction_gain=correction_gain,
        )
        if update_trunk:
            model.correct_hidden_requests(video_record, desired_hidden)
        return record.output

    def prune_inactive(
        self,
        *,
        minimum_activity_rate: float = 0.0,
        minimum_weight: float = 0.0,
    ) -> int:
        if self.activity_observations == 0:
            return 0
        pruned = 0
        for index, layer in enumerate(self.layers):
            rate = self.activity_counts[index] / self.activity_observations
            keep = (rate >= minimum_activity_rate) & (
                layer.weight > minimum_weight
            )
            pruned += int((~keep).sum().item())
            layer.filter_edges(keep)
            self.controllers[index].filter_connections(keep)
            self.activity_counts[index] = torch.zeros(
                layer.edge_count,
                dtype=torch.int64,
                device=self.device,
            )
        self.activity_observations = 0
        self.total_pruned += pruned
        return pruned

    def present_connection_count(self) -> int:
        return sum(layer.edge_count for layer in self.layers)

    def zero_weight_connection_count(self) -> int:
        return sum(
            int((layer.weight <= 0).sum().item())
            for layer in self.layers
        )
