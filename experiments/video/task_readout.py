"""Purkinje-like side taps for terminal video-task correction."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import torch
from torch import Tensor

from experiments.common.adaptive_correction import PICorrection
from experiments.common.sparse_connections import SparseConnectionLayer
from experiments.moving_dot.deep import (
    DeepMovingDotPredictor,
    DeepVideoRecord,
    apply_soft_weight_update_,
)


@dataclass(frozen=True)
class TaskReadoutRecord:
    pooled_hidden: tuple[Tensor, ...]
    tap_output: tuple[Tensor, ...]
    tap_active: tuple[Tensor, ...]
    tap_contribution: tuple[Tensor, ...]
    combined: Tensor
    previous_combined: Tensor
    temporal_combined: Tensor
    output_source: Tensor
    output: Tensor
    output_active: Tensor
    output_contribution: Tensor


@dataclass(frozen=True)
class TaskCorrectionDiagnostics:
    mean_absolute_correction: tuple[float, ...]
    corrected_neuron_fraction: tuple[float, ...]


class LayerTapReadout:
    """Fully connected per-layer taps feeding a task embedding."""

    def __init__(
        self,
        hidden_layer_count: int,
        hidden_size: int | tuple[int, ...],
        *,
        tap_size: int = 10,
        output_size: int = 2,
        microcolumn_size: int = 16,
        hidden_spatial_shapes: tuple[tuple[int, int, int], ...] | None = None,
        temporal_output_indices: tuple[int, ...] = (),
        seed: int = 101,
        weight_learning_rate: float = 5e-2,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        minimum_weight: float = 1e-4,
    ) -> None:
        hidden_sizes = (
            (hidden_size,) * hidden_layer_count
            if isinstance(hidden_size, int)
            else tuple(hidden_size)
        )
        if len(hidden_sizes) != hidden_layer_count:
            raise ValueError("Need one readout width for every hidden layer")
        if (
            min(
                hidden_layer_count,
                *hidden_sizes,
                tap_size,
                output_size,
                microcolumn_size,
            )
            < 1
        ):
            raise ValueError("layer, hidden, tap, and output sizes must be positive")
        if minimum_weight < 0:
            raise ValueError("minimum_weight must be nonnegative")
        if any(index < 0 or index >= output_size for index in temporal_output_indices):
            raise ValueError("Temporal output index is outside the embedding")
        if hidden_spatial_shapes is not None:
            if len(hidden_spatial_shapes) != hidden_layer_count:
                raise ValueError("Need one spatial shape for every task tap")
            if any(
                height * width * channels != hidden_width
                for (height, width, channels), hidden_width in zip(
                    hidden_spatial_shapes,
                    hidden_sizes,
                )
            ):
                raise ValueError("Spatial shapes must match hidden widths")
            tile_side = isqrt(microcolumn_size)
            if tile_side**2 != microcolumn_size:
                raise ValueError("Spatial microcolumn size must be a square tile area")
        else:
            tile_side = 0
        generator = torch.Generator().manual_seed(seed)
        self.hidden_layer_count = hidden_layer_count
        self.hidden_sizes = hidden_sizes
        self.hidden_size = hidden_sizes[0]
        self.tap_size = tap_size
        self.output_size = output_size
        self.microcolumn_size = microcolumn_size
        self.hidden_spatial_shapes = hidden_spatial_shapes
        self.spatial_tile_side = tile_side
        self.temporal_output_indices = tuple(sorted(set(temporal_output_indices)))
        if hidden_spatial_shapes is None:
            self.pooled_sizes = tuple(
                (width + microcolumn_size - 1) // microcolumn_size
                for width in hidden_sizes
            )
        else:
            self.pooled_sizes = tuple(
                ((height + tile_side - 1) // tile_side)
                * ((width + tile_side - 1) // tile_side)
                * channels
                for height, width, channels in hidden_spatial_shapes
            )
        self.pooled_size = self.pooled_sizes[0]
        self.weight_learning_rate = weight_learning_rate
        self.minimum_weight = minimum_weight
        self.tap_layers = [
            SparseConnectionLayer(
                pooled_size,
                tap_size,
                generator=generator,
                weight_low=0.08,
                weight_high=0.20,
                bias_low=0.005,
                bias_high=0.02,
            )
            for pooled_size in self.pooled_sizes
        ]
        combined_size = hidden_layer_count * tap_size
        output_source_size = (
            3 * combined_size if self.temporal_output_indices else combined_size
        )
        self.output_layer = SparseConnectionLayer(
            output_source_size,
            output_size,
            generator=generator,
            weight_low=0.08,
            weight_high=0.20,
            bias_low=0.0,
            bias_high=1e-4,
        )
        if self.temporal_output_indices:
            temporal_targets = torch.zeros(output_size, dtype=torch.bool)
            temporal_targets[list(self.temporal_output_indices)] = True
            temporal_sources = self.output_layer.source_index >= combined_size
            keep = temporal_targets[self.output_layer.target_index] == temporal_sources
            self.output_layer.filter_edges(keep)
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
            torch.zeros(layer.edge_count, dtype=torch.int64) for layer in self.layers
        ]
        self.activity_observations = 0
        self.total_pruned = 0
        self.hidden_correction_sum = [torch.zeros(width) for width in hidden_sizes]
        self.hidden_correction_events = 0
        self.device = torch.device("cpu")
        self.previous_combined = torch.zeros(combined_size)
        self._integrals_advanced = False

    def to(self, device: torch.device | str) -> LayerTapReadout:
        self.device = torch.device(device)
        for layer in self.layers:
            layer.to(self.device)
        for controller in self.controllers:
            controller.to(self.device)
        self.activity_counts = [
            counts.to(self.device) for counts in self.activity_counts
        ]
        self.hidden_correction_sum = [
            correction.to(self.device) for correction in self.hidden_correction_sum
        ]
        self.previous_combined = getattr(
            self,
            "previous_combined",
            torch.zeros(self.hidden_layer_count * self.tap_size),
        ).to(self.device)
        return self

    def reset_state(self) -> None:
        self.previous_combined = torch.zeros(
            self.hidden_layer_count * self.tap_size,
            device=self.device,
        )

    def _temporal_output_indices(self) -> tuple[int, ...]:
        return tuple(getattr(self, "temporal_output_indices", ()))

    def advance_learning_cycle(self) -> None:
        for controller in self.controllers:
            controller.advance_cycle()
        self._integrals_advanced = True

    def _ensure_integrals_advanced(self) -> None:
        if not getattr(self, "_integrals_advanced", False):
            self.advance_learning_cycle()

    def forward(
        self,
        hidden: tuple[Tensor, ...],
        *,
        advance_learning_cycle: bool = False,
    ) -> TaskReadoutRecord:
        if len(hidden) != self.hidden_layer_count:
            raise ValueError("Need one hidden state per task tap")
        self._integrals_advanced = False
        if advance_learning_cycle:
            self.advance_learning_cycle()
        pooled_hidden = tuple(
            self._pool(source, layer_index) for layer_index, source in enumerate(hidden)
        )
        tap_output: list[Tensor] = []
        tap_active: list[Tensor] = []
        tap_contribution: list[Tensor] = []
        for layer, source in zip(self.tap_layers, pooled_hidden):
            output, active = layer.forward(source)
            tap_output.append(output)
            tap_active.append(active)
            tap_contribution.append(layer.edge_contribution(source))
        combined = torch.cat(tap_output)
        previous_combined = getattr(
            self,
            "previous_combined",
            torch.zeros_like(combined),
        ).clone()
        if self._temporal_output_indices():
            difference = combined - previous_combined
            temporal_combined = torch.stack(
                [torch.relu(difference), torch.relu(-difference)],
                dim=-1,
            ).flatten()
            output_source = torch.cat([combined, temporal_combined])
            self.previous_combined = combined.clone()
        else:
            temporal_combined = combined.new_empty(0)
            output_source = combined
        output, output_active = self.output_layer.forward(output_source)
        return TaskReadoutRecord(
            pooled_hidden=pooled_hidden,
            tap_output=tuple(tap_output),
            tap_active=tuple(tap_active),
            tap_contribution=tuple(tap_contribution),
            combined=combined,
            previous_combined=previous_combined,
            temporal_combined=temporal_combined,
            output_source=output_source,
            output=output,
            output_active=output_active,
            output_contribution=self.output_layer.edge_contribution(output_source),
        )

    def _pool(self, source: Tensor, layer_index: int = 0) -> Tensor:
        """Take one maximum from each contiguous or Cartesian microcolumn."""
        spatial_shapes = getattr(self, "hidden_spatial_shapes", None)
        if spatial_shapes is not None:
            height, width, channels = spatial_shapes[layer_index]
            tile_side = self.spatial_tile_side
            view = source.reshape(height, width, channels)
            pooled = [
                view[y : y + tile_side, x : x + tile_side, channel].max()
                for y in range(0, height, tile_side)
                for x in range(0, width, tile_side)
                for channel in range(channels)
            ]
            return torch.stack(pooled)
        column_size = getattr(self, "microcolumn_size", 1)
        return torch.stack(
            [
                source[start : start + column_size].max()
                for start in range(0, source.numel(), column_size)
            ]
        )

    def _broadcast_pool_correction(
        self,
        source: Tensor,
        pool_correction: Tensor,
        layer_index: int = 0,
    ) -> Tensor:
        """Broadcast correction independently by activity relative to the winner."""
        spatial_shapes = getattr(self, "hidden_spatial_shapes", None)
        if spatial_shapes is not None:
            height, width, channels = spatial_shapes[layer_index]
            tile_side = self.spatial_tile_side
            source_view = source.reshape(height, width, channels)
            desired_view = source_view.clone()
            pool_index = 0
            for y in range(0, height, tile_side):
                for x in range(0, width, tile_side):
                    for channel in range(channels):
                        activity = source_view[
                            y : y + tile_side,
                            x : x + tile_side,
                            channel,
                        ].clamp_min(0.0)
                        maximum = activity.max()
                        if maximum > 0:
                            desired_view[
                                y : y + tile_side,
                                x : x + tile_side,
                                channel,
                            ] += (
                                pool_correction[pool_index] * activity / maximum
                            )
                        pool_index += 1
            return desired_view.flatten().clamp_min(0.0)
        desired = source.clone()
        column_size = getattr(self, "microcolumn_size", 1)
        for pool_index, start in enumerate(range(0, source.numel(), column_size)):
            stop = min(start + column_size, source.numel())
            activity = source[start:stop].clamp_min(0.0)
            maximum = activity.max()
            if maximum > 0:
                desired[start:stop] += pool_correction[pool_index] * activity / maximum
        return desired.clamp_min(0.0)

    def normalize_initial_active_fan_in(
        self,
        hidden_samples: list[tuple[Tensor, ...]],
        *,
        target_activity: float = 0.10,
    ) -> tuple[float, ...]:
        """Calibrate and scale taps using representative hidden states."""
        if not hidden_samples:
            raise ValueError("Readout normalization requires hidden samples")
        if not 0 < target_activity < 1:
            raise ValueError("target_activity must be between zero and one")
        quantile = 1.0 - target_activity
        device_samples = [
            tuple(value.to(self.device) for value in sample)
            for sample in hidden_samples
        ]
        mean_active_fan_in: list[float] = []
        for layer_index, layer in enumerate(self.tap_layers):
            sources = torch.stack(
                [
                    self._pool(sample[layer_index], layer_index)
                    for sample in device_samples
                ]
            )
            source_threshold = torch.quantile(sources, quantile, dim=0)
            layer.bias.copy_(layer.weight * source_threshold[layer.source_index])
            mean_active_fan_in.append(self._scale_active_fan_in(layer, sources))
        self.reset_state()
        output_sources = torch.stack(
            [self.forward(sample).output_source for sample in device_samples]
        )
        source_threshold = torch.quantile(output_sources, quantile, dim=0)
        self.output_layer.bias.copy_(
            self.output_layer.weight * source_threshold[self.output_layer.source_index]
        )
        mean_active_fan_in.append(
            self._scale_active_fan_in(self.output_layer, output_sources)
        )
        self.reset_state()
        return tuple(mean_active_fan_in)

    @staticmethod
    def _scale_active_fan_in(
        layer: SparseConnectionLayer,
        sources: Tensor,
    ) -> float:
        active_probability = (
            (sources[:, layer.source_index] * layer.weight > layer.bias)
            .to(layer.weight.dtype)
            .mean(dim=0)
        )
        target_active_fan_in = torch.zeros(
            layer.target_count,
            dtype=layer.weight.dtype,
            device=layer.weight.device,
        )
        target_active_fan_in.scatter_add_(
            0,
            layer.target_index,
            active_probability,
        )
        edge_scale = target_active_fan_in.clamp_min(1.0).reciprocal()[
            layer.target_index
        ]
        layer.weight.mul_(edge_scale)
        layer.bias.mul_(edge_scale)
        return float(target_active_fan_in.mean().item())

    def _update_layer(
        self,
        layer_index: int,
        source: Tensor,
        target_correction: Tensor,
        recorded_active: Tensor,
    ) -> None:
        layer = self.layers[layer_index]
        edge_correction = target_correction[layer.target_index] * recorded_active
        layer.bias.sub_(self.controllers[layer_index].update(edge_correction))
        layer.bias.clamp_(min=0.0)
        final_active = (layer.edge_contribution(source) > 0) & recorded_active
        weight_update = (
            self.weight_learning_rate
            * target_correction[layer.target_index]
            * source[layer.source_index]
            * final_active
        )
        apply_soft_weight_update_(
            layer.weight,
            weight_update,
            minimum_weight=self.minimum_weight,
        )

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
        source_correction = correction_sum / contribution_sum.clamp_min(1e-12)
        source_correction *= source > 0
        return (source + source_correction).clamp_min(0.0)

    def correct_target(
        self,
        record: TaskReadoutRecord,
        hidden: tuple[Tensor, ...],
        *,
        desired_output: Tensor,
        output_valid: Tensor | None = None,
        output_weight: Tensor | None = None,
        correction_gain: float = 1.0,
    ) -> tuple[Tensor, ...]:
        """Correct an embedding target and return desired trunk hidden states."""
        self._ensure_integrals_advanced()
        if correction_gain < 0:
            raise ValueError("correction_gain must be nonnegative")
        desired_output = desired_output.to(
            device=record.output.device,
            dtype=record.output.dtype,
        )
        if desired_output.shape != record.output.shape:
            raise ValueError("Desired output shape does not match task output")
        output_correction = correction_gain * (desired_output - record.output)
        if output_valid is not None:
            output_correction *= output_valid.to(
                device=record.output.device,
                dtype=record.output.dtype,
            )
        if output_weight is not None:
            output_correction *= output_weight.to(
                device=record.output.device,
                dtype=record.output.dtype,
            )
        output_index = self.hidden_layer_count
        self._update_layer(
            output_index,
            record.output_source,
            output_correction,
            record.output_active,
        )
        desired_output_source = self._desired_source(
            self.output_layer,
            record.output_source,
            output_correction,
            record.output_active,
            record.output_contribution,
        )
        combined_size = record.combined.numel()
        desired_combined = desired_output_source[:combined_size]
        if self._temporal_output_indices():
            desired_temporal = desired_output_source[combined_size:].reshape(
                combined_size,
                2,
            )
            desired_from_temporal = (
                record.previous_combined
                + desired_temporal[:, 0]
                - desired_temporal[:, 1]
            ).clamp_min(0.0)
            desired_combined = (
                record.combined
                + (desired_combined - record.combined)
                + (desired_from_temporal - record.combined)
            ).clamp_min(0.0)

        desired_hidden: list[Tensor] = []
        for index, (layer, source, pooled) in enumerate(
            zip(self.tap_layers, hidden, record.pooled_hidden)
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
            desired_source = self._desired_source(
                layer,
                pooled,
                tap_correction,
                record.tap_active[index],
                record.tap_contribution[index],
            )
            desired_hidden_source = self._broadcast_pool_correction(
                source,
                desired_source - pooled,
                index,
            )
            desired_hidden.append(desired_hidden_source)
            self.hidden_correction_sum[index] += (desired_hidden_source - source).abs()

        for index, active in enumerate([*record.tap_active, record.output_active]):
            self.activity_counts[index] += active.to(torch.int64)
        self.activity_observations += 1
        self.hidden_correction_events += 1
        return tuple(desired_hidden)

    def correct(
        self,
        record: TaskReadoutRecord,
        hidden: tuple[Tensor, ...],
        *,
        contact: bool,
        correction_gain: float = 1.0,
    ) -> tuple[Tensor, ...]:
        """Compatibility wrapper for the two-output contact target."""
        if self.output_size != 2:
            raise ValueError("Binary contact correction requires output_size=2")
        desired_output = record.output.new_tensor([1.0, 0.0] if contact else [0.0, 1.0])
        return self.correct_target(
            record,
            hidden,
            desired_output=desired_output,
            correction_gain=correction_gain,
        )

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

    def correct_model_target(
        self,
        model: DeepMovingDotPredictor,
        video_record: DeepVideoRecord,
        *,
        desired_output: Tensor,
        output_valid: Tensor | None = None,
        output_weight: Tensor | None = None,
        correction_gain: float = 1.0,
        update_trunk: bool = True,
    ) -> Tensor:
        """Correct an embedding and optionally propagate into the trunk."""
        record = self.forward(video_record.hidden)
        desired_hidden = self.correct_target(
            record,
            video_record.hidden,
            desired_output=desired_output,
            output_valid=output_valid,
            output_weight=output_weight,
            correction_gain=correction_gain,
        )
        if update_trunk:
            model.correct_hidden_requests(video_record, desired_hidden)
        return record.output

    def correction_diagnostics(self) -> TaskCorrectionDiagnostics:
        denominator = max(self.hidden_correction_events, 1)
        means = tuple(
            float((correction / denominator).mean().item())
            for correction in self.hidden_correction_sum
        )
        fractions = tuple(
            float((correction > 0).float().mean().item())
            for correction in self.hidden_correction_sum
        )
        return TaskCorrectionDiagnostics(means, fractions)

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
            keep = (rate >= minimum_activity_rate) & (layer.weight > minimum_weight)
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
        return sum(int((layer.weight <= 0).sum().item()) for layer in self.layers)
