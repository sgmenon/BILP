"""Configurable deep moving-dot experiment with active-path reverse targets.

The forward graph contains only adjacent connection layers. Hidden layer one
carries a temporal residual; later hidden layers are stateless. A configurable
minority of hidden neurons can have fixed inhibitory outgoing signs.
Learning uses no autograd:

1. update the output from the externally measured pixel error;
2. allocate that correction directly to the final hidden layer;
3. invert through updated active connections only for earlier hidden layers.

Each active connection receives local PI bias and weight correction. A
neuron-owned fast/slow activity ratio modulates the same proportional signal
at an AIS-like whole-neuron threshold, rather than changing dendritic learning
gain. Structural Gaussian locality replaces the removed ranked
negative-feedback competition.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from math import ceil, isqrt
from time import perf_counter

import torch
from torch import Tensor

from experiments.common.adaptive_correction import (
    PICorrection,
    apply_soft_weight_update_,
    update_bcm_activity,
    update_correction_gains,
)
from experiments.common.sparse_connections import (
    OpponentFeedbackLayer,
    SparseConnectionLayer,
    forward_sparse_layer,
    integrate_sparse_layer,
)
from experiments.moving_dot.shallow import (
    advance,
    frame_from_state,
    random_state,
    sample_trajectory,
    sample_transition,
)


def linear_hidden_widths(
    input_width: int,
    output_width: int,
    peak_width: int,
    layer_count: int,
) -> tuple[int, ...]:
    """Linearly expand to the middle layer(s), then contract to the output."""
    if min(input_width, output_width, peak_width, layer_count) < 1:
        raise ValueError("Widths and layer count must be positive")
    if peak_width < max(input_width, output_width):
        raise ValueError("Peak width must be at least the input and output widths")
    if layer_count == 1:
        return (peak_width,)
    if layer_count == 2:
        return (peak_width, peak_width)
    left_peak = (layer_count - 1) // 2
    right_peak = layer_count // 2
    widths: list[int] = []
    for index in range(layer_count):
        if index <= left_peak:
            fraction = index / max(left_peak, 1)
            value = input_width + fraction * (peak_width - input_width)
        else:
            fraction = (index - right_peak) / max(
                layer_count - 1 - right_peak,
                1,
            )
            value = peak_width + fraction * (output_width - peak_width)
        widths.append(max(2, 2 * round(value / 2)))
    return tuple(widths)


def contracting_hidden_sides(
    output_side: int,
    peak_side: int,
    layer_count: int,
) -> tuple[int, ...]:
    """Start at peak spatial resolution and contract toward the output."""
    if min(output_side, peak_side, layer_count) < 1:
        raise ValueError("Sides and layer count must be positive")
    if peak_side < output_side:
        raise ValueError("Peak side must be at least the output side")
    if layer_count == 1:
        return (peak_side,)
    return tuple(
        round(peak_side + index / (layer_count - 1) * (output_side - peak_side))
        for index in range(layer_count)
    )


def square_hidden_sides(
    approximate_neurons: int,
    layer_count: int,
) -> tuple[int, ...]:
    """Convert an approximate per-layer neuron count to constant square sides."""
    if approximate_neurons < 1 or layer_count < 1:
        raise ValueError("Neuron count and layer count must be positive")
    lower = isqrt(approximate_neurons)
    upper = lower + 1
    side = (
        upper
        if upper**2 - approximate_neurons < approximate_neurons - lower**2
        else lower
    )
    return (side,) * layer_count


@dataclass(frozen=True)
class DeepVideoRecord:
    current_input: Tensor
    previous_first_raw: Tensor
    raw_hidden: tuple[Tensor, ...]
    hidden: tuple[Tensor, ...]
    layer_source: tuple[Tensor, ...]
    layer_target: tuple[Tensor, ...]
    output: Tensor
    predicted_delta: Tensor
    edge_active: tuple[Tensor, ...]
    edge_contribution: tuple[Tensor, ...]


@dataclass(frozen=True)
class NeuronClassConnectivity:
    layer: int
    inhibitory_neurons: int
    excitatory_neurons: int
    inhibitory_mean_fan_in: float
    excitatory_mean_fan_in: float
    inhibitory_mean_fan_out: float
    excitatory_mean_fan_out: float
    top_inhibitory_neuron: int | None
    top_inhibitory_fan_in: int
    top_inhibitory_fan_out: int


@dataclass(frozen=True)
class LayerWeightDiagnostics:
    connections: int
    increased_fraction: float
    decreased_fraction: float
    mean_absolute_change: float
    bias_increased_fraction: float
    bias_decreased_fraction: float
    mean_absolute_bias_change: float
    weight_p10: float
    weight_median: float
    weight_p90: float


class DeepMovingDotPredictor:
    """Symmetric hidden stack trained by tied reverse target generation."""

    def __init__(
        self,
        *,
        grid_size: int = 6,
        channels: int = 1,
        hidden_size: int = 300,
        hidden_layer_count: int = 2,
        hidden_widths: tuple[int, ...] | None = None,
        hidden_spatial_sides: tuple[int, ...] | None = None,
        seed: int = 3,
        weight_learning_rate: float = 5e-2,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        dendritic_plasticity: bool = True,
        inhibitory_fraction: float = 0.06,
        local_connectivity_fraction: float | None = None,
        local_connectivity_sigma: float | None = None,
        local_connectivity_scope: str = "hidden",
        input_connectivity_fraction: float | None = None,
        output_connectivity_fraction: float | None = None,
        output_from_all_hidden: bool = False,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 1.0,
        update_hidden: bool = True,
        pixel_residual_input: bool = False,
        current_frame_input: bool = False,
        ais_activity_homeostasis: bool = False,
        sliding_threshold_gain: float = 2e-5,
        minimum_ais_gain_ratio: float = 0.25,
        maximum_ais_gain_ratio: float = 4.0,
        correction_gain_adaptation_rate: float = 0.0,
        minimum_dendritic_gain_ratio: float = 0.25,
        maximum_dendritic_gain_ratio: float = 4.0,
        plasticity_replay_signal: str = "requested",
        lock_inhibitory_bias: bool = False,
        conductance_mode: bool = False,
        reversal_scale: float = 1.0,
        leak_conductance: float = 1.0,
    ) -> None:
        if hidden_layer_count < 1:
            raise ValueError("At least one hidden layer is required")
        if channels < 1:
            raise ValueError("channels must be positive")
        if hidden_size < 1:
            raise ValueError("Hidden size must be positive")
        if plasticity_replay_signal not in {"requested", "applied"}:
            raise ValueError("plasticity_replay_signal must be requested or applied")
        if reversal_scale <= 0:
            raise ValueError("reversal_scale must be positive")
        if leak_conductance < 0:
            raise ValueError("leak_conductance must be nonnegative")
        if output_connectivity_fraction is not None and not (
            0 < output_connectivity_fraction <= 1
        ):
            raise ValueError("output_connectivity_fraction must be in (0, 1]")
        if input_connectivity_fraction is not None and not (
            0 < input_connectivity_fraction <= 1
        ):
            raise ValueError("input_connectivity_fraction must be in (0, 1]")
        if hidden_widths is not None and hidden_spatial_sides is not None:
            raise ValueError("Choose hidden widths or hidden spatial sides")
        if hidden_spatial_sides is not None:
            if len(hidden_spatial_sides) != hidden_layer_count:
                raise ValueError("Need one spatial side for every hidden layer")
            if min(hidden_spatial_sides) < 1:
                raise ValueError("Hidden spatial sides must be positive")
            first_multiplier = 1 if pixel_residual_input or current_frame_input else 2
            hidden_widths = (
                first_multiplier * hidden_spatial_sides[0] ** 2,
                *(side**2 for side in hidden_spatial_sides[1:]),
            )
        elif hidden_widths is None:
            hidden_widths = (hidden_size,) * hidden_layer_count
        if len(hidden_widths) != hidden_layer_count:
            raise ValueError("Need one width for every hidden layer")
        if min(hidden_widths) < 1:
            raise ValueError("Hidden widths must be positive")
        if (
            not pixel_residual_input
            and not current_frame_input
            and hidden_widths[0] % 2
        ):
            raise ValueError("First hidden width must be even for temporal pairs")
        if pixel_residual_input and current_frame_input:
            raise ValueError("Choose either pixel residual or current-frame input")
        if not 0 < sliding_threshold_gain <= 1:
            raise ValueError("Sliding threshold gain must be in (0, 1]")
        if not 0 <= minimum_ais_gain_ratio <= 1:
            raise ValueError("Minimum AIS gain ratio must be in [0, 1]")
        if maximum_ais_gain_ratio < 1:
            raise ValueError("Maximum AIS gain ratio must be at least one")
        if correction_gain_adaptation_rate < 0:
            raise ValueError("Correction gain adaptation rate must be nonnegative")
        if not 0 <= minimum_dendritic_gain_ratio <= 1:
            raise ValueError("Minimum dendritic gain ratio must be in [0, 1]")
        if maximum_dendritic_gain_ratio < 1:
            raise ValueError("Maximum dendritic gain ratio must be at least one")
        if not 0 <= inhibitory_fraction < 1:
            raise ValueError("Inhibitory fraction must be in [0, 1)")
        if (
            local_connectivity_fraction is not None
            and not 0 < local_connectivity_fraction <= 1
        ):
            raise ValueError("Local connectivity fraction must be in (0, 1]")
        if local_connectivity_sigma is not None and local_connectivity_sigma <= 0:
            raise ValueError("Local connectivity sigma must be positive")
        if local_connectivity_scope not in {"all", "hidden"}:
            raise ValueError("Local connectivity scope must be 'all' or 'hidden'")
        if maximum_weight <= minimum_weight:
            raise ValueError("Maximum weight must exceed minimum weight")
        if (
            hidden_spatial_sides is not None
            and local_connectivity_fraction is not None
            and local_connectivity_scope != "all"
        ):
            raise ValueError("Cartesian hidden layers require locality on all layers")
        generator = torch.Generator().manual_seed(seed)
        self.grid_size = grid_size
        self.channels = channels
        self.frame_shape = (
            (grid_size, grid_size)
            if channels == 1
            else (grid_size, grid_size, channels)
        )
        self.pixel_count = grid_size * grid_size * channels
        self.pixel_residual_input = pixel_residual_input
        self.current_frame_input = current_frame_input
        self.direct_first_hidden = pixel_residual_input or current_frame_input
        self.input_size = self.pixel_count * (2 if pixel_residual_input else 1)
        self.hidden_size = hidden_size
        self.hidden_widths = tuple(hidden_widths)
        self.hidden_spatial_sides = (
            None if hidden_spatial_sides is None else tuple(hidden_spatial_sides)
        )
        self.hidden_spatial_shapes = (
            None
            if self.hidden_spatial_sides is None
            else (
                (
                    self.hidden_spatial_sides[0],
                    self.hidden_spatial_sides[0],
                    1 if self.direct_first_hidden else 2,
                ),
                *((side, side, 1) for side in self.hidden_spatial_sides[1:]),
            )
        )
        self.first_raw_size = (
            self.hidden_widths[0]
            if self.direct_first_hidden
            else self.hidden_widths[0] // 2
        )
        self._initial_first_layer_feedback_scale = 1.0
        self.first_layer_feedback_input_scale = torch.ones(self.first_raw_size)
        self.hidden_layer_count = hidden_layer_count
        self.output_size = 2 * self.pixel_count
        self.weight_learning_rate = weight_learning_rate
        self.bias_proportional_gain = bias_proportional_gain
        self.bias_integral_gain = bias_integral_gain
        self.bias_integral_decay = bias_integral_decay
        self.bias_integral_limit = bias_integral_limit
        self.dendritic_plasticity = dendritic_plasticity
        self.inhibitory_fraction = inhibitory_fraction
        self.local_connectivity_fraction = local_connectivity_fraction
        self.local_connectivity_sigma = (
            local_connectivity_fraction
            if local_connectivity_sigma is None
            else local_connectivity_sigma
        )
        self.local_connectivity_scope = local_connectivity_scope
        self.input_connectivity_fraction = input_connectivity_fraction
        self.output_connectivity_fraction = output_connectivity_fraction
        self.output_from_all_hidden = output_from_all_hidden
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.update_hidden = update_hidden
        self.ais_activity_homeostasis = ais_activity_homeostasis
        self.plasticity_replay_signal = plasticity_replay_signal
        self.lock_inhibitory_bias = lock_inhibitory_bias
        self.conductance_mode = conductance_mode
        self.reversal_scale = reversal_scale
        self.leak_conductance = leak_conductance
        self.recent_activity_gain = 1e-3
        self.sliding_threshold_gain = sliding_threshold_gain
        self.minimum_ais_gain_ratio = minimum_ais_gain_ratio
        self.maximum_ais_gain_ratio = maximum_ais_gain_ratio
        self.correction_gain_adaptation_rate = correction_gain_adaptation_rate
        self.minimum_dendritic_gain_ratio = minimum_dendritic_gain_ratio
        self.maximum_dendritic_gain_ratio = maximum_dendritic_gain_ratio
        self.initial_active_fan_in: tuple[float, ...] = ()

        hidden_arguments = {
            "weight_low": 0.08,
            "weight_high": 0.20,
            "bias_low": 0.005,
            "bias_high": 0.02,
        }
        if not self.direct_first_hidden:
            first_layer = OpponentFeedbackLayer(
                self.input_size,
                self.first_raw_size,
                generator=generator,
                weight_low=hidden_arguments["weight_low"],
                weight_high=hidden_arguments["weight_high"],
                bias_low=hidden_arguments["bias_low"],
                bias_high=hidden_arguments["bias_high"],
                local_connectivity_fraction=local_connectivity_fraction,
                local_connectivity_scope=local_connectivity_scope,
            )
        else:
            first_layer = SparseConnectionLayer(
                self.input_size,
                self.hidden_widths[0],
                generator=generator,
                **hidden_arguments,
            )
        self.layers: list[SparseConnectionLayer] = [first_layer]
        self.hidden_layer_indices = [0]
        for stage in range(1, hidden_layer_count):
            self.layers.append(
                SparseConnectionLayer(
                    self.hidden_widths[stage - 1],
                    self.hidden_widths[stage],
                    generator=generator,
                    **hidden_arguments,
                )
            )
            self.hidden_layer_indices.append(len(self.layers) - 1)
        output_source_count = (
            sum(self.hidden_widths)
            if output_from_all_hidden
            else self.hidden_widths[-1]
        )
        self.layers.append(
            SparseConnectionLayer(
                output_source_count,
                self.output_size,
                generator=generator,
                weight_low=0.08,
                weight_high=0.20,
                bias_low=0.002,
                bias_high=0.014,
            )
        )

        type_generator = torch.Generator().manual_seed(seed + 1_000_003)
        hidden_target_sizes = [
            self.first_raw_size,
            *self.hidden_widths[1:],
        ]
        inhibitory_masks: list[Tensor] = []
        for neuron_count in hidden_target_sizes:
            inhibitory_count = round(inhibitory_fraction * neuron_count)
            mask = torch.zeros(neuron_count, dtype=torch.bool)
            if inhibitory_count:
                selected = torch.randperm(
                    neuron_count,
                    generator=type_generator,
                )[:inhibitory_count]
                mask[selected] = True
            inhibitory_masks.append(mask)
        self.hidden_inhibitory = tuple(inhibitory_masks)
        first_hidden_sign = torch.where(
            self.hidden_inhibitory[0],
            -torch.ones(self.first_raw_size),
            torch.ones(self.first_raw_size),
        )
        if not self.direct_first_hidden:
            first_hidden_sign = first_hidden_sign.repeat_interleave(2)
        self.hidden_output_sign = (
            first_hidden_sign,
            *(
                torch.where(
                    mask,
                    -torch.ones(mask.numel()),
                    torch.ones(mask.numel()),
                )
                for mask in self.hidden_inhibitory[1:]
            ),
        )
        self.output_source_sign = (
            torch.cat(self.hidden_output_sign)
            if output_from_all_hidden
            else self.hidden_output_sign[-1]
        )

        if local_connectivity_fraction is not None:
            topology_generator = torch.Generator().manual_seed(seed + 2_000_003)
            for layer_index, layer in enumerate(self.layers):
                if local_connectivity_scope == "hidden" and (
                    layer_index == 0 or layer_index == self.output_layer_index
                ):
                    continue
                layer.filter_edges(
                    self._local_connection_mask(
                        layer_index,
                        (
                            output_connectivity_fraction
                            if (
                                output_connectivity_fraction is not None
                                and layer_index == self.output_layer_index
                            )
                            else (
                                input_connectivity_fraction
                                if (
                                    input_connectivity_fraction is not None
                                    and layer_index == 0
                                )
                                else local_connectivity_fraction
                            )
                        ),
                        self.local_connectivity_sigma,
                        topology_generator,
                    )
                )

        # Retained as all-ones compatibility state for compression experiments.
        # Initialization normalization must not scale later learning updates.
        self.connection_update_scale = [
            torch.ones(layer.edge_count) for layer in self.layers
        ]
        self.initial_weight = [layer.weight.clone() for layer in self.layers]
        if self.lock_inhibitory_bias:
            self._zero_inhibitory_biases()
        self.initial_bias = [layer.bias.clone() for layer in self.layers]

        controller_arguments = {
            "proportional_gain": bias_proportional_gain,
            "integral_gain": bias_integral_gain,
            "integral_decay": bias_integral_decay,
            "integral_limit": bias_integral_limit,
        }
        self.bias_controllers = [
            PICorrection(layer.edge_count, **controller_arguments)
            for layer in self.layers
        ]
        self.ais_threshold = [torch.zeros(layer.target_count) for layer in self.layers]
        self.neuron_weight = [torch.ones(layer.target_count) for layer in self.layers]
        self._integrals_advanced = False
        self.activity_counts = [
            torch.zeros(layer.edge_count, dtype=torch.int64) for layer in self.layers
        ]
        self.source_opportunity_counts = [
            torch.zeros(layer.edge_count, dtype=torch.int64) for layer in self.layers
        ]
        self.activity_observations = 0
        self.corrected_edges = [
            torch.zeros(layer.edge_count, dtype=torch.bool) for layer in self.layers
        ]
        self.scene_active_edges = [
            torch.zeros(layer.edge_count, dtype=torch.bool) for layer in self.layers
        ]
        self.sliding_activity_threshold = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.recent_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.neuron_bias_proportional_gain = [
            torch.full((layer.target_count,), self.bias_proportional_gain)
            for layer in self.layers
        ]
        self.neuron_dendritic_bias_gain = [
            torch.full((layer.target_count,), self.bias_proportional_gain)
            for layer in self.layers
        ]
        self.neuron_dendritic_weight_gain = [
            torch.full((layer.target_count,), self.weight_learning_rate)
            for layer in self.layers
        ]
        self.total_pruned = 0
        self.device = torch.device("cpu")
        self.previous_first_raw = torch.zeros(self.first_raw_size)
        self.previous_input_frame = torch.zeros(self.pixel_count)

    @property
    def output_layer_index(self) -> int:
        return len(self.layers) - 1

    @property
    def first_layer_feedback_input_scale(self) -> Tensor:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "feedback_input_scale")
        ):
            return self.layers[0].feedback_input_scale
        return getattr(
            self,
            "_first_layer_feedback_input_scale",
            torch.ones(self.first_raw_size),
        )

    @first_layer_feedback_input_scale.setter
    def first_layer_feedback_input_scale(self, value: Tensor) -> None:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "feedback_input_scale")
        ):
            self.layers[0].feedback_input_scale = value
        self._first_layer_feedback_input_scale = value

    @property
    def _initial_first_layer_feedback_scale(self) -> float:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "_initial_feedback_scale")
        ):
            return self.layers[0]._initial_feedback_scale
        return getattr(self, "__initial_first_layer_feedback_scale", 1.0)

    @_initial_first_layer_feedback_scale.setter
    def _initial_first_layer_feedback_scale(self, value: float) -> None:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "_initial_feedback_scale")
        ):
            self.layers[0]._initial_feedback_scale = value
        self.__initial_first_layer_feedback_scale = value

    @property
    def previous_first_raw(self) -> Tensor:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "previous_feedback")
        ):
            return self.layers[0].previous_feedback
        return getattr(
            self,
            "_previous_first_raw",
            torch.zeros(self.first_raw_size),
        )

    @previous_first_raw.setter
    def previous_first_raw(self, value: Tensor) -> None:
        if (
            hasattr(self, "layers")
            and self.layers
            and hasattr(self.layers[0], "previous_feedback")
        ):
            self.layers[0].previous_feedback = value
        self._previous_first_raw = value

    def _local_connection_mask(
        self,
        layer_index: int,
        fraction: float,
        sigma: float,
        generator: torch.Generator,
    ) -> Tensor:
        """Sample a fixed edge budget around proportional Gaussian centers."""
        if self.hidden_spatial_sides is not None:
            return self._spatial_connection_mask(
                layer_index,
                fraction,
                sigma,
                generator,
            )
        layer = self.layers[layer_index]
        pair_mask = torch.zeros(
            layer.target_count,
            layer.source_count,
            dtype=torch.bool,
        )
        paired_source = (self.pixel_residual_input and layer_index == 0) or (
            layer_index > 0
            and getattr(self.layers[layer_index - 1], "has_feedback", False)
        )
        if layer_index == self.output_layer_index and self.output_from_all_hidden:
            source_position = torch.cat(
                [
                    (torch.arange(width, dtype=torch.float32) + 0.5) / width
                    for width in self.hidden_widths
                ]
            )
        elif getattr(layer, "has_feedback", False):
            source_position = torch.cat(
                [
                    (torch.arange(self.input_size, dtype=torch.float32) + 0.5)
                    / self.input_size,
                    (torch.arange(self.first_raw_size, dtype=torch.float32) + 0.5)
                    / self.first_raw_size,
                ]
            )
        elif paired_source:
            source_position = torch.arange(layer.source_count) // 2
            source_position = (source_position.to(torch.float32) + 0.5) / (
                layer.source_count // 2
            )
        else:
            source_position = (
                torch.arange(layer.source_count, dtype=torch.float32) + 0.5
            ) / layer.source_count

        if layer_index == self.output_layer_index:
            total_neighbors = max(
                1,
                ceil(fraction * layer.target_count),
            )
            first_group = (total_neighbors + 1) // 2
            neighbors_per_group = [first_group, total_neighbors - first_group]
            target_position = (
                torch.arange(
                    self.pixel_count,
                    dtype=torch.float32,
                )
                + 0.5
            ) / self.pixel_count
            for source in range(layer.source_count):
                distance = (target_position - source_position[source]).abs()
                probability = torch.exp(-(distance.square()) / (2 * sigma**2))
                for group, neighbor_count in enumerate(neighbors_per_group):
                    if neighbor_count == 0:
                        continue
                    selected = torch.multinomial(
                        probability,
                        min(neighbor_count, self.pixel_count),
                        replacement=False,
                        generator=generator,
                    )
                    pair_mask[
                        2 * selected + group,
                        source,
                    ] = True
        elif getattr(layer, "has_feedback", False):
            target_position = (
                torch.arange(
                    self.first_raw_size,
                    dtype=torch.float32,
                )
                + 0.5
            ) / self.first_raw_size
            neighbor_count = max(
                1,
                ceil(fraction * self.first_raw_size),
            )
            for source in range(self.input_size):
                distance = (target_position - source_position[source]).abs()
                probability = torch.exp(-(distance.square()) / (2 * sigma**2))
                selected = torch.multinomial(
                    probability,
                    min(neighbor_count, self.first_raw_size),
                    replacement=False,
                    generator=generator,
                )
                pair_mask[2 * selected, source] = True
                pair_mask[2 * selected + 1, source] = True
            for column in range(self.first_raw_size):
                feedback_source = self.input_size + column
                pair_mask[2 * column, feedback_source] = True
                pair_mask[2 * column + 1, feedback_source] = True
        else:
            neighbor_count = max(
                1,
                ceil(fraction * layer.target_count),
            )
            target_position = (
                torch.arange(
                    layer.target_count,
                    dtype=torch.float32,
                )
                + 0.5
            ) / layer.target_count
            for source in range(layer.source_count):
                distance = (target_position - source_position[source]).abs()
                probability = torch.exp(-(distance.square()) / (2 * sigma**2))
                selected = torch.multinomial(
                    probability,
                    min(neighbor_count, layer.target_count),
                    replacement=False,
                    generator=generator,
                )
                pair_mask[selected, source] = True
        return pair_mask[layer.target_index, layer.source_index]

    @staticmethod
    def _grid_coordinates(
        height: int,
        width: int,
        channels: int,
    ) -> Tensor:
        """Return normalized Cartesian coordinates for channel-interleaved cells."""
        spatial_index = torch.arange(height * width * channels) // channels
        y = spatial_index // width
        x = spatial_index % width
        return torch.stack(
            [
                (y.to(torch.float32) + 0.5) / height,
                (x.to(torch.float32) + 0.5) / width,
            ],
            dim=1,
        )

    def _spatial_connection_mask(
        self,
        layer_index: int,
        fraction: float,
        sigma: float,
        generator: torch.Generator,
    ) -> Tensor:
        """Sample fixed-fan-out edges from a Cartesian Gaussian neighborhood."""
        if self.hidden_spatial_sides is None or self.hidden_spatial_shapes is None:
            raise RuntimeError("Spatial connectivity requires hidden spatial sides")
        layer = self.layers[layer_index]
        pair_mask = torch.zeros(
            layer.target_count,
            layer.source_count,
            dtype=torch.bool,
        )
        if layer_index == 0:
            input_channels = self.channels * (2 if self.pixel_residual_input else 1)
            sensory_coordinates = self._grid_coordinates(
                self.grid_size,
                self.grid_size,
                input_channels,
            )
            if getattr(layer, "has_feedback", False):
                side = self.hidden_spatial_sides[0]
                feedback_coordinates = self._grid_coordinates(side, side, 1)
                source_coordinates = torch.cat(
                    [sensory_coordinates, feedback_coordinates],
                    dim=0,
                )
            else:
                source_coordinates = sensory_coordinates
        elif layer_index == self.output_layer_index and self.output_from_all_hidden:
            source_coordinates = torch.cat(
                [self._grid_coordinates(*shape) for shape in self.hidden_spatial_shapes]
            )
        else:
            source_coordinates = self._grid_coordinates(
                *self.hidden_spatial_shapes[layer_index - 1],
            )

        if layer_index == self.output_layer_index:
            base_target_coordinates = self._grid_coordinates(
                self.grid_size,
                self.grid_size,
                self.channels,
            )
            total_neighbors = max(1, ceil(fraction * layer.target_count))
            first_group = (total_neighbors + 1) // 2
            neighbors_per_group = [first_group, total_neighbors - first_group]
            for source in range(layer.source_count):
                distance_squared = (
                    (base_target_coordinates - source_coordinates[source])
                    .square()
                    .sum(dim=1)
                )
                probability = torch.exp(-distance_squared / (2 * sigma**2))
                for group, neighbor_count in enumerate(neighbors_per_group):
                    if neighbor_count == 0:
                        continue
                    selected = torch.multinomial(
                        probability,
                        min(neighbor_count, self.pixel_count),
                        replacement=False,
                        generator=generator,
                    )
                    pair_mask[2 * selected + group, source] = True
        elif getattr(layer, "has_feedback", False):
            side = self.hidden_spatial_sides[0]
            target_coordinates = self._grid_coordinates(side, side, 1)
            neighbor_count = max(1, ceil(fraction * self.first_raw_size))
            for source in range(self.input_size):
                distance_squared = (
                    (target_coordinates - source_coordinates[source])
                    .square()
                    .sum(dim=1)
                )
                probability = torch.exp(-distance_squared / (2 * sigma**2))
                selected = torch.multinomial(
                    probability,
                    min(neighbor_count, self.first_raw_size),
                    replacement=False,
                    generator=generator,
                )
                pair_mask[2 * selected, source] = True
                pair_mask[2 * selected + 1, source] = True
            for column in range(self.first_raw_size):
                feedback_source = self.input_size + column
                pair_mask[2 * column, feedback_source] = True
                pair_mask[2 * column + 1, feedback_source] = True
        else:
            side = self.hidden_spatial_sides[layer_index]
            target_coordinates = self._grid_coordinates(side, side, 1)
            neighbor_count = max(1, ceil(fraction * layer.target_count))
            for source in range(layer.source_count):
                distance_squared = (
                    (target_coordinates - source_coordinates[source])
                    .square()
                    .sum(dim=1)
                )
                probability = torch.exp(-distance_squared / (2 * sigma**2))
                selected = torch.multinomial(
                    probability,
                    min(neighbor_count, layer.target_count),
                    replacement=False,
                    generator=generator,
                )
                pair_mask[selected, source] = True
        return pair_mask[layer.target_index, layer.source_index]

    def reset_state(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "reset_state"):
                layer.reset_state()
        self.previous_first_raw = torch.zeros(
            self.first_raw_size,
            device=self.device,
        )
        self.previous_input_frame = torch.zeros(
            self.pixel_count,
            device=self.device,
        )

    def _ensure_bcm_state(self) -> None:
        """Migrate old checkpoint names and validate neuron-owned BCM state."""
        recent = getattr(
            self,
            "recent_squared_activity",
            getattr(self, "weight_activity_ema", None),
        )
        threshold = getattr(
            self,
            "sliding_activity_threshold",
            getattr(self, "weight_activity_target", None),
        )
        if recent is None or len(recent) != len(self.layers):
            recent = [torch.zeros(layer.target_count) for layer in self.layers]
        if threshold is None or len(threshold) != len(self.layers):
            threshold = [torch.zeros(layer.target_count) for layer in self.layers]
        self.recent_squared_activity = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_zeros(layer.target_count)
            )
            for value, layer in zip(recent, self.layers)
        ]
        self.sliding_activity_threshold = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_zeros(layer.target_count)
            )
            for value, layer in zip(threshold, self.layers)
        ]
        bias_gains = getattr(self, "neuron_bias_proportional_gain", None)
        if bias_gains is None or len(bias_gains) != len(self.layers):
            bias_gains = [
                layer.weight.new_full(
                    (layer.target_count,),
                    self.bias_proportional_gain,
                )
                for layer in self.layers
            ]
        self.neuron_bias_proportional_gain = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_full(
                    (layer.target_count,),
                    self.bias_proportional_gain,
                )
            )
            for value, layer in zip(bias_gains, self.layers)
        ]
        self.minimum_ais_gain_ratio = getattr(
            self,
            "minimum_ais_gain_ratio",
            getattr(self, "minimum_homeostatic_gain_ratio", 0.25),
        )
        self.maximum_ais_gain_ratio = getattr(
            self,
            "maximum_ais_gain_ratio",
            getattr(self, "maximum_homeostatic_gain_ratio", 4.0),
        )
        self.__dict__.pop("neuron_weight_proportional_gain", None)
        self.__dict__.pop("minimum_homeostatic_gain_ratio", None)
        self.__dict__.pop("maximum_homeostatic_gain_ratio", None)
        self.__dict__.pop("weight_activity_ema", None)
        self.__dict__.pop("weight_activity_target", None)

    def _ensure_correction_gain_state(self) -> None:
        """Add correction-persistence dendritic gains to older checkpoints."""
        self.correction_gain_adaptation_rate = getattr(
            self,
            "correction_gain_adaptation_rate",
            0.0,
        )
        self.minimum_dendritic_gain_ratio = getattr(
            self,
            "minimum_dendritic_gain_ratio",
            0.25,
        )
        self.maximum_dendritic_gain_ratio = getattr(
            self,
            "maximum_dendritic_gain_ratio",
            4.0,
        )
        bias_gains = getattr(self, "neuron_dendritic_bias_gain", None)
        if bias_gains is None or len(bias_gains) != len(self.layers):
            bias_gains = [
                layer.weight.new_full(
                    (layer.target_count,),
                    self.bias_proportional_gain,
                )
                for layer in self.layers
            ]
        weight_gains = getattr(self, "neuron_dendritic_weight_gain", None)
        if weight_gains is None or len(weight_gains) != len(self.layers):
            weight_gains = [
                layer.weight.new_full(
                    (layer.target_count,),
                    self.weight_learning_rate,
                )
                for layer in self.layers
            ]
        self.neuron_dendritic_bias_gain = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_full(
                    (layer.target_count,),
                    self.bias_proportional_gain,
                )
            )
            for value, layer in zip(bias_gains, self.layers)
        ]
        self.neuron_dendritic_weight_gain = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_full(
                    (layer.target_count,),
                    self.weight_learning_rate,
                )
            )
            for value, layer in zip(weight_gains, self.layers)
        ]

    def _ensure_pruning_state(self) -> None:
        """Add source-opportunity counters to checkpoints that predate them."""
        opportunities = getattr(self, "source_opportunity_counts", None)
        if opportunities is None or len(opportunities) != len(self.layers):
            opportunities = [
                torch.zeros(
                    layer.edge_count,
                    dtype=torch.int64,
                    device=layer.weight.device,
                )
                for layer in self.layers
            ]
        self.source_opportunity_counts = [
            (
                value
                if value.numel() == layer.edge_count
                else torch.zeros(
                    layer.edge_count,
                    dtype=torch.int64,
                    device=layer.weight.device,
                )
            )
            for value, layer in zip(opportunities, self.layers)
        ]

    def _ensure_ais_state(self) -> None:
        """Add neuron threshold and fixed output-weight state to old checkpoints."""
        self.dendritic_plasticity = getattr(self, "dendritic_plasticity", True)
        self.output_from_all_hidden = getattr(
            self,
            "output_from_all_hidden",
            False,
        )
        self.ais_activity_homeostasis = getattr(
            self,
            "ais_activity_homeostasis",
            False,
        )
        self._initial_first_layer_feedback_scale = getattr(
            self,
            "_initial_first_layer_feedback_scale",
            1.0,
        )
        feedback_input_scale = getattr(
            self,
            "first_layer_feedback_input_scale",
            None,
        )
        if (
            feedback_input_scale is None
            or feedback_input_scale.numel() != self.first_raw_size
        ):
            self.first_layer_feedback_input_scale = self.layers[0].weight.new_ones(
                self.first_raw_size
            )
        thresholds = getattr(self, "ais_threshold", None)
        if thresholds is None or len(thresholds) != len(self.layers):
            thresholds = [
                layer.weight.new_zeros(layer.target_count) for layer in self.layers
            ]
        self.ais_threshold = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_zeros(layer.target_count)
            )
            for value, layer in zip(thresholds, self.layers)
        ]
        weights = getattr(self, "neuron_weight", None)
        if weights is None or len(weights) != len(self.layers):
            weights = [
                layer.weight.new_ones(layer.target_count) for layer in self.layers
            ]
        self.neuron_weight = [
            (
                value
                if value.numel() == layer.target_count
                else layer.weight.new_ones(layer.target_count)
            )
            for value, layer in zip(weights, self.layers)
        ]
        if not hasattr(self, "output_source_sign"):
            self.output_source_sign = self.hidden_output_sign[-1]
        self.__dict__.pop("ais_controllers", None)

    def to(
        self,
        device: torch.device | str,
    ) -> DeepMovingDotPredictor:
        """Move all forward and learning state to one compute device."""
        self._ensure_bcm_state()
        self._ensure_correction_gain_state()
        self._ensure_pruning_state()
        self._ensure_ais_state()
        self.device = torch.device(device)
        for layer in self.layers:
            layer.to(self.device)
        for controller in self.bias_controllers:
            controller.to(self.device)
        self.ais_threshold = [
            threshold.to(self.device) for threshold in self.ais_threshold
        ]
        self.neuron_weight = [weight.to(self.device) for weight in self.neuron_weight]
        self.activity_counts = [
            counts.to(self.device) for counts in self.activity_counts
        ]
        self.source_opportunity_counts = [
            counts.to(self.device) for counts in self.source_opportunity_counts
        ]
        self.corrected_edges = [
            corrected.to(self.device) for corrected in self.corrected_edges
        ]
        self.scene_active_edges = [
            active.to(self.device) for active in self.scene_active_edges
        ]
        self.sliding_activity_threshold = [
            activity.to(self.device) for activity in self.sliding_activity_threshold
        ]
        self.recent_squared_activity = [
            activity.to(self.device) for activity in self.recent_squared_activity
        ]
        self.neuron_bias_proportional_gain = [
            gain.to(self.device) for gain in self.neuron_bias_proportional_gain
        ]
        self.neuron_dendritic_bias_gain = [
            gain.to(self.device) for gain in self.neuron_dendritic_bias_gain
        ]
        self.neuron_dendritic_weight_gain = [
            gain.to(self.device) for gain in self.neuron_dendritic_weight_gain
        ]
        self.hidden_inhibitory = tuple(
            mask.to(self.device) for mask in self.hidden_inhibitory
        )
        self.hidden_output_sign = tuple(
            sign.to(self.device) for sign in self.hidden_output_sign
        )
        self.output_source_sign = self.output_source_sign.to(self.device)
        self.previous_first_raw = self.previous_first_raw.to(self.device)
        self.previous_input_frame = self.previous_input_frame.to(self.device)
        self.first_layer_feedback_input_scale = (
            self.first_layer_feedback_input_scale.to(self.device)
        )
        self.connection_update_scale = [
            scale.to(self.device) for scale in self.connection_update_scale
        ]
        self.initial_weight = [weight.to(self.device) for weight in self.initial_weight]
        self.initial_bias = [bias.to(self.device) for bias in self.initial_bias]
        return self

    def _zero_inhibitory_biases(self, layer_index: int | None = None) -> None:
        """Keep inhibitory (GABA_A) dendritic biases fixed at zero."""
        indices = range(len(self.layers)) if layer_index is None else (layer_index,)
        for idx in indices:
            inh_mask = ~(self._edge_sign(idx) > 0)
            if torch.any(inh_mask):
                self.layers[idx].bias.masked_fill_(inh_mask, 0.0)

    def _edge_sign(self, layer_index: int) -> Tensor:
        layer = self.layers[layer_index]
        if getattr(layer, "has_feedback", False):
            return layer.edge_sign()
        if layer_index == 0:
            return layer.weight.new_ones(layer.edge_count)
        if layer_index == self.output_layer_index:
            return self.output_source_sign[layer.source_index]
        return self.hidden_output_sign[layer_index - 1][layer.source_index]

    def _effective_edge_sign(self, layer_index: int, source: Tensor) -> Tensor:
        """Return signed drive sensitivity (+1/-1 current-based or (E_i - u_j)/(g_L + sum g) conductance-based)."""
        edge_sign = self._edge_sign(layer_index)
        if not getattr(self, "conductance_mode", False):
            return edge_sign
        layer = self.layers[layer_index]
        u_j, g_ij = self._integrated_drive(layer_index, source)
        g_sum = layer.sum_by_target(g_ij)
        reversal_scale = getattr(self, "reversal_scale", 1.0)
        leak = getattr(self, "leak_conductance", 1.0)
        reversal = torch.where(
            edge_sign > 0,
            source.new_full((), reversal_scale),
            source.new_full((), -reversal_scale),
        )
        denom = (leak + g_sum[layer.target_index]).clamp_min(1e-12)
        return (reversal - u_j[layer.target_index]) / denom

    def _forward_layer(
        self,
        layer_index: int,
        source: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not hasattr(self, "ais_threshold"):
            self._ensure_ais_state()
        conductance_mode = getattr(self, "conductance_mode", False)
        reversal_scale = getattr(self, "reversal_scale", 1.0)
        leak = getattr(self, "leak_conductance", 1.0)
        return forward_sparse_layer(
            self.layers[layer_index],
            source,
            ais_threshold=self.ais_threshold[layer_index],
            neuron_weight=self.neuron_weight[layer_index],
            edge_sign=self._edge_sign(layer_index),
            conductance_mode=conductance_mode,
            leak_conductance=leak,
            excitatory_reversal=reversal_scale,
            inhibitory_reversal=-reversal_scale,
        )

    def _integrated_drive(
        self,
        layer_index: int,
        source: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return signed whole-neuron drive and per-edge dendritic contribution."""
        conductance_mode = getattr(self, "conductance_mode", False)
        reversal_scale = getattr(self, "reversal_scale", 1.0)
        leak = getattr(self, "leak_conductance", 1.0)
        return integrate_sparse_layer(
            self.layers[layer_index],
            source,
            edge_sign=self._edge_sign(layer_index),
            conductance_mode=conductance_mode,
            leak_conductance=leak,
            excitatory_reversal=reversal_scale,
            inhibitory_reversal=-reversal_scale,
        )

    def _sensory_first_raw(
        self,
        source: Tensor,
        contribution: Tensor | None = None,
    ) -> Tensor:
        """Return uninhibited sensory drive per Layer 0 spatial column."""
        layer = self.layers[0]
        if hasattr(layer, "uninhibited_sensory_drive"):
            if not hasattr(self, "ais_threshold"):
                self._ensure_ais_state()
            return layer.uninhibited_sensory_drive(
                source,
                contribution=contribution,
                ais_threshold=self.ais_threshold[0],
                neuron_weight=self.neuron_weight[0],
            )
        if contribution is None:
            contribution = layer.edge_contribution(source)
        sensory_on_edge = (layer.source_index < self.input_size) & (
            (layer.target_index % 2) == 0
        )
        sensory_drive = torch.zeros(
            self.first_raw_size,
            dtype=source.dtype,
            device=source.device,
        )
        sensory_drive.scatter_add_(
            0,
            layer.target_index[sensory_on_edge] // 2,
            contribution[sensory_on_edge],
        )
        if not hasattr(self, "ais_threshold"):
            self._ensure_ais_state()
        on_threshold = self.ais_threshold[0][0::2]
        on_weight = self.neuron_weight[0][0::2]
        activated = torch.relu(sensory_drive - on_threshold) * on_weight
        scale = getattr(self, "first_layer_feedback_input_scale", None)
        if scale is None or scale.numel() != self.first_raw_size:
            return activated
        return activated / scale.to(activated.device).clamp_min(1e-12)

    def prime_state(self, first_frame: Tensor) -> None:
        self.reset_state()
        if self.pixel_residual_input:
            self.previous_input_frame = first_frame.flatten().clone()
            return
        if self.current_frame_input:
            return
        for layer_index, layer in enumerate(self.layers):
            if getattr(layer, "has_feedback", False):
                source = torch.cat([first_frame.flatten(), layer.previous_feedback])
                _, _, contribution = self._forward_layer(layer_index, source)
                layer.previous_feedback = layer.uninhibited_sensory_drive(
                    source,
                    contribution,
                    ais_threshold=(
                        self.ais_threshold[layer_index]
                        if hasattr(self, "ais_threshold")
                        else None
                    ),
                    neuron_weight=(
                        self.neuron_weight[layer_index]
                        if hasattr(self, "neuron_weight")
                        else None
                    ),
                ).clone()

    def forward(self, current_frame: Tensor) -> DeepVideoRecord:
        self._integrals_advanced = False
        current_input = current_frame.flatten()
        if self.pixel_residual_input:
            input_change = current_input - self.previous_input_frame
            model_input = torch.stack(
                [
                    torch.relu(input_change),
                    torch.relu(-input_change),
                ],
                dim=1,
            ).flatten()
            self.previous_input_frame = current_input.clone()
        else:
            model_input = current_input
        previous_first_raw = self.previous_first_raw.clone()
        source = model_input
        raw_hidden: list[Tensor] = []
        hidden: list[Tensor] = []
        layer_source: list[Tensor] = []
        layer_target: list[Tensor] = []
        edge_active: list[Tensor] = []
        edge_contribution: list[Tensor] = []

        for stage, layer_index in enumerate(self.hidden_layer_indices):
            layer = self.layers[layer_index]
            if getattr(layer, "has_feedback", False):
                source = torch.cat([source, layer.previous_feedback])
            layer_source.append(source)
            raw, active, contribution = self._forward_layer(
                layer_index,
                source,
            )
            layer_target.append(raw)
            raw_hidden.append(raw)
            edge_active.append(active)
            edge_contribution.append(contribution)
            state = raw
            if getattr(layer, "has_feedback", False):
                layer.previous_feedback = layer.uninhibited_sensory_drive(
                    source,
                    contribution,
                    ais_threshold=(
                        self.ais_threshold[layer_index]
                        if hasattr(self, "ais_threshold")
                        else None
                    ),
                    neuron_weight=(
                        self.neuron_weight[layer_index]
                        if hasattr(self, "neuron_weight")
                        else None
                    ),
                ).clone()
            elif stage == 0:
                self.previous_first_raw = raw.clone()
            hidden.append(state)
            source = state

        if self.output_from_all_hidden:
            source = torch.cat(hidden)
        layer_source.append(source)
        output, output_active, output_contribution = self._forward_layer(
            self.output_layer_index,
            source,
        )
        layer_target.append(output)
        edge_active.append(output_active)
        edge_contribution.append(output_contribution)
        output_pairs = output.reshape(self.pixel_count, 2)
        predicted_delta = output_pairs[:, 0] - output_pairs[:, 1]
        return DeepVideoRecord(
            current_input=model_input,
            previous_first_raw=previous_first_raw,
            raw_hidden=tuple(raw_hidden),
            hidden=tuple(hidden),
            layer_source=tuple(layer_source),
            layer_target=tuple(layer_target),
            output=output,
            predicted_delta=predicted_delta.reshape(self.frame_shape),
            edge_active=tuple(edge_active),
            edge_contribution=tuple(edge_contribution),
        )

    def record_from_pair(
        self,
        previous_frame: Tensor,
        current_frame: Tensor,
    ) -> DeepVideoRecord:
        saved_state = self.previous_first_raw.clone()
        saved_input_frame = self.previous_input_frame.clone()
        self.prime_state(previous_frame)
        record = self.forward(current_frame)
        self.previous_first_raw = saved_state
        self.previous_input_frame = saved_input_frame
        return record

    def record_from_scenes(
        self,
        scenes: list[Tensor] | list[tuple[Tensor, Tensor]],
    ) -> list[DeepVideoRecord]:
        """Record forward transitions across multi-frame scenes or 2-frame pairs."""
        saved_state = self.previous_first_raw.clone()
        saved_input_frame = self.previous_input_frame.clone()
        records: list[DeepVideoRecord] = []
        try:
            for scene in scenes:
                if isinstance(scene, tuple):
                    previous, current = scene
                    frames = torch.stack(
                        [previous.to(self.device), current.to(self.device)],
                        dim=0,
                    )
                else:
                    frames = scene.to(self.device)
                if frames.shape[0] < 2:
                    raise ValueError("Each calibration scene needs at least two frames")
                self.prime_state(frames[0])
                for frame_index in range(1, frames.shape[0]):
                    records.append(self.forward(frames[frame_index]))
        finally:
            self.previous_first_raw = saved_state
            self.previous_input_frame = saved_input_frame
        return records

    def _calibrate_first_layer_feedback_thresholds(
        self,
        scenes: list[Tensor] | list[tuple[Tensor, Tensor]],
        quantile: float,
    ) -> tuple[Tensor, Tensor]:
        """Calibrate sensory thresholds and recurrent interneuron gain across scenes."""
        layer = self.layers[0]
        if hasattr(layer, "calibrate_biases"):

            def sample_sources() -> Tensor:
                records = self.record_from_scenes(scenes)
                return torch.stack(
                    [self._recorded_source(record, 0) for record in records]
                )

            return layer.calibrate_biases(sample_sources, quantile)
        sensory_edge = layer.source_index < self.input_size
        feedback_edge = layer.source_index >= self.input_size
        layer.bias[feedback_edge] = float("inf")
        sensory_records = self.record_from_scenes(scenes)
        sensory_samples = torch.stack(
            [
                self._recorded_source(record, 0)[: self.input_size]
                for record in sensory_records
            ]
        )
        sensory_threshold = torch.quantile(
            sensory_samples,
            quantile,
            dim=0,
        )
        layer.bias[sensory_edge] = (
            layer.weight[sensory_edge]
            * sensory_threshold[layer.source_index[sensory_edge]]
        )
        layer.bias[feedback_edge] = 0.0
        self._balance_first_layer_feedback()
        feedback_records = self.record_from_scenes(scenes)
        feedback_samples = torch.stack(
            [
                self._recorded_source(record, 0)[self.input_size :]
                for record in feedback_records
            ]
        )
        feedback_threshold = torch.zeros(
            self.first_raw_size,
            dtype=layer.weight.dtype,
            device=self.device,
        )
        source_samples = torch.cat([sensory_samples, feedback_samples], dim=1)
        source_threshold = torch.cat([sensory_threshold, feedback_threshold], dim=0)
        return source_samples, source_threshold

    def _balance_first_layer_feedback(
        self,
        source_samples: Tensor | None = None,
    ) -> float:
        """Align Layer 0 interneuron input scale so feedback matches sensory drive."""
        layer = self.layers[0]
        if hasattr(layer, "balance_feedback"):
            return layer.balance_feedback(source_samples)
        return 1.0

    def _calibrate_bcm_activity(
        self,
        layer_index: int,
        source_samples: Tensor,
    ) -> None:
        """Initialize recent activity and its sliding threshold equally."""
        self._ensure_bcm_state()
        layer = self.layers[layer_index]
        squared_activity = torch.zeros(
            layer.target_count,
            dtype=layer.weight.dtype,
            device=self.device,
        )
        for source in source_samples:
            target, _, _ = self._forward_layer(layer_index, source)
            squared_activity += target.square()
        target_squared_activity = squared_activity / source_samples.shape[0]
        self.sliding_activity_threshold[layer_index].copy_(target_squared_activity)
        self.recent_squared_activity[layer_index].copy_(target_squared_activity)

    def calibrate_biases(
        self,
        scenes: list[Tensor] | list[tuple[Tensor, Tensor]],
        *,
        target_activity: float = 0.05,
    ) -> tuple[float, ...]:
        """Set gate thresholds from unlabeled source-activation quantiles."""
        if not scenes:
            raise ValueError("Bias calibration requires calibration scenes")
        if not 0 < target_activity < 1:
            raise ValueError("target_activity must be between zero and one")
        quantile = 1.0 - target_activity
        median_thresholds: list[float] = []
        for layer_index, layer in enumerate(self.layers):

            def sample_sources() -> Tensor:
                records = self.record_from_scenes(scenes)
                return torch.stack(
                    [self._recorded_source(record, layer_index) for record in records]
                )

            source_samples, source_threshold = layer.calibrate_biases(
                sample_sources,
                quantile,
            )
            self.initial_bias[layer_index] = layer.bias.clone()
            self._calibrate_bcm_activity(
                layer_index,
                source_samples,
            )
            median_thresholds.append(float(source_threshold.median().item()))
        return tuple(median_thresholds)

    def normalize_initial_active_fan_in(
        self,
        scenes: list[Tensor] | list[tuple[Tensor, Tensor]],
        *,
        target_activity: float = 0.05,
    ) -> tuple[float, ...]:
        """Normalize expected active fan-in while walking layers in order."""
        if not scenes:
            raise ValueError("Fan-in normalization requires calibration scenes")
        if not 0 < target_activity < 1:
            raise ValueError("target_activity must be between zero and one")
        quantile = 1.0 - target_activity
        mean_active_fan_in: list[float] = []
        for layer_index, layer in enumerate(self.layers):

            def sample_sources() -> Tensor:
                records = self.record_from_scenes(scenes)
                return torch.stack(
                    [self._recorded_source(record, layer_index) for record in records]
                )

            source_samples, _ = layer.calibrate_biases(
                sample_sources,
                quantile,
            )
            if getattr(self, "lock_inhibitory_bias", False):
                self._zero_inhibitory_biases(layer_index)
            scale_fan_in = layer_index not in {0, self.output_layer_index}
            _, mean_fan_in = layer.normalize_active_fan_in(
                source_samples,
                scale_fan_in=scale_fan_in,
            )
            if getattr(layer, "has_feedback", False):
                layer.balance_feedback(source_samples)
            if getattr(self, "lock_inhibitory_bias", False):
                self._zero_inhibitory_biases(layer_index)
            self.initial_weight[layer_index] = layer.weight.clone()
            self.initial_bias[layer_index] = layer.bias.clone()
            self._calibrate_bcm_activity(
                layer_index,
                source_samples,
            )
            mean_active_fan_in.append(mean_fan_in)
        self.initial_active_fan_in = tuple(mean_active_fan_in)
        return self.initial_active_fan_in

    def normalize_initial_inhibitory_balance(
        self,
        scenes: list[Tensor] | list[tuple[Tensor, Tensor]],
    ) -> tuple[float, ...]:
        """Balance sampled excitatory and inhibitory input at each signed layer."""
        if not scenes:
            raise ValueError("Inhibitory normalization requires calibration scenes")
        median_scales: list[float] = []
        for layer_index, layer in enumerate(self.layers[:-1]):
            records = self.record_from_scenes(scenes)
            source_samples = torch.stack(
                [self._recorded_source(record, layer_index) for record in records]
            )
            edge_sign = self._edge_sign(layer_index)
            scale = layer.normalize_inhibitory_balance(source_samples, edge_sign)
            if getattr(self, "lock_inhibitory_bias", False):
                self._zero_inhibitory_biases(layer_index)
            self.initial_weight[layer_index] = layer.weight.clone()
            self.initial_bias[layer_index] = layer.bias.clone()
            self._calibrate_bcm_activity(layer_index, source_samples)
            median_scales.append(scale)
        return tuple(median_scales)

    def _source_request_from_plasticity(
        self,
        layer_index: int,
        recorded_source: Tensor,
        requested_weight_update: Tensor,
    ) -> Tensor:
        """Recover signed output correction from local plasticity requests."""
        layer = self.layers[layer_index]
        source_activation = recorded_source[layer.source_index]
        eligible = (requested_weight_update != 0) & (source_activation > 0)
        edge_request = requested_weight_update.new_zeros(requested_weight_update.shape)
        self._ensure_correction_gain_state()
        edge_gain = self.neuron_dendritic_weight_gain[layer_index][layer.target_index]
        denominator = edge_gain * source_activation
        eligible &= denominator > 0
        edge_request[eligible] = (
            requested_weight_update[eligible] / denominator[eligible]
        )
        correction_sum = recorded_source.new_zeros(layer.source_count)
        correction_count = recorded_source.new_zeros(layer.source_count)
        correction_sum.scatter_add_(0, layer.source_index, edge_request)
        correction_count.scatter_add_(
            0,
            layer.source_index,
            eligible.to(recorded_source.dtype),
        )
        source_correction = correction_sum / correction_count.clamp_min(1.0)
        return (recorded_source + source_correction).clamp_min(0.0)

    def _recorded_source(
        self,
        record: DeepVideoRecord,
        layer_index: int,
    ) -> Tensor:
        return record.layer_source[layer_index]

    def _recorded_target(
        self,
        record: DeepVideoRecord,
        layer_index: int,
    ) -> Tensor:
        return record.layer_target[layer_index]

    def _update_bcm_activity(self, record: DeepVideoRecord) -> None:
        """Track recent activity and a slower neuron-owned reference."""
        ais_homeostasis = getattr(self, "ais_activity_homeostasis", False)
        if not ais_homeostasis:
            return
        self._ensure_bcm_state()
        ema_gain = getattr(
            self,
            "recent_activity_gain",
            getattr(self, "weight_activity_ema_gain", 1e-3),
        )
        threshold_gain = getattr(
            self,
            "sliding_threshold_gain",
            getattr(self, "weight_activity_threshold_gain", 1e-4),
        )
        for layer_index, (
            activity_ema,
            activity_threshold,
            recorded_target,
        ) in enumerate(
            zip(
                self.recent_squared_activity,
                self.sliding_activity_threshold,
                record.layer_target,
            )
        ):
            update_bcm_activity(
                self.layers[layer_index],
                recorded_target,
                recent_squared_activity=activity_ema,
                sliding_activity_threshold=activity_threshold,
                neuron_bias_proportional_gain=self.neuron_bias_proportional_gain[
                    layer_index
                ],
                bias_proportional_gain=self.bias_proportional_gain,
                recent_activity_gain=ema_gain,
                sliding_threshold_gain=threshold_gain,
                minimum_ais_gain_ratio=self.minimum_ais_gain_ratio,
                maximum_ais_gain_ratio=self.maximum_ais_gain_ratio,
                regulate_threshold=False,
            )

    def _update_correction_gains(
        self,
        layer_index: int,
        edge_correction: Tensor,
    ) -> None:
        """Adapt dendritic proportional gains from correction persistence."""
        self._ensure_correction_gain_state()
        update_correction_gains(
            self.layers[layer_index],
            self.bias_controllers[layer_index],
            edge_correction,
            neuron_dendritic_bias_gain=self.neuron_dendritic_bias_gain[layer_index],
            neuron_dendritic_weight_gain=self.neuron_dendritic_weight_gain[layer_index],
            bias_proportional_gain=self.bias_proportional_gain,
            weight_learning_rate=self.weight_learning_rate,
            adaptation_rate=self.correction_gain_adaptation_rate,
            minimum_gain_ratio=self.minimum_dendritic_gain_ratio,
            maximum_gain_ratio=self.maximum_dendritic_gain_ratio,
        )

    def _update_layer(
        self,
        layer_index: int,
        source: Tensor,
        target_correction: Tensor,
        recorded_active: Tensor,
    ) -> Tensor:
        self._ensure_ais_state()
        layer = self.layers[layer_index]
        dendritic_plasticity = getattr(self, "dendritic_plasticity", True)
        if dendritic_plasticity and layer_index != self.output_layer_index:
            self.corrected_edges[layer_index] |= recorded_active & (
                target_correction[layer.target_index].abs() > 1e-8
            )
        raw_edge_sign = self._edge_sign(layer_index)
        edge_sign = self._effective_edge_sign(layer_index, source)
        self._ensure_bcm_state()
        neuron_bias_gain = self.neuron_bias_proportional_gain[layer_index]
        neuron_weight = self.neuron_weight[layer_index]
        drive_correction = target_correction / neuron_weight.clamp_min(
            torch.finfo(neuron_weight.dtype).eps
        )

        ais_homeostasis = getattr(self, "ais_activity_homeostasis", False)
        if ais_homeostasis:
            integrated, _ = self._integrated_drive(layer_index, source)
            recorded_ais_activation = torch.relu(
                integrated - self.ais_threshold[layer_index]
            )
            neuron_active = recorded_ais_activation > 0
            threshold_correction = torch.where(
                neuron_active
                & ~((self.ais_threshold[layer_index] <= 0) & (drive_correction > 0)),
                drive_correction,
                torch.zeros_like(drive_correction),
            )

        if ais_homeostasis:
            threshold_update = neuron_bias_gain * threshold_correction
            self.ais_threshold[layer_index].sub_(threshold_update)
            self.ais_threshold[layer_index].clamp_min_(0.0)

        edge_correction = (
            edge_sign * drive_correction[layer.target_index] * recorded_active
        )
        self._update_correction_gains(layer_index, edge_correction)
        if dendritic_plasticity:
            dendritic_bias_gain = self.neuron_dendritic_bias_gain[layer_index]
            if self.bias_proportional_gain > 0:
                proportional_scale = (
                    dendritic_bias_gain[layer.target_index]
                    / self.bias_proportional_gain
                )
            else:
                proportional_scale = 1.0
            lock_inh = getattr(self, "lock_inhibitory_bias", False)
            if lock_inh:
                exc_mask = raw_edge_sign > 0
                ordinary_bias_update = (
                    self.bias_controllers[layer_index].update(
                        edge_correction * exc_mask,
                        proportional_scale=proportional_scale,
                    )
                    * exc_mask
                )
                layer.bias.sub_(ordinary_bias_update)
                layer.bias.clamp_(min=0.0)
                layer.bias.masked_fill_(~exc_mask, 0.0)
            else:
                ordinary_bias_update = self.bias_controllers[layer_index].update(
                    edge_correction,
                    proportional_scale=proportional_scale,
                )
                layer.bias.sub_(ordinary_bias_update)
                layer.bias.clamp_(min=0.0)

        final_active = (layer.edge_contribution(source) > 0) & recorded_active
        dendritic_weight_gain = self.neuron_dendritic_weight_gain[layer_index]
        requested_weight_update = (
            dendritic_weight_gain[layer.target_index]
            * edge_sign
            * drive_correction[layer.target_index]
            * source[layer.source_index]
            * final_active
        )
        if not dendritic_plasticity:
            return requested_weight_update
        maximum_weight = getattr(self, "maximum_weight", 1.0)
        bounded_weight_update = torch.where(
            (layer.weight >= maximum_weight) & (requested_weight_update > 0),
            torch.zeros_like(requested_weight_update),
            requested_weight_update,
        )
        previous_weight = layer.weight.clone()
        apply_soft_weight_update_(
            layer.weight,
            bounded_weight_update,
            minimum_weight=self.minimum_weight,
            maximum_weight=maximum_weight,
        )
        applied_weight_update = layer.weight - previous_weight
        replay_signal = getattr(self, "plasticity_replay_signal", "requested")
        if replay_signal == "requested":
            return requested_weight_update
        return applied_weight_update

    def _ensure_integrals_advanced(self) -> None:
        if not getattr(self, "_integrals_advanced", False):
            for controller in self.bias_controllers:
                controller.advance_cycle()
            self._integrals_advanced = True

    def correct(
        self,
        record: DeepVideoRecord,
        target_delta: Tensor,
    ) -> Tensor:
        """Use direct output error, then invert only between hidden layers."""
        self._ensure_integrals_advanced()
        self._update_bcm_activity(record)
        flat_target = target_delta.flatten()
        error = flat_target - record.predicted_delta.flatten()
        output_correction = torch.stack([error, -error], dim=1).flatten()
        output_index = self.output_layer_index
        last_source = record.layer_source[output_index]
        self._update_layer(
            output_index,
            last_source,
            output_correction,
            record.edge_active[output_index],
        )

        output_layer = self.layers[output_index]
        hidden_output_correction = torch.stack(
            [error, -error],
            dim=1,
        ).flatten()
        output_edge_correction = (
            hidden_output_correction[output_layer.target_index]
            * self._effective_edge_sign(output_index, last_source)
            * record.edge_active[output_index]
        )
        hidden_correction_sum = last_source.new_zeros(output_layer.source_count)
        hidden_correction_sum.scatter_add_(
            0,
            output_layer.source_index,
            output_edge_correction * record.edge_contribution[output_index],
        )
        outgoing_contribution = last_source.new_zeros(output_layer.source_count)
        outgoing_contribution.scatter_add_(
            0,
            output_layer.source_index,
            record.edge_contribution[output_index],
        )
        hidden_correction = hidden_correction_sum / outgoing_contribution.clamp_min(
            1e-12
        )
        hidden_correction *= last_source > 0
        if self.output_from_all_hidden:
            output_direct_corrections: tuple[Tensor | None, ...] = tuple(
                torch.split(hidden_correction, self.hidden_widths)
            )
        else:
            output_direct_corrections = (
                *(None for _ in range(self.hidden_layer_count - 1)),
                hidden_correction,
            )

        propagated: Tensor | None = None
        for stage in reversed(range(self.hidden_layer_count)):
            layer_index = self.hidden_layer_indices[stage]
            recorded_hidden = record.hidden[stage]
            correction_requests = []
            direct_correction = output_direct_corrections[stage]
            if direct_correction is not None:
                correction_requests.append(direct_correction)
            if propagated is not None:
                correction_requests.append(propagated - recorded_hidden)
            combined_correction = torch.stack(correction_requests).mean(dim=0)
            desired_hidden = recorded_hidden + combined_correction
            recorded_target = self._recorded_target(
                record,
                layer_index,
            )
            target_correction = desired_hidden - recorded_target

            requested_weight_update: Tensor | None = None
            if self.update_hidden:
                requested_weight_update = self._update_layer(
                    layer_index,
                    self._recorded_source(record, layer_index),
                    target_correction,
                    record.edge_active[layer_index],
                )

            if stage > 0:
                recorded_source = self._recorded_source(record, layer_index)
                if requested_weight_update is not None:
                    propagated = self._source_request_from_plasticity(
                        layer_index,
                        recorded_source,
                        requested_weight_update,
                    )
                else:
                    propagated = recorded_source

        self._ensure_pruning_state()
        for index, active in enumerate(record.edge_active):
            self.activity_counts[index] += active.to(torch.int64)
            layer = self.layers[index]
            self.source_opportunity_counts[index] += (
                record.layer_source[index][layer.source_index] > 0
            ).to(torch.int64)
        self.activity_observations += 1
        return error.square().mean()

    def begin_scene(self) -> None:
        """Start a new scene-local activity record."""
        for active in self.scene_active_edges:
            active.zero_()

    def correct_hidden_requests(
        self,
        record: DeepVideoRecord,
        desired_hidden: tuple[Tensor, ...],
    ) -> None:
        """Apply side-readout requests through the predictive hidden stack."""
        self._ensure_integrals_advanced()
        if len(desired_hidden) != self.hidden_layer_count:
            raise ValueError("Need one desired state for every predictive hidden layer")
        propagated: Tensor | None = None
        for stage in reversed(range(self.hidden_layer_count)):
            recorded_hidden = record.hidden[stage]
            direct_correction = desired_hidden[stage] - recorded_hidden
            if propagated is None:
                combined_desired = recorded_hidden + direct_correction
            else:
                propagated_correction = propagated - recorded_hidden
                combined_desired = recorded_hidden + 0.5 * (
                    direct_correction + propagated_correction
                )

            layer_index = self.hidden_layer_indices[stage]
            target_correction = combined_desired - self._recorded_target(
                record, layer_index
            )
            requested_weight_update: Tensor | None = None
            if self.update_hidden:
                requested_weight_update = self._update_layer(
                    layer_index,
                    self._recorded_source(record, layer_index),
                    target_correction,
                    record.edge_active[layer_index],
                )
            if stage > 0:
                recorded_source = self._recorded_source(record, layer_index)
                if requested_weight_update is not None:
                    propagated = self._source_request_from_plasticity(
                        layer_index,
                        recorded_source,
                        requested_weight_update,
                    )
                else:
                    propagated = recorded_source

    def prune_inactive(
        self,
        *,
        minimum_activity_rate: float = 0.001,
        minimum_weight: float | None = None,
        reset_activity: bool = True,
        conditional_on_source: bool = False,
        minimum_source_opportunities: int = 1,
    ) -> int:
        """Physically remove inactive edges and edges with negligible gain."""
        self._ensure_pruning_state()
        if self.activity_observations == 0:
            return 0
        if minimum_source_opportunities < 1:
            raise ValueError("minimum_source_opportunities must be positive")
        if minimum_weight is None:
            minimum_weight = self.minimum_weight
        pruned = 0
        for index, layer in enumerate(self.layers):
            if conditional_on_source:
                opportunities = self.source_opportunity_counts[index]
                activity_rate = self.activity_counts[index] / opportunities.clamp_min(1)
                enough_evidence = opportunities >= minimum_source_opportunities
                active_enough = (~enough_evidence) | (
                    activity_rate >= minimum_activity_rate
                )
            else:
                activity_rate = self.activity_counts[index] / self.activity_observations
                active_enough = activity_rate >= minimum_activity_rate
            keep = active_enough & (layer.weight > minimum_weight)
            pruned += int((~keep).sum().item())
            layer.filter_edges(keep)
            self.bias_controllers[index].filter_connections(keep)
            self.connection_update_scale[index] = self.connection_update_scale[index][
                keep
            ]
            self.initial_weight[index] = self.initial_weight[index][keep]
            self.initial_bias[index] = self.initial_bias[index][keep]
            self.corrected_edges[index] = self.corrected_edges[index][keep]
            self.scene_active_edges[index] = self.scene_active_edges[index][keep]
            if reset_activity:
                self.activity_counts[index] = torch.zeros(
                    layer.edge_count,
                    dtype=torch.int64,
                    device=self.device,
                )
                self.source_opportunity_counts[index] = torch.zeros(
                    layer.edge_count,
                    dtype=torch.int64,
                    device=self.device,
                )
            else:
                self.activity_counts[index] = self.activity_counts[index][keep]
                self.source_opportunity_counts[index] = self.source_opportunity_counts[
                    index
                ][keep]
        if reset_activity:
            self.activity_observations = 0
        self.total_pruned += pruned
        return pruned

    def present_connection_count(self) -> int:
        return sum(layer.edge_count for layer in self.layers)

    def zero_weight_connection_count(self) -> int:
        return sum(int((layer.weight <= 0).sum().item()) for layer in self.layers)

    def layer_weight_diagnostics(
        self,
    ) -> tuple[LayerWeightDiagnostics, ...]:
        diagnostics: list[LayerWeightDiagnostics] = []
        for layer, initial_weight, initial_bias in zip(
            self.layers,
            self.initial_weight,
            self.initial_bias,
        ):
            if not layer.edge_count:
                diagnostics.append(
                    LayerWeightDiagnostics(
                        connections=0,
                        increased_fraction=0.0,
                        decreased_fraction=0.0,
                        mean_absolute_change=0.0,
                        bias_increased_fraction=0.0,
                        bias_decreased_fraction=0.0,
                        mean_absolute_bias_change=0.0,
                        weight_p10=0.0,
                        weight_median=0.0,
                        weight_p90=0.0,
                    )
                )
                continue
            change = layer.weight - initial_weight
            bias_change = layer.bias - initial_bias
            quantiles = torch.quantile(
                layer.weight,
                layer.weight.new_tensor([0.1, 0.5, 0.9]),
            )
            diagnostics.append(
                LayerWeightDiagnostics(
                    connections=layer.edge_count,
                    increased_fraction=float((change > 0).float().mean().item()),
                    decreased_fraction=float((change < 0).float().mean().item()),
                    mean_absolute_change=float(change.abs().mean().item()),
                    bias_increased_fraction=float(
                        (bias_change > 0).float().mean().item()
                    ),
                    bias_decreased_fraction=float(
                        (bias_change < 0).float().mean().item()
                    ),
                    mean_absolute_bias_change=float(bias_change.abs().mean().item()),
                    weight_p10=float(quantiles[0].item()),
                    weight_median=float(quantiles[1].item()),
                    weight_p90=float(quantiles[2].item()),
                )
            )
        return tuple(diagnostics)

    def learned_parameter_count(self) -> int:
        return 2 * self.present_connection_count()

    def training_state_count(self) -> int:
        return self.present_connection_count()

    def neuron_class_connectivity(
        self,
    ) -> tuple[NeuronClassConnectivity, ...]:
        """Summarize post-pruning fan-in and fan-out by hidden neuron type."""
        summaries: list[NeuronClassConnectivity] = []
        for layer_index, inhibitory in enumerate(self.hidden_inhibitory):
            neuron_count = inhibitory.numel()
            target_index = self.layers[layer_index].target_index
            if getattr(self.layers[layer_index], "has_feedback", False):
                target_index = target_index // 2
            incoming = torch.bincount(
                target_index,
                minlength=neuron_count,
            )
            outgoing_source = self.layers[layer_index + 1].source_index
            if getattr(self.layers[layer_index], "has_feedback", False):
                outgoing_source = outgoing_source // 2
            outgoing = torch.bincount(
                outgoing_source,
                minlength=neuron_count,
            )
            excitatory = ~inhibitory

            def mean_for(values: Tensor, mask: Tensor) -> float:
                if not torch.any(mask):
                    return 0.0
                return values[mask].to(torch.float32).mean().item()

            inhibitory_indices = torch.nonzero(
                inhibitory,
                as_tuple=False,
            ).flatten()
            if inhibitory_indices.numel():
                total_connectivity = incoming + outgoing
                top_offset = torch.argmax(total_connectivity[inhibitory_indices])
                top = int(inhibitory_indices[top_offset].item())
                top_fan_in = int(incoming[top].item())
                top_fan_out = int(outgoing[top].item())
            else:
                top = None
                top_fan_in = 0
                top_fan_out = 0

            summaries.append(
                NeuronClassConnectivity(
                    layer=layer_index + 1,
                    inhibitory_neurons=int(inhibitory.sum().item()),
                    excitatory_neurons=int(excitatory.sum().item()),
                    inhibitory_mean_fan_in=mean_for(
                        incoming,
                        inhibitory,
                    ),
                    excitatory_mean_fan_in=mean_for(
                        incoming,
                        excitatory,
                    ),
                    inhibitory_mean_fan_out=mean_for(
                        outgoing,
                        inhibitory,
                    ),
                    excitatory_mean_fan_out=mean_for(
                        outgoing,
                        excitatory,
                    ),
                    top_inhibitory_neuron=top,
                    top_inhibitory_fan_in=top_fan_in,
                    top_inhibitory_fan_out=top_fan_out,
                )
            )
        return tuple(summaries)

    def predict_next(self, current_frame: Tensor) -> Tensor:
        delta = self.forward(current_frame).predicted_delta
        return (current_frame + delta).clamp(0.0, 1.0)


def evaluation_metrics(
    model: DeepMovingDotPredictor,
    *,
    seed: int = 10_003,
    examples: int = 512,
) -> tuple[float, float, float]:
    generator = torch.Generator().manual_seed(seed)
    squared_error = 0.0
    persistence_error = 0.0
    correct_positions = 0
    for _ in range(examples):
        previous, current, next_frame = sample_transition(
            generator,
            model.grid_size,
        )
        record = model.record_from_pair(previous, current)
        target_delta = next_frame - current
        squared_error += (target_delta - record.predicted_delta).square().mean().item()
        persistence_error += target_delta.square().mean().item()
        prediction = current + record.predicted_delta
        correct_positions += int(
            prediction.flatten().argmax() == next_frame.flatten().argmax()
        )
    return (
        squared_error / examples,
        persistence_error / examples,
        correct_positions / examples,
    )


def evaluation_active_edge_fractions(
    model: DeepMovingDotPredictor,
    *,
    seed: int = 10_003,
    examples: int = 512,
) -> tuple[float, ...]:
    generator = torch.Generator().manual_seed(seed)
    active = [0 for _ in model.layers]
    possible = [0 for _ in model.layers]
    for _ in range(examples):
        previous, current, _ = sample_transition(
            generator,
            model.grid_size,
        )
        record = model.record_from_pair(previous, current)
        for index, edge_active in enumerate(record.edge_active):
            active[index] += int(edge_active.sum().item())
            possible[index] += edge_active.numel()
    return tuple(
        count / total if total else 0.0 for count, total in zip(active, possible)
    )


def rollout_position_accuracy(
    model: DeepMovingDotPredictor,
    *,
    seed: int = 20_003,
    rollouts: int = 64,
    horizon: int = 8,
) -> float:
    generator = torch.Generator().manual_seed(seed)
    correct = 0
    for _ in range(rollouts):
        previous_state = random_state(generator, model.grid_size)
        current_state = advance(previous_state, model.grid_size)
        previous = frame_from_state(previous_state, model.grid_size)
        current = frame_from_state(current_state, model.grid_size)
        model.prime_state(previous)
        for _ in range(horizon):
            current_state = advance(current_state, model.grid_size)
            actual = frame_from_state(current_state, model.grid_size)
            predicted = model.predict_next(current)
            correct += int(predicted.flatten().argmax() == actual.flatten().argmax())
            current = predicted
    return correct / (rollouts * horizon)


def run_online_experiment(
    *,
    seed: int = 11,
    observations: int = 10_000,
    hidden_size: int = 300,
    hidden_layer_count: int = 2,
    hidden_spatial_sides: tuple[int, ...] | None = None,
    inhibitory_fraction: float = 0.1,
    local_connectivity_fraction: float = 0.1,
    local_connectivity_sigma: float | None = None,
    local_connectivity_scope: str = "hidden",
    update_hidden: bool = True,
    pruning_interval: int | None = None,
    minimum_activity_rate: float = 0.001,
    minimum_weight: float = 1e-4,
    trajectory_frame_count: int = 10,
    normalize_hidden_active_fan_in: bool = True,
    lock_inhibitory_bias: bool = False,
    conductance_mode: bool = False,
    reversal_scale: float = 1.0,
    leak_conductance: float = 1.0,
) -> tuple[
    DeepMovingDotPredictor,
    list[tuple[int, float, float, int]],
]:
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    if hidden_spatial_sides is not None:
        hidden_layer_count = len(hidden_spatial_sides)
    model = DeepMovingDotPredictor(
        hidden_size=hidden_size,
        hidden_layer_count=hidden_layer_count,
        hidden_spatial_sides=hidden_spatial_sides,
        seed=seed,
        inhibitory_fraction=inhibitory_fraction,
        local_connectivity_fraction=local_connectivity_fraction,
        local_connectivity_sigma=local_connectivity_sigma,
        local_connectivity_scope=local_connectivity_scope,
        minimum_weight=minimum_weight,
        update_hidden=update_hidden,
        ais_activity_homeostasis=True,
        lock_inhibitory_bias=lock_inhibitory_bias,
        conductance_mode=conductance_mode,
        reversal_scale=reversal_scale,
        leak_conductance=leak_conductance,
    )
    generator = torch.Generator().manual_seed(seed + 1)
    if normalize_hidden_active_fan_in:
        calibration_generator = torch.Generator().manual_seed(seed + 2)
        scene_count = max(1, ceil(256 / max(trajectory_frame_count - 1, 1)))
        calibration_scenes = [
            torch.stack(
                sample_trajectory(
                    calibration_generator,
                    model.grid_size,
                    trajectory_frame_count,
                ),
                dim=0,
            )
            for _ in range(scene_count)
        ]
        model.normalize_initial_active_fan_in(calibration_scenes)
    initial_mse, _, initial_accuracy = evaluation_metrics(model)
    history = [
        (
            0,
            initial_mse,
            initial_accuracy,
            model.present_connection_count(),
            model.total_pruned,
        )
    ]
    trajectory: list[Tensor] = []
    trajectory_offset = 0
    for observation in range(1, observations + 1):
        if trajectory_offset + 2 >= len(trajectory):
            trajectory = sample_trajectory(
                generator,
                model.grid_size,
                trajectory_frame_count,
            )
            trajectory_offset = 0
            model.prime_state(trajectory[0])
        current = trajectory[trajectory_offset + 1]
        next_frame = trajectory[trajectory_offset + 2]
        trajectory_offset += 1
        record = model.forward(current)
        model.correct(record, next_frame - current)
        if pruning_interval is not None and observation % pruning_interval == 0:
            model.prune_inactive(
                minimum_activity_rate=minimum_activity_rate,
                minimum_weight=minimum_weight,
            )
        if observation % 2_000 == 0:
            mse, _, accuracy = evaluation_metrics(model)
            history.append(
                (
                    observation,
                    mse,
                    accuracy,
                    model.present_connection_count(),
                    model.total_pruned,
                )
            )
    return model, history


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--observations", type=int, default=10_000)
    parser.add_argument("--hidden-size", type=int, default=300)
    parser.add_argument(
        "--hidden-spatial-sides",
        type=int,
        nargs="+",
        default=None,
        help="spatial side lengths for 2D Cartesian hidden layers (e.g. --hidden-spatial-sides 40)",
    )
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--inhibitory-fraction", type=float, default=0.06)
    parser.add_argument(
        "--local-connectivity",
        type=float,
        default=0.06,
        help="fraction of learned edges retained per source neuron",
    )
    parser.add_argument(
        "--local-connectivity-sigma",
        type=float,
        default=None,
        help="spatial spread of learned local edges on a normalized layer",
    )
    parser.add_argument(
        "--local-connectivity-scope",
        choices=["all", "hidden"],
        default="hidden",
    )
    parser.add_argument("--pruning-interval", type=int, default=1000)
    parser.add_argument("--no-pruning", action="store_true")
    parser.add_argument("--minimum-activity-rate", type=float, default=0.001)
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--freeze-hidden", action="store_true")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--lock-inhibitory-bias",
        action="store_true",
        help="keep inhibitory (GABA_A) dendritic biases fixed at zero",
    )
    parser.add_argument(
        "--conductance-mode",
        action="store_true",
        help="use Eq. 3.1 conductance-based somatic integration",
    )
    parser.add_argument(
        "--reversal-scale",
        type=float,
        default=1.0,
        help="excitatory (+scale) / inhibitory (-scale) reversal potential scale",
    )
    parser.add_argument(
        "--leak-conductance",
        type=float,
        default=1.0,
        help="somatic leak conductance g_L in conductance mode",
    )
    parser.add_argument(
        "--no-normalize-hidden-active-fan-in",
        action="store_true",
        help="disable sampled hidden active-fan-in initialization",
    )
    args = parser.parse_args()

    started = perf_counter()
    model, history = run_online_experiment(
        seed=args.seed,
        observations=args.observations,
        hidden_size=args.hidden_size,
        hidden_layer_count=args.hidden_layers,
        hidden_spatial_sides=(
            tuple(args.hidden_spatial_sides)
            if args.hidden_spatial_sides is not None
            else None
        ),
        inhibitory_fraction=args.inhibitory_fraction,
        local_connectivity_fraction=args.local_connectivity,
        local_connectivity_sigma=args.local_connectivity_sigma,
        local_connectivity_scope=args.local_connectivity_scope,
        update_hidden=not args.freeze_hidden,
        pruning_interval=(None if args.no_pruning else args.pruning_interval),
        minimum_activity_rate=args.minimum_activity_rate,
        minimum_weight=args.minimum_weight,
        normalize_hidden_active_fan_in=(not args.no_normalize_hidden_active_fan_in),
        lock_inhibitory_bias=args.lock_inhibitory_bias,
        conductance_mode=args.conductance_mode,
        reversal_scale=args.reversal_scale,
        leak_conductance=args.leak_conductance,
    )
    elapsed = perf_counter() - started
    mse, persistence_mse, accuracy = evaluation_metrics(model)
    rollout = rollout_position_accuracy(model)
    active_fractions = evaluation_active_edge_fractions(model)
    print(f"Hidden layers:         {model.hidden_layer_count}")
    print(f"Inhibitory fraction:   {model.inhibitory_fraction:.1%}")
    print(
        "Initial topology:      "
        + (
            "dense"
            if model.local_connectivity_fraction != 1
            else (
                f"{model.local_connectivity_fraction:.1%} Gaussian "
                f"(sigma={model.local_connectivity_sigma:.3f}, "
                f"scope={model.local_connectivity_scope})"
            )
        )
    )
    print(f"Hidden updates:        {model.update_hidden}")
    if model.initial_active_fan_in:
        print(
            "Initial active fan-in: "
            + ", ".join(f"{value:.2f}" for value in model.initial_active_fan_in)
        )
    print(f"Autograd used:         no")
    print(f"Final MSE:             {mse:.6f}")
    print(f"Persistence MSE:       {persistence_mse:.6f}")
    print(f"One-step position:     {accuracy:.1%}")
    print(f"8-step rollout:        {rollout:.1%}")
    print(f"Connections present:   {model.present_connection_count()}")
    print(f"Connections pruned:    {model.total_pruned}")
    print(f"Learned parameters:    {model.learned_parameter_count()}")
    print(f"PI training state:     {model.training_state_count()}")
    print(f"Training seconds:      {elapsed:.2f}")
    print(
        "Active edge fractions: "
        + ", ".join(f"{fraction:.1%}" for fraction in active_fractions)
    )
    for summary in model.neuron_class_connectivity():
        print(
            f"Hidden {summary.layer} connectivity: "
            f"I={summary.inhibitory_neurons} "
            f"(in={summary.inhibitory_mean_fan_in:.1f}, "
            f"out={summary.inhibitory_mean_fan_out:.1f}), "
            f"E={summary.excitatory_neurons} "
            f"(in={summary.excitatory_mean_fan_in:.1f}, "
            f"out={summary.excitatory_mean_fan_out:.1f}), "
            f"top I={summary.top_inhibitory_neuron} "
            f"(in={summary.top_inhibitory_fan_in}, "
            f"out={summary.top_inhibitory_fan_out})"
        )
    print("Progress every 2,000 observations:")
    for (
        observation,
        checkpoint_mse,
        checkpoint_accuracy,
        connections,
        pruned,
    ) in history:
        print(
            f"  {observation:>6}: MSE={checkpoint_mse:.6f}, "
            f"accuracy={checkpoint_accuracy:.1%}, "
            f"connections={connections}",
            f"pruned={pruned}",
        )


if __name__ == "__main__":
    main()
