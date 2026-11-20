"""Physically sparse connection layers for the local-learning experiments."""

from __future__ import annotations

import math
from collections.abc import Callable
from math import ceil

import torch
from torch import Tensor


class SparseConnectionLayer:
    """A flat edge list with a ReLU gate and bias on every connection."""

    has_feedback: bool = False

    def __init__(
        self,
        source_count: int,
        target_count: int,
        *,
        generator: torch.Generator,
        weight_low: float = 0.08,
        weight_high: float = 0.20,
        bias_low: float,
        bias_high: float,
        connectivity_ratio: float = 1.0,
    ) -> None:
        self.source_count = source_count
        self.target_count = target_count
        self.source_index = torch.arange(source_count).repeat(target_count)
        self.target_index = torch.arange(target_count).repeat_interleave(source_count)
        edge_count = source_count * target_count
        self.weight = weight_low + (weight_high - weight_low) * torch.rand(
            edge_count,
            generator=generator,
        )
        self.bias = bias_low + (bias_high - bias_low) * torch.rand(
            edge_count,
            generator=generator,
        )
        self.weight.requires_grad_(False)
        self.bias.requires_grad_(False)
        if connectivity_ratio < 1.0:
            keep = torch.rand(edge_count, generator=generator) < connectivity_ratio
            # Guarantee every target has at least one incoming connection
            has_edge = torch.zeros(target_count, dtype=torch.bool)
            has_edge.scatter_(0, self.target_index[keep], True)
            if not has_edge.all():
                orphaned = torch.nonzero(~has_edge).squeeze(-1)
                for tgt in orphaned:
                    tgt_mask = torch.nonzero(self.target_index == tgt).squeeze(-1)
                    if tgt_mask.numel() > 0:
                        chosen = tgt_mask[
                            torch.randint(
                                0, tgt_mask.numel(), (1,), generator=generator
                            )
                        ]
                        keep[chosen] = True
            self.filter_edges(keep)

    @property
    def edge_count(self) -> int:
        return self.source_index.numel()

    @property
    def possible_edge_count(self) -> int:
        return self.source_count * self.target_count

    def edge_contribution(self, source: Tensor) -> Tensor:
        """Return each edge's recorded nonnegative forward contribution."""
        pre_activation = source[self.source_index] * self.weight - self.bias
        return torch.relu(pre_activation)

    def forward(self, source: Tensor) -> tuple[Tensor, Tensor]:
        contribution = self.edge_contribution(source)
        active = contribution > 0
        target = torch.zeros(
            self.target_count,
            dtype=source.dtype,
            device=source.device,
        )
        target.scatter_add_(0, self.target_index, contribution)
        return target, active

    def filter_edges(self, keep: Tensor) -> None:
        self.source_index = self.source_index[keep]
        self.target_index = self.target_index[keep]
        self.weight = self.weight[keep]
        self.bias = self.bias[keep]

    def append_edges(
        self,
        source_index: Tensor,
        target_index: Tensor,
        weight: Tensor,
        bias: Tensor,
    ) -> None:
        self.source_index = torch.cat([self.source_index, source_index])
        self.target_index = torch.cat([self.target_index, target_index])
        self.weight = torch.cat([self.weight, weight])
        self.bias = torch.cat([self.bias, bias])

    def existing_pair_mask(self) -> Tensor:
        mask = torch.zeros(
            self.target_count,
            self.source_count,
            dtype=torch.bool,
            device=self.source_index.device,
        )
        mask[self.target_index, self.source_index] = True
        return mask

    def edge_sign(self, source_sign: Tensor | None = None) -> Tensor:
        """Return outgoing sign for each connection edge (+1 or -1)."""
        if source_sign is None:
            return self.weight.new_ones(self.edge_count)
        return source_sign[self.source_index]

    def calibrate_biases(
        self,
        sample_sources: Callable[[], Tensor] | Tensor,
        quantile: float,
    ) -> tuple[Tensor, Tensor]:
        """Set gate thresholds from unlabeled source-activation quantiles.

        Returns (source_samples, source_threshold).
        """
        source_samples = (
            sample_sources() if callable(sample_sources) else sample_sources
        )
        source_threshold = torch.quantile(source_samples, quantile, dim=0)
        self.bias.copy_(self.weight * source_threshold[self.source_index])
        return source_samples, source_threshold

    def normalize_active_fan_in(
        self,
        source_samples: Tensor,
        scale_fan_in: bool = True,
    ) -> tuple[Tensor, float]:
        """Normalize expected active fan-in across samples."""
        active_probability = (
            (source_samples[:, self.source_index] * self.weight > self.bias)
            .to(self.weight.dtype)
            .mean(dim=0)
        )
        target_active_fan_in = torch.zeros(
            self.target_count,
            dtype=self.weight.dtype,
            device=self.weight.device,
        )
        target_active_fan_in.scatter_add_(
            0,
            self.target_index,
            active_probability,
        )
        if scale_fan_in:
            target_scale = target_active_fan_in.clamp_min(1.0).reciprocal()
            edge_scale = target_scale[self.target_index]
            self.weight.mul_(edge_scale)
            self.bias.mul_(edge_scale)
        return target_active_fan_in, float(target_active_fan_in.mean().item())

    def normalize_inhibitory_balance(
        self,
        source_samples: Tensor,
        edge_sign: Tensor,
    ) -> float:
        """Scale inhibitory connections so mean inhibitory contribution equals excitatory."""
        if torch.all(edge_sign > 0):
            return 1.0
        contribution = torch.stack(
            [self.edge_contribution(source) for source in source_samples]
        )
        target_index = self.target_index.expand(contribution.shape[0], -1)
        excitatory = contribution.new_zeros(contribution.shape[0], self.target_count)
        excitatory.scatter_add_(1, target_index, contribution * (edge_sign > 0))
        excitatory_mean = excitatory.mean(dim=0)

        inhibitory = contribution.new_zeros(contribution.shape[0], self.target_count)
        inhibitory.scatter_add_(1, target_index, contribution * (edge_sign < 0))
        inhibitory_mean = inhibitory.mean(dim=0)

        target_scale = torch.where(
            inhibitory_mean > 1e-12,
            excitatory_mean / inhibitory_mean.clamp_min(1e-12),
            torch.ones_like(inhibitory_mean),
        )
        inhibitory_edge = edge_sign < 0
        edge_scale = target_scale[self.target_index[inhibitory_edge]]
        self.weight[inhibitory_edge] *= edge_scale
        self.bias[inhibitory_edge] *= edge_scale
        return float(target_scale.median().item())

    def to(self, device: torch.device | str) -> SparseConnectionLayer:
        """Move edge topology and learned state to one compute device."""
        self.source_index = self.source_index.to(device)
        self.target_index = self.target_index.to(device)
        self.weight = self.weight.to(device)
        self.bias = self.bias.to(device)
        return self


class OpponentFeedbackLayer(SparseConnectionLayer):
    """Layer with interleaved opponent ON/OFF columns and delayed feedback."""

    has_feedback: bool = True

    def __init__(
        self,
        sensory_source_count: int,
        column_count: int,
        *,
        generator: torch.Generator,
        weight_low: float = 0.08,
        weight_high: float = 0.20,
        bias_low: float = 0.005,
        bias_high: float = 0.02,
        channel_local: bool = False,
        local_connectivity_fraction: float | None = None,
        local_connectivity_scope: str = "hidden",
    ) -> None:
        self.sensory_source_count = sensory_source_count
        self.feedback_source_count = column_count
        self.column_count = column_count
        source_count = sensory_source_count + column_count
        target_count = 2 * column_count
        super().__init__(
            source_count,
            target_count,
            generator=generator,
            weight_low=weight_low,
            weight_high=weight_high,
            bias_low=bias_low,
            bias_high=bias_high,
        )
        weight_pairs = self.weight.view(column_count, 2, source_count)
        bias_pairs = self.bias.view(column_count, 2, source_count)
        weight_pairs[:, 1, :].copy_(weight_pairs[:, 0, :])
        bias_pairs[:, 1, :].copy_(bias_pairs[:, 0, :])
        col_target = self.target_index // 2
        col_source_sensory = self.source_index
        col_source_feedback = self.source_index - sensory_source_count
        if channel_local and sensory_source_count == column_count:
            sensory_keep = (self.source_index < sensory_source_count) & (
                col_source_sensory == col_target
            )
        else:
            sensory_keep = self.source_index < sensory_source_count
        feedback_keep = (self.source_index >= sensory_source_count) & (
            col_source_feedback == col_target
        )
        self.filter_edges(sensory_keep | feedback_keep)
        self.feedback_input_scale = torch.ones(column_count)
        self._initial_feedback_scale = 1.0
        self.previous_feedback = torch.zeros(column_count)

    def reset_state(self) -> None:
        self.previous_feedback = torch.zeros(
            self.column_count,
            device=self.weight.device,
        )

    def to(self, device: torch.device | str) -> OpponentFeedbackLayer:
        super().to(device)
        self.feedback_input_scale = self.feedback_input_scale.to(device)
        self.previous_feedback = self.previous_feedback.to(device)
        return self

    def edge_sign(self, source_sign: Tensor | None = None) -> Tensor:
        """Return intrinsic opponent edge signs:

        Sensory (i < sensory_source_count):
            +1 for ON (j = 2k)
            -1 for OFF (j = 2k + 1)
        Delayed feedback (i >= sensory_source_count):
            -1 for ON (j = 2k)
            +1 for OFF (j = 2k + 1)
        """
        is_feedback = self.source_index >= self.sensory_source_count
        is_off_target = (self.target_index % 2) == 1
        return torch.where(
            is_feedback == is_off_target,
            self.weight.new_ones(self.edge_count),
            -self.weight.new_ones(self.edge_count),
        )

    def forward(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """Compute opponent forward activation taking edge signs into account."""
        contribution = self.edge_contribution(source)
        active = contribution > 0
        edge_sign = self.edge_sign()
        integrated = torch.zeros(
            self.target_count,
            dtype=source.dtype,
            device=source.device,
        )
        integrated.scatter_add_(0, self.target_index, edge_sign * contribution)
        target = torch.relu(integrated)
        return target, active

    def uninhibited_sensory_drive(
        self,
        source: Tensor,
        contribution: Tensor | None = None,
        ais_threshold: Tensor | None = None,
        neuron_weight: Tensor | None = None,
    ) -> Tensor:
        """Return uninhibited sensory drive per column normalized by feedback_input_scale."""
        if contribution is None:
            contribution = self.edge_contribution(source)
        sensory_on_edge = (self.source_index < self.sensory_source_count) & (
            (self.target_index % 2) == 0
        )
        sensory_drive = torch.zeros(
            self.column_count,
            dtype=source.dtype,
            device=source.device,
        )
        sensory_drive.scatter_add_(
            0,
            self.target_index[sensory_on_edge] // 2,
            contribution[sensory_on_edge],
        )
        if ais_threshold is not None:
            on_threshold = ais_threshold[0::2]
            activated = torch.relu(sensory_drive - on_threshold)
        else:
            activated = torch.relu(sensory_drive)
        if neuron_weight is not None:
            activated = activated * neuron_weight[0::2]
        return activated / self.feedback_input_scale.to(activated.device).clamp_min(
            1e-12
        )

    def balance_feedback(self, source_samples: Tensor | None = None) -> float:
        """Align column feedback input scale to match sensory drive."""
        feedback_edge = self.source_index >= self.sensory_source_count
        if not torch.any(feedback_edge):
            return 1.0
        feedback_columns = self.source_index[feedback_edge] - self.sensory_source_count
        column_weight_sum = self.weight.new_zeros(self.column_count)
        column_weight_count = self.weight.new_zeros(self.column_count)
        column_weight_sum.scatter_add_(0, feedback_columns, self.weight[feedback_edge])
        column_weight_count.scatter_add_(
            0, feedback_columns, torch.ones_like(self.weight[feedback_edge])
        )
        mean_feedback_weight = column_weight_sum / column_weight_count.clamp_min(1.0)
        scale = torch.where(
            column_weight_count > 0,
            mean_feedback_weight.clamp_min(1e-12),
            torch.ones_like(mean_feedback_weight),
        )
        self.feedback_input_scale = scale.to(self.weight.device)
        self._initial_feedback_scale = float(scale.reciprocal().median().item())
        return self._initial_feedback_scale

    def calibrate_biases(
        self,
        sample_sources: Callable[[], Tensor] | Tensor,
        quantile: float,
    ) -> tuple[Tensor, Tensor]:
        """Calibrate sensory thresholds and feedback gain using the provided source sampler."""
        if not callable(sample_sources):
            source_samples = sample_sources
            sensory_samples = source_samples[:, : self.sensory_source_count]
            sensory_threshold = torch.quantile(sensory_samples, quantile, dim=0)
            sensory_edge = self.source_index < self.sensory_source_count
            self.bias[sensory_edge] = (
                self.weight[sensory_edge]
                * sensory_threshold[self.source_index[sensory_edge]]
            )
            feedback_edge = self.source_index >= self.sensory_source_count
            self.bias[feedback_edge] = 0.0
            self.balance_feedback(source_samples)
            feedback_threshold = torch.zeros(
                self.column_count,
                dtype=self.weight.dtype,
                device=self.weight.device,
            )
            source_threshold = torch.cat([sensory_threshold, feedback_threshold], dim=0)
            return source_samples, source_threshold

        sensory_edge = self.source_index < self.sensory_source_count
        feedback_edge = self.source_index >= self.sensory_source_count

        self.bias[feedback_edge] = float("inf")
        sensory_records = sample_sources()
        sensory_samples = sensory_records[:, : self.sensory_source_count]
        sensory_threshold = torch.quantile(sensory_samples, quantile, dim=0)
        self.bias[sensory_edge] = (
            self.weight[sensory_edge]
            * sensory_threshold[self.source_index[sensory_edge]]
        )
        self.bias[feedback_edge] = 0.0
        self.balance_feedback()

        feedback_records = sample_sources()
        feedback_samples = feedback_records[:, self.sensory_source_count :]
        feedback_threshold = torch.zeros(
            self.column_count,
            dtype=self.weight.dtype,
            device=self.weight.device,
        )
        source_samples = torch.cat([sensory_samples, feedback_samples], dim=1)
        source_threshold = torch.cat([sensory_threshold, feedback_threshold], dim=0)
        return source_samples, source_threshold

    def normalize_inhibitory_balance(
        self,
        source_samples: Tensor,
        edge_sign: Tensor,
    ) -> float:
        """For an opponent feedback layer, feedback scale is already balanced."""
        if self._initial_feedback_scale != 1.0:
            return self._initial_feedback_scale
        return self.balance_feedback(source_samples)


class TwoInputComparatorLayer(SparseConnectionLayer):
    """Opponent comparator contrasting a feedforward stream against a feedback prediction.

    Target pairs:
        Even index 2k (ON): +1 * input_a - 1 * input_b - bias
        Odd index 2k+1 (OFF): -1 * input_a + 1 * input_b - bias
    """

    has_feedback: bool = True

    def __init__(
        self,
        stream_size: int,
        *,
        generator: torch.Generator,
        weight_low: float = 0.08,
        weight_high: float = 0.20,
        bias_low: float = 0.005,
        bias_high: float = 0.02,
    ) -> None:
        self.stream_size = stream_size
        source_count = 2 * stream_size
        target_count = 2 * stream_size
        super().__init__(
            source_count,
            target_count,
            generator=generator,
            weight_low=weight_low,
            weight_high=weight_high,
            bias_low=bias_low,
            bias_high=bias_high,
        )
        weight_pairs = self.weight.view(stream_size, 2, source_count)
        bias_pairs = self.bias.view(stream_size, 2, source_count)
        weight_pairs[:, 1, :].copy_(weight_pairs[:, 0, :])
        bias_pairs[:, 1, :].copy_(bias_pairs[:, 0, :])

        col_target = self.target_index // 2
        col_source_a = self.source_index
        col_source_b = self.source_index - stream_size
        keep_a = (self.source_index < stream_size) & (col_source_a == col_target)
        keep_b = (self.source_index >= stream_size) & (col_source_b == col_target)
        self.filter_edges(keep_a | keep_b)

    def edge_sign(self, source_sign: Tensor | None = None) -> Tensor:
        is_stream_b = self.source_index >= self.stream_size
        is_off_target = (self.target_index % 2) == 1
        return torch.where(
            is_stream_b == is_off_target,
            self.weight.new_ones(self.edge_count),
            -self.weight.new_ones(self.edge_count),
        )

    def forward(self, stream_a: Tensor, stream_b: Tensor) -> tuple[Tensor, Tensor]:
        """Compute ON/OFF opponent discrepancy between stream_a and stream_b."""
        source = torch.cat([stream_a, stream_b])
        contribution = self.edge_contribution(source)
        edge_sign = self.edge_sign()
        integrated = torch.zeros(
            self.target_count,
            dtype=source.dtype,
            device=source.device,
        )
        integrated.scatter_add_(0, self.target_index, edge_sign * contribution)
        target = torch.relu(integrated)
        return target, contribution

    def calibrate_biases(
        self,
        sample_sources: Callable[[], tuple[Tensor, Tensor]],
        quantile: float,
    ) -> tuple[Tensor, Tensor]:
        """Calibrate comparator gate thresholds from unlabeled stream samples."""
        stream_a_samples, stream_b_samples = sample_sources()
        source_samples = torch.cat([stream_a_samples, stream_b_samples], dim=1)
        threshold = torch.quantile(source_samples, quantile, dim=0)
        self.bias.copy_(self.weight * threshold[self.source_index])
        return source_samples, threshold


def count_coordinates(count: int, channels: int = 1) -> Tensor:
    """Return normalized 2D Cartesian coordinates [N, 2] in [0, 1] for any neuron count."""
    spatial_count = ceil(count / channels)
    side = max(1, ceil(math.sqrt(spatial_count)))
    spatial_index = torch.arange(count) // channels
    y = spatial_index // side
    x = spatial_index % side
    return torch.stack(
        [
            (y.to(torch.float32) + 0.5) / side,
            (x.to(torch.float32) + 0.5) / side,
        ],
        dim=1,
    )


def build_spatial_mask(
    source_coords: Tensor,
    target_coords: Tensor,
    connectivity_ratio: float,
    sigma: float,
    generator: torch.Generator,
) -> Tensor:
    """Generate a 2D Gaussian retinotopic connection mask."""
    target_count = target_coords.shape[0]
    source_count = source_coords.shape[0]
    dist_sq = torch.cdist(target_coords, source_coords, p=2).square()
    prob = torch.exp(-dist_sq / (2.0 * sigma * sigma))
    k = max(1, min(ceil(connectivity_ratio * source_count), source_count))
    selected_indices = torch.multinomial(
        prob, k, replacement=False, generator=generator
    )
    target_idx = torch.arange(target_count).unsqueeze(1).expand(-1, k).flatten()
    source_idx = selected_indices.flatten()
    flat_edge_idx = target_idx * source_count + source_idx
    keep = torch.zeros(target_count * source_count, dtype=torch.bool)
    keep[flat_edge_idx] = True
    return keep


def apply_purkinje_basket_wta(
    activations: Tensor,
    neighbor_mask: Tensor | None,
) -> Tensor:
    """Apply basket-cell lateral inhibition within the given spatial neighbor mask."""
    if neighbor_mask is None or not torch.any(activations > 0):
        return activations
    n = activations.numel()
    nbr_vals = torch.where(
        neighbor_mask,
        activations.unsqueeze(0),
        torch.zeros_like(activations).unsqueeze(0),
    )
    nbr_max = nbr_vals.max(dim=1).values
    idx = torch.arange(n, device=activations.device)
    nbr_min_tie_idx = (
        torch.where(
            neighbor_mask & (activations.unsqueeze(0) == nbr_max.unsqueeze(1)),
            idx.unsqueeze(0),
            n,
        )
        .min(dim=1)
        .values
    )
    is_winner = (activations > 0) & (
        (activations > nbr_max) | ((activations == nbr_max) & (idx < nbr_min_tie_idx))
    )
    return torch.where(is_winner, activations, torch.zeros_like(activations))


def integrate_sparse_layer(
    layer: SparseConnectionLayer,
    source: Tensor,
    *,
    edge_sign: Tensor | None = None,
    source_sign: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return signed whole-neuron soma drive u_j and per-edge dendritic contribution q_ij."""
    contribution = layer.edge_contribution(source)
    sign = layer.edge_sign(source_sign) if edge_sign is None else edge_sign
    integrated = torch.zeros(
        layer.target_count,
        dtype=source.dtype,
        device=source.device,
    )
    integrated.scatter_add_(
        0,
        layer.target_index,
        sign * contribution,
    )
    return integrated, contribution


def forward_sparse_layer(
    layer: SparseConnectionLayer,
    source: Tensor,
    *,
    ais_threshold: Tensor | None = None,
    neuron_weight: Tensor | None = None,
    edge_sign: Tensor | None = None,
    source_sign: Tensor | None = None,
    wta_neighbor_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Forward pass y_j = a_j * ReLU(u_j - theta_j), returning (target, active, contribution)."""
    integrated, contribution = integrate_sparse_layer(
        layer,
        source,
        edge_sign=edge_sign,
        source_sign=source_sign,
    )
    if ais_threshold is not None:
        activated = torch.relu(integrated - ais_threshold)
    else:
        activated = torch.relu(integrated)
    target = activated if neuron_weight is None else neuron_weight * activated
    if wta_neighbor_mask is not None:
        target = apply_purkinje_basket_wta(target, wta_neighbor_mask)
    return target, contribution > 0, contribution
