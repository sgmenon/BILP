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
        self.valid_mask: Tensor | None = None
        self._uniform_k: int | None = None
        self._cached_edge_len: int = -1
        self._cached_target_ptr: int = -1
        self._cached_unit_sign: Tensor | None = None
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
        else:
            self._refresh_topology_cache()

    def _refresh_topology_cache(self) -> None:
        t_count = self.target_count
        e_count = self.source_index.numel()
        self._cached_edge_len = e_count
        self._cached_target_ptr = self.target_index.data_ptr()
        self._cached_unit_sign = None
        if t_count > 0 and e_count > 0 and (e_count % t_count == 0):
            k = e_count // t_count
            expected_t = torch.arange(
                t_count,
                dtype=self.target_index.dtype,
                device=self.target_index.device,
            ).repeat_interleave(k)
            if torch.equal(self.target_index, expected_t):
                self._uniform_k = k
                return
        self._uniform_k = None

    @property
    def uniform_fan_in(self) -> int | None:
        """Return per-target fan-in K if edges form a contiguous [target_count, K] table, else None."""
        if (
            getattr(self, "_cached_edge_len", -1) != self.source_index.numel()
            or getattr(self, "_cached_target_ptr", -1) != self.target_index.data_ptr()
        ):
            self._refresh_topology_cache()
        return self._uniform_k

    def as_target_grid(self, edge_values: Tensor) -> Tensor:
        """Return zero-copy [target_count, K] view if uniform fan-in, else 1D [edge_count]."""
        k = self.uniform_fan_in
        return edge_values.view(self.target_count, k) if k is not None else edge_values

    def broadcast_from_target(self, target_values: Tensor) -> Tensor:
        """Return [target_count, 1] broadcast view if uniform fan-in, else gathered [edge_count]."""
        return (
            target_values.unsqueeze(1)
            if self.uniform_fan_in is not None
            else target_values[self.target_index]
        )

    def sum_by_target(self, edge_values: Tensor) -> Tensor:
        """Sum an edge-aligned tensor ([edge_count] or [target_count, K]) into [target_count]."""
        k = self.uniform_fan_in
        if k is not None:
            return edge_values.view(self.target_count, k).sum(dim=1)
        flat = edge_values.view(-1)
        out = flat.new_zeros(self.target_count)
        out.scatter_add_(0, self.target_index, flat)
        return out

    def mask_edges(self, keep: Tensor) -> None:
        """Prune connections in-place by zeroing valid_mask while preserving uniform [target_count, K] layout."""
        if self.valid_mask is None:
            self.valid_mask = keep.to(device=self.weight.device, dtype=torch.bool)
        else:
            self.valid_mask = self.valid_mask & keep.to(
                device=self.weight.device, dtype=torch.bool
            )
        self.weight = torch.where(self.valid_mask, self.weight, 0.0)

    @property
    def edge_count(self) -> int:
        if self.valid_mask is not None:
            return int(self.valid_mask.sum().item())
        return self.source_index.numel()

    @property
    def possible_edge_count(self) -> int:
        return self.source_count * self.target_count

    def edge_contribution(self, source: Tensor) -> Tensor:
        """Return each edge's recorded nonnegative forward contribution."""
        pre_activation = source[self.source_index] * self.weight - self.bias
        contrib = torch.relu(pre_activation)
        if self.valid_mask is not None:
            contrib = contrib * self.valid_mask
        return contrib

    def forward(self, source: Tensor) -> tuple[Tensor, Tensor]:
        contribution = self.edge_contribution(source)
        return self.sum_by_target(contribution), contribution > 0

    def filter_edges(self, keep: Tensor) -> None:
        self.source_index = self.source_index[keep]
        self.target_index = self.target_index[keep]
        self.weight = self.weight[keep]
        self.bias = self.bias[keep]
        if self.valid_mask is not None:
            self.valid_mask = self.valid_mask[keep]
        self._refresh_topology_cache()

    def pad_to_uniform_fan_in(self) -> None:
        """Pad non-uniform per-target fan-in to [target_count, max_k] using valid_mask."""
        if self.uniform_fan_in is not None or self.target_count == 0:
            return
        e_count = self.source_index.numel()
        if e_count == 0:
            return
        device = self.source_index.device
        counts = torch.bincount(self.target_index, minlength=self.target_count)
        max_k = int(counts.max().item())
        if max_k <= 0:
            return
        order = torch.argsort(self.target_index, stable=True)
        t_sorted = self.target_index[order]
        starts = torch.cumsum(counts, dim=0) - counts
        slot = torch.arange(e_count, device=device) - starts[t_sorted]

        padded_src = torch.zeros(
            self.target_count, max_k, dtype=self.source_index.dtype, device=device
        )
        padded_w = torch.zeros(
            self.target_count, max_k, dtype=self.weight.dtype, device=device
        )
        padded_b = torch.zeros(
            self.target_count, max_k, dtype=self.bias.dtype, device=device
        )
        padded_valid = torch.zeros(
            self.target_count, max_k, dtype=torch.bool, device=device
        )
        src_valid = (
            self.valid_mask[order]
            if self.valid_mask is not None
            else torch.ones(e_count, dtype=torch.bool, device=device)
        )
        padded_src[t_sorted, slot] = self.source_index[order]
        padded_w[t_sorted, slot] = self.weight[order]
        padded_b[t_sorted, slot] = self.bias[order]
        padded_valid[t_sorted, slot] = src_valid

        self.source_index = padded_src.flatten()
        self.target_index = torch.arange(
            self.target_count, dtype=self.target_index.dtype, device=device
        ).repeat_interleave(max_k)
        self.weight = padded_w.flatten()
        self.bias = padded_b.flatten()
        self.valid_mask = padded_valid.flatten()
        self._refresh_topology_cache()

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
        if self.valid_mask is not None:
            self.valid_mask = torch.cat(
                [
                    self.valid_mask,
                    torch.ones(
                        source_index.numel(),
                        dtype=torch.bool,
                        device=self.valid_mask.device,
                    ),
                ]
            )
        self._refresh_topology_cache()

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
            cached = getattr(self, "_cached_unit_sign", None)
            if (
                cached is None
                or cached.numel() != self.weight.numel()
                or cached.device != self.weight.device
                or cached.dtype != self.weight.dtype
            ):
                cached = self.weight.new_ones(self.weight.numel())
                self._cached_unit_sign = cached
            return cached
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
        active = source_samples[:, self.source_index] * self.weight > self.bias
        if self.valid_mask is not None:
            active = active & self.valid_mask
        active_probability = active.to(self.weight.dtype).mean(dim=0)
        target_active_fan_in = self.sum_by_target(active_probability)
        if scale_fan_in:
            target_scale = target_active_fan_in.clamp_min(1.0).reciprocal()
            edge_scale = self.broadcast_from_target(target_scale)
            self.as_target_grid(self.weight).mul_(edge_scale)
            self.as_target_grid(self.bias).mul_(edge_scale)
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
        if self.valid_mask is not None:
            self.valid_mask = self.valid_mask.to(device)
        self._refresh_topology_cache()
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
        cached = getattr(self, "_cached_intrinsic_sign", None)
        if (
            cached is None
            or cached.numel() != self.edge_count
            or cached.device != self.weight.device
            or cached.dtype != self.weight.dtype
        ):
            is_feedback = self.source_index >= self.sensory_source_count
            is_off_target = (self.target_index % 2) == 1
            cached = torch.where(
                is_feedback == is_off_target,
                self.weight.new_ones(self.edge_count),
                -self.weight.new_ones(self.edge_count),
            )
            self._cached_intrinsic_sign = cached
        return cached

    def forward(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """Compute opponent forward activation taking edge signs into account."""
        contribution = self.edge_contribution(source)
        integrated = self.sum_by_target(self.edge_sign() * contribution)
        return torch.relu(integrated), contribution > 0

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
        cached = getattr(self, "_cached_intrinsic_sign", None)
        if (
            cached is None
            or cached.numel() != self.edge_count
            or cached.device != self.weight.device
            or cached.dtype != self.weight.dtype
        ):
            is_stream_b = self.source_index >= self.stream_size
            is_off_target = (self.target_index % 2) == 1
            cached = torch.where(
                is_stream_b == is_off_target,
                self.weight.new_ones(self.edge_count),
                -self.weight.new_ones(self.edge_count),
            )
            self._cached_intrinsic_sign = cached
        return cached

    def forward(self, stream_a: Tensor, stream_b: Tensor) -> tuple[Tensor, Tensor]:
        """Compute ON/OFF opponent discrepancy between stream_a and stream_b."""
        source = torch.cat([stream_a, stream_b])
        contribution = self.edge_contribution(source)
        integrated = self.sum_by_target(self.edge_sign() * contribution)
        return torch.relu(integrated), contribution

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


def lateral_neighbor_mean(
    activations: Tensor,
    neighbor_mask: Tensor | None,
    *,
    column_size: int | None = None,
) -> Tensor:
    """Return mean neighbor activity excluding self over minicolumns or spatial masks."""
    if column_size is not None and column_size > 1:
        col = activations.view(-1, column_size)
        return (
            (col.sum(dim=1, keepdim=True) - col) / max(1, column_size - 1)
        ).reshape_as(activations)
    if neighbor_mask is None:
        return torch.zeros_like(activations)
    mask_f = neighbor_mask.to(dtype=activations.dtype)
    return (mask_f @ activations) / mask_f.sum(dim=1).clamp_min(1.0)


def apply_wta(
    activations: Tensor,
    neighbor_mask: Tensor | None,
    *,
    column_size: int | None = None,
    beta: float = 4.0,
) -> Tensor:
    """Apply smooth stellate/basket-cell lateral inhibition via local masked softmax scaling.

    Each active neuron j is scaled by its local softmax share within its competition
    neighborhood (either a fast O(N) minicolumn of size `column_size` or a spatial
    `neighbor_mask` including self). Isolated active neurons keep 100% of their drive;
    inactive neurons remain 0.
    """
    if column_size is not None and column_size > 1:
        col = activations.view(-1, column_size)
        active = col > 0
        logits = torch.where(active, beta * col, torch.full_like(col, -1e9))
        share = torch.softmax(logits, dim=1)
        return torch.where(active, col * share, torch.zeros_like(col)).reshape_as(
            activations
        )
    if neighbor_mask is None:
        return activations
    n = activations.numel()
    eye = torch.eye(n, dtype=torch.bool, device=activations.device)
    hood = neighbor_mask | eye
    active = activations > 0
    valid = hood & active.unsqueeze(0)
    logits = torch.where(
        valid,
        beta * activations.unsqueeze(0),
        torch.full((n, n), -1e9, dtype=activations.dtype, device=activations.device),
    )
    share = torch.softmax(logits, dim=1).diagonal()
    return torch.where(active, activations * share, torch.zeros_like(activations))


def integrate_sparse_layer(
    layer: SparseConnectionLayer,
    source: Tensor,
    *,
    edge_sign: Tensor | None = None,
    source_sign: Tensor | None = None,
    leak_conductance: float = 1.0,
    resting_potential: float | Tensor = 0.0,
    excitatory_reversal: float = 2.0,
    inhibitory_reversal: float = -2.0,
) -> tuple[Tensor, Tensor]:
    """Return Eq. 3.1 conductance-integrated soma potential u_j and edge conductance g_ij."""
    contribution = layer.edge_contribution(source)
    sign = layer.edge_sign(source_sign) if edge_sign is None else edge_sign
    reversal = torch.where(
        sign > 0,
        contribution.new_full((), excitatory_reversal),
        contribution.new_full((), inhibitory_reversal),
    )
    g_sum = layer.sum_by_target(contribution)
    g_e_sum = layer.sum_by_target(contribution * reversal)
    u = (leak_conductance * resting_potential + g_e_sum) / (
        leak_conductance + g_sum
    ).clamp_min(1e-12)
    return u, contribution


def forward_sparse_layer(
    layer: SparseConnectionLayer,
    source: Tensor,
    *,
    ais_threshold: Tensor | None = None,
    neuron_weight: Tensor | None = None,
    edge_sign: Tensor | None = None,
    source_sign: Tensor | None = None,
    wta_neighbor_mask: Tensor | None = None,
    wta_column_size: int | None = None,
    wta_beta: float = 4.0,
    lateral_gamma: float = 1.0,
    leak_conductance: float = 1.0,
    resting_potential: float | Tensor = 0.0,
    excitatory_reversal: float = 2.0,
    inhibitory_reversal: float = -2.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Forward pass y_j = a_j * ReLU(u_j - theta_j) with optional lateral GABA_A conductance."""
    integrated, contribution = integrate_sparse_layer(
        layer,
        source,
        edge_sign=edge_sign,
        source_sign=source_sign,
        leak_conductance=leak_conductance,
        resting_potential=resting_potential,
        excitatory_reversal=excitatory_reversal,
        inhibitory_reversal=inhibitory_reversal,
    )
    if ais_threshold is not None:
        activated = torch.relu(integrated - ais_threshold)
    else:
        activated = torch.relu(integrated)
    target = activated if neuron_weight is None else neuron_weight * activated
    if (
        wta_neighbor_mask is not None
        or (wta_column_size is not None and wta_column_size > 1)
    ) and lateral_gamma > 0.0:
        nbr_mean = lateral_neighbor_mean(
            target,
            wta_neighbor_mask,
            column_size=wta_column_size,
        )
        g_lat = lateral_gamma * nbr_mean
        g_sum = layer.sum_by_target(contribution)
        denom0 = (leak_conductance + g_sum).clamp_min(1e-12)
        u_lat = (integrated * denom0 + inhibitory_reversal * g_lat) / (
            denom0 + g_lat
        ).clamp_min(1e-12)
        act_lat = (
            torch.relu(u_lat - ais_threshold)
            if ais_threshold is not None
            else torch.relu(u_lat)
        )
        target = act_lat if neuron_weight is None else neuron_weight * act_lat
    return target, contribution > 0, contribution
