"""Connection-owned proportional-integral correction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from experiments.common.sparse_connections import SparseConnectionLayer


def apply_soft_weight_update_(
    weight: Tensor,
    update: Tensor,
    *,
    minimum_weight: float,
    maximum_weight: float | None = None,
) -> None:
    """Apply an additive local update without making depression irreversible."""
    denominator = weight.clamp_min(max(minimum_weight, torch.finfo(weight.dtype).eps))
    depressed = weight * torch.exp((update / denominator).clamp(min=-20.0, max=0.0))
    updated = torch.where(update < 0, depressed, weight + update).clamp_min(
        minimum_weight
    )
    if maximum_weight is not None:
        updated = updated.clamp_max(maximum_weight)
    weight.copy_(updated)


class PICorrection:
    """Bounded PI correction with one integral trace per connection."""

    def __init__(
        self,
        connection_count: int,
        *,
        proportional_gain: float,
        integral_gain: float,
        integral_decay: float = 0.99,
        integral_limit: float = 20.0,
    ) -> None:
        if proportional_gain < 0 or integral_gain < 0:
            raise ValueError("PI gains must be nonnegative")
        if not 0 <= integral_decay <= 1:
            raise ValueError("Integral decay must be between zero and one")
        if integral_limit <= 0:
            raise ValueError("Integral limit must be positive")

        self.proportional_gain = proportional_gain
        self.integral_gain = integral_gain
        self.integral_decay = integral_decay
        self.integral_limit = integral_limit
        self.integral = torch.zeros(connection_count)

    def advance_cycle(self) -> None:
        """Apply passive decay to every connection once per learning cycle."""
        self.integral.mul_(self.integral_decay)

    def update(
        self,
        correction: Tensor,
        *,
        proportional_scale: Tensor | float = 1.0,
    ) -> Tensor:
        active = correction != 0
        accumulated = (self.integral + correction).clamp(
            min=-self.integral_limit,
            max=self.integral_limit,
        )
        self.integral = torch.where(active, accumulated, self.integral)
        pi_correction = (
            self.proportional_gain * proportional_scale * correction
            + self.integral_gain * self.integral
        )
        return torch.where(active, pi_correction, 0.0)

    def filter_connections(self, keep: Tensor) -> None:
        """Keep integral state aligned with physically retained edges."""
        self.integral = self.integral[keep]

    def append_connections(self, count: int) -> None:
        """Add zero-history state for newly created edges."""
        if count:
            self.integral = torch.cat([self.integral, self.integral.new_zeros(count)])

    def to(self, device: torch.device | str) -> PICorrection:
        self.integral = self.integral.to(device)
        return self


def update_correction_gains(
    layer: SparseConnectionLayer,
    controller: PICorrection,
    edge_correction: Tensor,
    *,
    neuron_dendritic_bias_gain: Tensor,
    neuron_dendritic_weight_gain: Tensor,
    bias_proportional_gain: float,
    weight_learning_rate: float,
    adaptation_rate: float,
    minimum_gain_ratio: float = 0.25,
    maximum_gain_ratio: float = 4.0,
    active_mask: Tensor | None = None,
) -> None:
    """Adapt neuron-owned dendritic proportional gains from correction persistence (README eq. 363-396)."""
    if adaptation_rate <= 0.0:
        return
    integral = controller.integral
    active = (edge_correction != 0) if active_mask is None else active_mask
    correction = torch.where(active, edge_correction, 0.0)
    history = torch.where(active, integral, 0.0)
    numerator = correction.new_zeros(layer.target_count)
    correction_energy = correction.new_zeros(layer.target_count)
    history_energy = correction.new_zeros(layer.target_count)
    numerator.scatter_add_(0, layer.target_index, correction * history)
    correction_energy.scatter_add_(0, layer.target_index, correction.square())
    history_energy.scatter_add_(0, layer.target_index, history.square())
    denominator = torch.sqrt(correction_energy * history_energy)
    eps = torch.finfo(denominator.dtype).eps
    persistence = torch.where(
        denominator > eps,
        numerator / denominator.clamp_min(eps),
        torch.zeros_like(numerator),
    )
    neuron_dendritic_bias_gain.add_(
        adaptation_rate * bias_proportional_gain * persistence
    ).clamp_(
        min=minimum_gain_ratio * bias_proportional_gain,
        max=maximum_gain_ratio * bias_proportional_gain,
    )
    neuron_dendritic_weight_gain.add_(
        adaptation_rate * weight_learning_rate * persistence
    ).clamp_(
        min=minimum_gain_ratio * weight_learning_rate,
        max=maximum_gain_ratio * weight_learning_rate,
    )


def update_bcm_activity(
    layer: SparseConnectionLayer,
    recorded_target: Tensor,
    *,
    recent_squared_activity: Tensor,
    sliding_activity_threshold: Tensor,
    neuron_bias_proportional_gain: Tensor,
    bias_proportional_gain: float,
    recent_activity_gain: float = 1e-3,
    sliding_threshold_gain: float = 2e-5,
    minimum_ais_gain_ratio: float = 0.25,
    maximum_ais_gain_ratio: float = 4.0,
    baseline_squared_activity: Tensor | None = None,
    regulate_threshold: bool = False,
    ais_threshold: Tensor | None = None,
    regulate_somatic_ais: bool = False,
    threshold_drift_gain: float = 0.1,
    upper_rel_clamp: float = 2.0,
) -> None:
    """Update fast and slow squared-activity EMAs and modulate per-neuron BCM homeostasis."""
    squared_output = recorded_target.square()
    recent_squared_activity.lerp_(squared_output, recent_activity_gain)
    sliding_activity_threshold.lerp_(squared_output, sliding_threshold_gain)
    if baseline_squared_activity is not None and torch.any(
        baseline_squared_activity > 0
    ):
        sliding_activity_threshold.clamp_(
            min=0.5 * baseline_squared_activity,
            max=2.0 * baseline_squared_activity,
        )

    activity_floor = (0.01 * sliding_activity_threshold.mean()).clamp_min(1e-6)
    activity_ratio = torch.sqrt(
        (recent_squared_activity + activity_floor)
        / (sliding_activity_threshold + activity_floor)
    )
    gain_correction = 1.0 - activity_ratio
    neuron_bias_proportional_gain.add_(
        sliding_threshold_gain * bias_proportional_gain * gain_correction
    ).clamp_(
        min=minimum_ais_gain_ratio * bias_proportional_gain,
        max=maximum_ais_gain_ratio * bias_proportional_gain,
    )
    if regulate_threshold:
        rms_fast = torch.sqrt(recent_squared_activity + 1e-12)
        rms_slow = torch.sqrt(sliding_activity_threshold + 1e-12)
        rel_err = (rms_fast - rms_slow) / rms_slow.clamp_min(1e-3)
        bias_drift = (
            threshold_drift_gain
            * bias_proportional_gain
            * rel_err.clamp(-1.0, upper_rel_clamp)
        )
        if (
            regulate_somatic_ais
            and ais_threshold is not None
            and torch.any(ais_threshold > 0)
        ):
            ais_threshold.add_(bias_drift).clamp_min_(0.0)
        else:
            layer.bias.add_(bias_drift[layer.target_index]).clamp_min_(0.0)


def calibrate_bcm_state(
    outputs: Tensor,
    *,
    recent_squared_activity: Tensor,
    sliding_activity_threshold: Tensor,
    baseline_squared_activity: Tensor | None = None,
    neuron_bias_proportional_gain: Tensor | None = None,
    bias_proportional_gain: float | None = None,
    min_floor_fraction: float = 0.25,
    use_active_mean: bool = False,
) -> None:
    """Initialize fast, slow, and baseline squared-activity EMAs from calibration outputs."""
    target_sq = outputs.square().mean(dim=0)
    if use_active_mean:
        pos_sq = target_sq[target_sq > 0]
        ref_sq = (
            pos_sq.mean().clamp_min(1e-4)
            if pos_sq.numel() > 0
            else torch.tensor(1e-4, dtype=outputs.dtype, device=outputs.device)
        )
    else:
        ref_sq = target_sq.mean().clamp_min(1e-6)
    target_sq = target_sq.clamp_min(min_floor_fraction * ref_sq)
    recent_squared_activity.copy_(target_sq)
    sliding_activity_threshold.copy_(target_sq)
    if baseline_squared_activity is not None:
        baseline_squared_activity.copy_(target_sq)
    if neuron_bias_proportional_gain is not None and bias_proportional_gain is not None:
        neuron_bias_proportional_gain.fill_(bias_proportional_gain)


def backout_sparse_layer(
    layer: SparseConnectionLayer,
    controller: PICorrection,
    source: Tensor,
    target_correction: Tensor,
    *,
    neuron_weight: Tensor | None = None,
    source_sign: Tensor | None = None,
    neuron_dendritic_bias_gain: Tensor,
    neuron_dendritic_weight_gain: Tensor | None = None,
    bias_proportional_gain: float,
    weight_learning_rate: float,
    minimum_weight: float,
    maximum_weight: float = 1.0,
    learning_rate_scale: float = 1.0,
    correction_gain_adaptation_rate: float = 0.0,
    minimum_gain_ratio: float = 0.25,
    maximum_gain_ratio: float = 4.0,
    eligibility_mode: str = "dendritic",
    normalization_mode: str = "target_nlms",
    advance_cycle: bool = False,
) -> Tensor:
    """Update sparse layer biases and weights locally and compute requested source corrections."""
    contribution = layer.edge_contribution(source)
    if eligibility_mode == "source":
        recorded_active = source[layer.source_index] > 0
    else:
        recorded_active = contribution > 0
    if not torch.any(recorded_active):
        return torch.zeros_like(source)

    if neuron_weight is not None:
        drive_correction = target_correction / neuron_weight.clamp_min(1e-12)
    else:
        drive_correction = target_correction

    if normalization_mode == "layer_density":
        conn_density = layer.edge_count / max(
            layer.source_count * layer.target_count, 1
        )
        src_energy = float(source.square().sum().item()) * conn_density
        norm_per_edge: Tensor | float = max(1.0, src_energy)
    else:
        active_src = source[layer.source_index] * recorded_active.to(source.dtype)
        tgt_energy = torch.zeros(
            layer.target_count, dtype=source.dtype, device=source.device
        )
        tgt_energy.scatter_add_(0, layer.target_index, active_src * active_src)
        norm_per_edge = tgt_energy[layer.target_index].clamp_min(1.0)

    edge_sign = layer.edge_sign(source_sign)
    assigned = edge_sign * drive_correction[layer.target_index] * recorded_active
    norm_assigned = assigned / norm_per_edge

    if neuron_dendritic_weight_gain is not None and correction_gain_adaptation_rate > 0:
        update_correction_gains(
            layer,
            controller,
            norm_assigned,
            neuron_dendritic_bias_gain=neuron_dendritic_bias_gain,
            neuron_dendritic_weight_gain=neuron_dendritic_weight_gain,
            bias_proportional_gain=bias_proportional_gain,
            weight_learning_rate=weight_learning_rate,
            adaptation_rate=correction_gain_adaptation_rate,
            minimum_gain_ratio=minimum_gain_ratio,
            maximum_gain_ratio=maximum_gain_ratio,
            active_mask=recorded_active,
        )

    if bias_proportional_gain > 0:
        prop_scale = neuron_dendritic_bias_gain[layer.target_index] / max(
            bias_proportional_gain, 1e-12
        )
    else:
        prop_scale = 1.0
    deltas = controller.update(norm_assigned, proportional_scale=prop_scale)
    if advance_cycle:
        controller.advance_cycle()
    layer.bias.sub_(deltas).clamp_min_(0.0)

    if eligibility_mode == "source":
        final_active = recorded_active
    else:
        final_active = (layer.edge_contribution(source) > 0) & recorded_active

    if neuron_dendritic_weight_gain is not None:
        base_lr = neuron_dendritic_weight_gain[layer.target_index] * learning_rate_scale
    else:
        base_lr = weight_learning_rate * learning_rate_scale
    effective_lr = base_lr / norm_per_edge
    requested_weight_update = (
        effective_lr
        * edge_sign
        * drive_correction[layer.target_index]
        * source[layer.source_index]
        * final_active
    )
    bounded_weight_update = torch.where(
        (layer.weight >= maximum_weight) & (requested_weight_update > 0),
        torch.zeros_like(requested_weight_update),
        requested_weight_update,
    )
    apply_soft_weight_update_(
        layer.weight,
        bounded_weight_update,
        minimum_weight=minimum_weight,
        maximum_weight=maximum_weight,
    )

    source_correction_sum = torch.zeros_like(source)
    active_error_weight_sum = torch.zeros_like(source)
    has_error = (drive_correction[layer.target_index].abs() > 1e-6) & recorded_active
    source_correction_sum.scatter_add_(0, layer.source_index, assigned * layer.weight)
    active_error_weight_sum.scatter_add_(
        0,
        layer.source_index,
        layer.weight * has_error.to(source.dtype),
    )
    mean_w = max(float(layer.weight.mean().item()), 1e-6)
    return (source_correction_sum / (active_error_weight_sum + mean_w)) * (source > 0)
