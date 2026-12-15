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
    """Apply symmetric soft-bounded local weight updates (branchless, zero host-device sync)."""
    eps = torch.finfo(weight.dtype).eps
    floor = max(minimum_weight, eps)
    neg = update < 0
    pos = update > 0
    denom = weight.clamp_min(floor)
    depressed = (
        weight * torch.exp((update / denom).clamp(min=-20.0, max=0.0))
    ).clamp_min(minimum_weight)
    if maximum_weight is not None:
        headroom = (maximum_weight - weight).clamp_min(floor)
        potentiated = (
            maximum_weight
            - headroom * torch.exp((-update / headroom).clamp(min=-20.0, max=0.0))
        ).clamp(min=minimum_weight, max=maximum_weight)
    else:
        potentiated = (weight + update).clamp_min(minimum_weight)
    updated = torch.where(neg, depressed, torch.where(pos, potentiated, weight))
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
        integ = self.integral.view_as(correction)
        accumulated = (integ + correction).clamp(
            min=-self.integral_limit,
            max=self.integral_limit,
        )
        updated_integ = torch.where(active, accumulated, integ)
        self.integral = updated_integ.view(-1)
        pi_correction = (
            self.proportional_gain * proportional_scale * correction
            + self.integral_gain * updated_integ
        )
        return torch.where(active, pi_correction, 0.0).view(-1)

    def update_indexed(
        self,
        indices: Tensor,
        correction: Tensor,
        *,
        proportional_scale: Tensor | float = 1.0,
    ) -> Tensor:
        """Compact active-set PI update operating only on `indices` (bit-for-bit equivalent)."""
        if indices.numel() == 0:
            return correction.new_zeros(0)
        active = correction != 0
        integ = self.integral[indices]
        accumulated = (integ + correction).clamp(
            min=-self.integral_limit,
            max=self.integral_limit,
        )
        updated_integ = torch.where(active, accumulated, integ)
        self.integral[indices] = updated_integ
        pi_correction = (
            self.proportional_gain * proportional_scale * correction
            + self.integral_gain * updated_integ
        )
        return torch.where(active, pi_correction, 0.0)

    def filter_connections(self, keep: Tensor) -> None:
        """Keep integral state aligned with physically retained edges."""
        self.integral = self.integral[keep]

    def append_connections(self, count: int) -> None:
        """Add zero-history state for newly created edges."""
        if count:
            self.integral = torch.cat([self.integral, self.integral.new_zeros(count)])

    def consolidate(self, scale: float) -> None:
        """Shrink or reset uncommitted elastic correction traces after positive dopamine."""
        self.integral.mul_(scale)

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
    flat_corr = edge_correction.view(-1)
    integral = controller.integral
    active = (flat_corr != 0) if active_mask is None else active_mask.view(-1)
    correction = torch.where(active, flat_corr, 0.0)
    history = torch.where(active, integral, 0.0)
    numerator = layer.sum_by_target(correction * history)
    correction_energy = layer.sum_by_target(correction.square())
    history_energy = layer.sum_by_target(history.square())
    denominator = torch.sqrt(correction_energy * history_energy)
    persistence = torch.where(
        denominator > 1e-12,
        numerator / denominator.clamp_min(1e-12),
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
    if baseline_squared_activity is not None:
        has_base = baseline_squared_activity > 0
        clamped = sliding_activity_threshold.clamp(
            min=0.5 * baseline_squared_activity,
            max=2.0 * baseline_squared_activity,
        )
        sliding_activity_threshold.copy_(
            torch.where(has_base, clamped, sliding_activity_threshold)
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
        rms_fast = torch.sqrt(recent_squared_activity + 1e-6)
        rms_slow = torch.sqrt(sliding_activity_threshold + 1e-6)
        rel_err = (rms_fast - rms_slow) / rms_slow
        bias_drift = (
            threshold_drift_gain
            * bias_proportional_gain
            * rel_err.clamp(-1.0, upper_rel_clamp)
        )
        if regulate_somatic_ais and ais_threshold is not None:
            ais_threshold.add_(bias_drift).clamp_min_(0.0)
        else:
            layer.as_target_grid(layer.bias).add_(
                layer.broadcast_from_target(bias_drift)
            ).clamp_min_(0.0)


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


def _conductance_sensitivity(
    layer: SparseConnectionLayer,
    source: Tensor,
    edge_sign: Tensor,
    *,
    leak_conductance: float,
    resting_potential: float | Tensor,
    excitatory_reversal: float,
    inhibitory_reversal: float,
) -> Tensor:
    """Return per-edge driving-force sensitivity (E_i - u_j) / (g_L + sum_k g_{kj})."""
    from experiments.common.sparse_connections import integrate_sparse_layer

    u_j, g_ij = integrate_sparse_layer(
        layer,
        source,
        edge_sign=edge_sign,
        leak_conductance=leak_conductance,
        resting_potential=resting_potential,
        excitatory_reversal=excitatory_reversal,
        inhibitory_reversal=inhibitory_reversal,
    )
    g_sum = layer.sum_by_target(g_ij)
    reversal = torch.where(
        edge_sign > 0,
        source.new_full((), excitatory_reversal),
        source.new_full((), inhibitory_reversal),
    )
    u_at_edge = u_j[layer.target_index]
    denom_at_edge = (leak_conductance + g_sum[layer.target_index]).clamp_min(1e-12)
    return (reversal - u_at_edge) / denom_at_edge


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
    compute_source_correction: bool = True,
    leak_conductance: float = 1.0,
    resting_potential: float | Tensor = 0.0,
    excitatory_reversal: float = 2.0,
    inhibitory_reversal: float = -2.0,
    elastic_pullback_gain: float = 0.0,
) -> Tensor:
    """Update sparse layer biases (excitatory NMDA only) and weights locally and propagate credit."""
    if source.device.type != "cpu":
        return _backout_sparse_layer_static(
            layer,
            controller,
            source,
            target_correction,
            neuron_weight=neuron_weight,
            source_sign=source_sign,
            neuron_dendritic_bias_gain=neuron_dendritic_bias_gain,
            neuron_dendritic_weight_gain=neuron_dendritic_weight_gain,
            bias_proportional_gain=bias_proportional_gain,
            weight_learning_rate=weight_learning_rate,
            minimum_weight=minimum_weight,
            maximum_weight=maximum_weight,
            learning_rate_scale=learning_rate_scale,
            correction_gain_adaptation_rate=correction_gain_adaptation_rate,
            minimum_gain_ratio=minimum_gain_ratio,
            maximum_gain_ratio=maximum_gain_ratio,
            eligibility_mode=eligibility_mode,
            normalization_mode=normalization_mode,
            advance_cycle=advance_cycle,
            compute_source_correction=compute_source_correction,
            leak_conductance=leak_conductance,
            resting_potential=resting_potential,
            excitatory_reversal=excitatory_reversal,
            inhibitory_reversal=inhibitory_reversal,
            elastic_pullback_gain=elastic_pullback_gain,
        )
    g_ij = layer.edge_contribution(source)
    if eligibility_mode == "source":
        src_at_edges = source[layer.source_index]
        recorded_active = src_at_edges > 0
        if layer.valid_mask is not None:
            recorded_active = recorded_active & layer.valid_mask
    else:
        recorded_active = g_ij > 0
    active_idx = torch.nonzero(recorded_active, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        if advance_cycle:
            controller.advance_cycle()
        return torch.zeros_like(source)

    drive_correction = (
        target_correction / neuron_weight.clamp_min(1e-12)
        if neuron_weight is not None
        else target_correction
    )
    edge_sign = layer.edge_sign(source_sign)

    # Reuse g_ij (already computed above) to form u_j and g_sum without a second full edge pass.
    # For conductance integration only edges with g_ij > 0 contribute to g_sum and g_e_sum.
    g_pos_idx = (
        active_idx
        if eligibility_mode != "source"
        else torch.nonzero(g_ij > 0, as_tuple=False).squeeze(-1)
    )
    g_sum = source.new_zeros(layer.target_count)
    g_e_sum = source.new_zeros(layer.target_count)
    if g_pos_idx.numel() > 0:
        g_pos_val = g_ij[g_pos_idx]
        g_pos_tgt = layer.target_index[g_pos_idx]
        g_pos_rev = torch.where(
            edge_sign[g_pos_idx] > 0,
            source.new_full((), excitatory_reversal),
            source.new_full((), inhibitory_reversal),
        )
        g_sum.index_add_(0, g_pos_tgt, g_pos_val)
        g_e_sum.index_add_(0, g_pos_tgt, g_pos_val * g_pos_rev)
    denom_tgt = (leak_conductance + g_sum).clamp_min(1e-12)
    u_j = (leak_conductance * resting_potential + g_e_sum) / denom_tgt

    # Compact all subsequent plasticity math to the M active edges.
    src_idx_m = layer.source_index[active_idx]
    tgt_idx_m = layer.target_index[active_idx]
    src_m = source[src_idx_m]
    sign_m = edge_sign[active_idx]
    rev_m = torch.where(
        sign_m > 0,
        source.new_full((), excitatory_reversal),
        source.new_full((), inhibitory_reversal),
    )
    sig_m = (rev_m - u_j[tgt_idx_m]) / denom_tgt[tgt_idx_m]
    drive_m = drive_correction[tgt_idx_m]
    assigned_m = sig_m * drive_m

    if normalization_mode == "layer_density":
        conn_density = layer.edge_count / max(
            layer.source_count * layer.target_count, 1
        )
        src_energy = float(source.square().sum().item()) * conn_density
        norm_m: Tensor | float = max(1.0, src_energy)
    else:
        tgt_energy = source.new_zeros(layer.target_count)
        tgt_energy.index_add_(0, tgt_idx_m, src_m * src_m)
        tgt_energy.clamp_min_(1.0)
        norm_m = tgt_energy[tgt_idx_m]

    norm_assigned_m = assigned_m / norm_m

    if neuron_dendritic_weight_gain is not None and correction_gain_adaptation_rate > 0:
        norm_assigned_full = source.new_zeros(layer.weight.numel())
        norm_assigned_full[active_idx] = norm_assigned_m
        update_correction_gains(
            layer,
            controller,
            layer.as_target_grid(norm_assigned_full),
            neuron_dendritic_bias_gain=neuron_dendritic_bias_gain,
            neuron_dendritic_weight_gain=neuron_dendritic_weight_gain,
            bias_proportional_gain=bias_proportional_gain,
            weight_learning_rate=weight_learning_rate,
            adaptation_rate=correction_gain_adaptation_rate,
            minimum_gain_ratio=minimum_gain_ratio,
            maximum_gain_ratio=maximum_gain_ratio,
            active_mask=recorded_active,
        )

    if elastic_pullback_gain > 0.0:
        nonzero_m = norm_assigned_m != 0
        integ_m = controller.integral[active_idx]
        delta_m = torch.where(
            nonzero_m,
            norm_assigned_m + elastic_pullback_gain * integ_m,
            torch.zeros_like(norm_assigned_m),
        )
        controller.integral[active_idx] = torch.where(
            nonzero_m,
            (integ_m - delta_m).clamp(
                -controller.integral_limit, controller.integral_limit
            ),
            integ_m,
        )
    else:
        delta_m = norm_assigned_m

    exc_m = sign_m > 0
    if torch.any(exc_m):
        exc_pos = torch.nonzero(exc_m, as_tuple=False).squeeze(-1)
        exc_idx = active_idx[exc_pos]
        if elastic_pullback_gain > 0.0 or controller.integral_gain == 0.0:
            deltas_exc = (
                neuron_dendritic_bias_gain[tgt_idx_m[exc_pos]] * delta_m[exc_pos]
            )
        else:
            if bias_proportional_gain > 0:
                prop_scale_exc: Tensor | float = neuron_dendritic_bias_gain[
                    tgt_idx_m[exc_pos]
                ] / max(bias_proportional_gain, 1e-12)
            else:
                prop_scale_exc = 1.0
            deltas_exc = controller.update_indexed(
                exc_idx,
                norm_assigned_m[exc_pos],
                proportional_scale=prop_scale_exc,
            )
        layer.bias[exc_idx] = (layer.bias[exc_idx] - deltas_exc).clamp_min(0.0)
    if advance_cycle:
        controller.advance_cycle()

    w_m = layer.weight[active_idx]
    if neuron_dendritic_weight_gain is not None:
        base_lr_m: Tensor | float = (
            neuron_dendritic_weight_gain[tgt_idx_m] * learning_rate_scale
        )
    else:
        base_lr_m = weight_learning_rate * learning_rate_scale
    req_upd = base_lr_m * delta_m * src_m
    w_f = w_m.clone()
    bounded_upd = torch.where(
        (w_f >= maximum_weight) & (req_upd > 0),
        torch.zeros_like(req_upd),
        req_upd,
    )
    apply_soft_weight_update_(
        w_f,
        bounded_upd,
        minimum_weight=minimum_weight,
        maximum_weight=maximum_weight,
    )
    layer.weight[active_idx] = w_f

    if not compute_source_correction:
        return torch.zeros_like(source)

    # Compact source-credit scatter over ONLY the M active edges (using updated weights)
    # Option 1: strictly neuron-local true weighted average over all active outgoing edges (m_ij = 1).
    w_updated_m = layer.weight[active_idx]
    source_correction_sum = torch.zeros_like(source)
    active_weight_sum = torch.zeros_like(source)
    source_correction_sum.index_add_(0, src_idx_m, assigned_m * w_updated_m)
    active_weight_sum.index_add_(0, src_idx_m, w_updated_m)
    source_correction = source_correction_sum / active_weight_sum.clamp_min(1e-12)
    return source_correction * (source > 0).to(source.dtype)


def _backout_sparse_layer_static(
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
    compute_source_correction: bool = True,
    leak_conductance: float = 1.0,
    resting_potential: float | Tensor = 0.0,
    excitatory_reversal: float = 2.0,
    inhibitory_reversal: float = -2.0,
    elastic_pullback_gain: float = 0.0,
) -> Tensor:
    """Static-shape, branchless GPU/MPS path with zero host-device syncs."""
    src_at_edges = source[layer.source_index]
    g_ij = layer.edge_contribution(source)
    if eligibility_mode == "source":
        recorded_active = src_at_edges > 0
        if layer.valid_mask is not None:
            recorded_active = recorded_active & layer.valid_mask
    else:
        recorded_active = g_ij > 0

    drive_correction = (
        target_correction / neuron_weight.clamp_min(1e-12)
        if neuron_weight is not None
        else target_correction
    )
    edge_sign = layer.edge_sign(source_sign)
    reversal = torch.where(
        edge_sign > 0,
        source.new_full((), excitatory_reversal),
        source.new_full((), inhibitory_reversal),
    )
    g_sum = layer.sum_by_target(g_ij)
    g_e_sum = layer.sum_by_target(g_ij * reversal)
    denom_tgt = (leak_conductance + g_sum).clamp_min(1e-12)
    u_j = (leak_conductance * resting_potential + g_e_sum) / denom_tgt
    effective_edge_sign = (reversal - u_j[layer.target_index]) / denom_tgt[
        layer.target_index
    ]

    src_g = layer.as_target_grid(src_at_edges)
    act_g = layer.as_target_grid(recorded_active)
    sign_g = layer.as_target_grid(effective_edge_sign)
    drive_g = layer.broadcast_from_target(drive_correction)

    if normalization_mode == "layer_density":
        conn_density = layer.edge_count / max(
            layer.source_count * layer.target_count, 1
        )
        norm_g: Tensor | float = (source.square().sum() * conn_density).clamp_min(1.0)
    else:
        active_src = src_at_edges * recorded_active.to(source.dtype)
        tgt_energy = layer.sum_by_target(active_src * active_src).clamp_min(1.0)
        norm_g = layer.broadcast_from_target(tgt_energy)

    assigned_g = sign_g * drive_g * act_g
    norm_assigned_g = assigned_g / norm_g

    if neuron_dendritic_weight_gain is not None and correction_gain_adaptation_rate > 0:
        update_correction_gains(
            layer,
            controller,
            norm_assigned_g,
            neuron_dendritic_bias_gain=neuron_dendritic_bias_gain,
            neuron_dendritic_weight_gain=neuron_dendritic_weight_gain,
            bias_proportional_gain=bias_proportional_gain,
            weight_learning_rate=weight_learning_rate,
            adaptation_rate=correction_gain_adaptation_rate,
            minimum_gain_ratio=minimum_gain_ratio,
            maximum_gain_ratio=maximum_gain_ratio,
            active_mask=recorded_active,
        )

    if elastic_pullback_gain > 0.0:
        integ_g = controller.integral.view_as(norm_assigned_g)
        nonzero_g = norm_assigned_g != 0
        delta_g = torch.where(
            nonzero_g,
            norm_assigned_g + elastic_pullback_gain * integ_g,
            torch.zeros_like(norm_assigned_g),
        )
        updated_integ_g = torch.where(
            nonzero_g,
            (integ_g - delta_g).clamp(
                -controller.integral_limit, controller.integral_limit
            ),
            integ_g,
        )
        controller.integral = updated_integ_g.view(-1)
    else:
        delta_g = norm_assigned_g

    exc_mask = edge_sign > 0
    exc_mask_g = layer.as_target_grid(exc_mask)
    if elastic_pullback_gain > 0.0 or controller.integral_gain == 0.0:
        bias_gain_g = layer.broadcast_from_target(neuron_dendritic_bias_gain)
        deltas = (bias_gain_g * delta_g * exc_mask_g).view(-1)
    else:
        prop_scale_g: Tensor | float = (
            layer.broadcast_from_target(
                neuron_dendritic_bias_gain / max(bias_proportional_gain, 1e-12)
            )
            if bias_proportional_gain > 0
            else 1.0
        )
        deltas = (
            controller.update(
                norm_assigned_g * exc_mask_g, proportional_scale=prop_scale_g
            )
            * exc_mask
        )
    if advance_cycle:
        controller.advance_cycle()
    layer.bias.sub_(deltas).clamp_min_(0.0)
    layer.bias.masked_fill_(~exc_mask, 0.0)

    base_lr_g: Tensor | float = (
        layer.broadcast_from_target(neuron_dendritic_weight_gain * learning_rate_scale)
        if neuron_dendritic_weight_gain is not None
        else weight_learning_rate * learning_rate_scale
    )
    requested_weight_update = (base_lr_g * delta_g * src_g * act_g).view(-1)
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

    if not compute_source_correction:
        return torch.zeros_like(source)

    return _scatter_source_credit(layer, source, drive_g, act_g, assigned_g)


def _scatter_source_credit(
    layer: SparseConnectionLayer,
    source: Tensor,
    drive_g: Tensor,
    act_g: Tensor,
    assigned_g: Tensor,
) -> Tensor:
    """Propagate weighted target requests back to active source neurons without mutating weights."""
    source_correction_sum = torch.zeros_like(source)
    active_weight_sum = torch.zeros_like(source)
    active_f = act_g.view(-1).to(source.dtype)
    source_correction_sum.scatter_add_(
        0, layer.source_index, assigned_g.view(-1) * layer.weight
    )
    active_weight_sum.scatter_add_(0, layer.source_index, layer.weight * active_f)
    return (source_correction_sum / active_weight_sum.clamp_min(1e-12)) * (source > 0)


def backout_source_credit(
    layer: SparseConnectionLayer,
    source: Tensor,
    target_correction: Tensor,
    *,
    neuron_weight: Tensor | None = None,
    source_sign: Tensor | None = None,
    eligibility_mode: str = "dendritic",
    leak_conductance: float = 1.0,
    resting_potential: float | Tensor = 0.0,
    excitatory_reversal: float = 2.0,
    inhibitory_reversal: float = -2.0,
) -> Tensor:
    """Compute read-only source credit through `layer` without modifying weights, biases, or PI traces."""
    if eligibility_mode == "source":
        recorded_active = source[layer.source_index] > 0
        if layer.valid_mask is not None:
            recorded_active = recorded_active & layer.valid_mask
    else:
        recorded_active = layer.edge_contribution(source) > 0
    if not torch.any(recorded_active):
        return torch.zeros_like(source)

    drive_correction = (
        target_correction / neuron_weight.clamp_min(1e-12)
        if neuron_weight is not None
        else target_correction
    )
    effective_edge_sign = _conductance_sensitivity(
        layer,
        source,
        layer.edge_sign(source_sign),
        leak_conductance=leak_conductance,
        resting_potential=resting_potential,
        excitatory_reversal=excitatory_reversal,
        inhibitory_reversal=inhibitory_reversal,
    )
    act_g = layer.as_target_grid(recorded_active)
    sign_g = layer.as_target_grid(effective_edge_sign)
    drive_g = layer.broadcast_from_target(drive_correction)
    assigned_g = sign_g * drive_g * act_g
    return _scatter_source_credit(layer, source, drive_g, act_g, assigned_g)
