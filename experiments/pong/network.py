"""2-layer plastic V1 over direct-subtracted velocity/acceleration + cerebellar MPC Pong controller.

Architectural mechanisms (no autograd):
1. Direct per-neuron subtractive predictive feedback on every input neuron
   (no artificial interleaved 2N residual neurons), plus pixel-local velocity
   streak and acceleration temporal differences.
2. Two plastic cortical V1 layers:
   - V1_1: Unshared 5x5 oriented-line microcolumns across 8-16 orientations
     reading [direct_inhibited_input, velocity_streak, acceleration], acting as
     spatiotemporal direction-selective motion detectors.
   - V1_2: Second cortical layer combining V1_1 orientations across local 2D
     neighborhoods to extrapolate next-frame predictions x_hat[t+1|t].
3. Cerebellar MPC controller (Lg -> Lp basket-cell WTA -> L_motor [Left, Right])
   driven by climbing-fiber motor error and PI bias controllers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from experiments.common.adaptive_correction import PICorrection
from experiments.common.sparse_connections import SparseConnectionLayer
from experiments.moving_dot.cerebellar_network import (
    apply_soft_weight_update_,
    build_spatial_mask,
    count_coordinates,
)


def build_v1_line_mask(
    grid_size: int,
    num_orientations: int,
    *,
    patch_radius: int = 2,
    line_half_width: float = 0.65,
) -> Tensor:
    """Build [v1_size, pixel_count] boolean masks shaped as 5x5 oriented lines.

    Each neuron at (cy, cx, ch) connects only to input pixels inside its local
    (2*patch_radius+1)x(2*patch_radius+1) window that lie within `line_half_width`
    perpendicular distance of the line at angle `pi * ch / num_orientations`.
    Weights are NOT shared across spatial centers.
    """
    pixel_count = grid_size * grid_size
    v1_size = pixel_count * num_orientations
    keep = torch.zeros(v1_size, pixel_count, dtype=torch.bool)

    ys = torch.arange(grid_size, dtype=torch.float32)
    xs = torch.arange(grid_size, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    flat_y = grid_y.flatten()
    flat_x = grid_x.flatten()

    for ch in range(num_orientations):
        theta = math.pi * ch / max(1, num_orientations)
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for center_idx in range(pixel_count):
            cy = float(center_idx // grid_size)
            cx = float(center_idx % grid_size)
            dy = flat_y - cy
            dx = flat_x - cx
            in_window = (dy.abs() <= patch_radius) & (dx.abs() <= patch_radius)
            # Perpendicular distance to line through (cy, cx) with direction (dx=cos, dy=sin)
            perp_dist = (-sin_t * dx + cos_t * dy).abs()
            line_mask = in_window & (perp_dist <= line_half_width)
            if not line_mask.any():
                line_mask[center_idx] = True
            v1_idx = center_idx * num_orientations + ch
            keep[v1_idx] = line_mask

    return keep.flatten()


@dataclass(frozen=True)
class PongForwardRecord:
    """Recorded activations for one discrete step of Pong control and t-1->t V1 prediction."""

    frame: Tensor
    predicted_input: Tensor
    inhibited_input_pos: Tensor
    signed_input_error: Tensor
    v1_1_source: Tensor
    v1_1_out: Tensor
    v1_2_state: Tensor
    prev_v1_1_source: Tensor
    prev_v1_1_out: Tensor
    prev_v1_2_state: Tensor
    granule_lg: Tensor
    purkinje_lp: Tensor
    motor_out: Tensor
    prev_motor: Tensor


class DirectFeedbackV1CerebellarPong:
    """2-layer plastic V1 (vel+acc oriented lines) + direct subtractive feedback + cerebellar MPC."""

    def __init__(
        self,
        *,
        grid_size: int = 16,
        v1_orientations: int = 8,
        v1_2_channels: int = 2,
        granule_side: int = 32,
        purkinje_side: int = 16,
        connectivity_ratio: float = 0.06,
        granule_connectivity: float = 0.06,
        locality_sigma: float = 0.35,
        inhibitory_fraction: float = 0.06,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 20.0,
        vel_trace_decay: float = 0.55,
        v1_2_state_decay: float = 0.65,
        action_deadzone: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.grid_size = grid_size
        self.pixel_count = grid_size * grid_size
        self.v1_orientations = v1_orientations
        self.v1_size = self.pixel_count * v1_orientations
        self.v1_1_source_size = (
            3 * self.pixel_count
        )  # [inhibited_pos, vel_trace, acc_pos]
        self.v1_2_channels = v1_2_channels
        self.v1_2_size = self.pixel_count * v1_2_channels
        self.granule_side = granule_side
        self.granule_size = granule_side * granule_side
        self.purkinje_side = purkinje_side
        self.purkinje_size = purkinje_side * purkinje_side
        self.motor_size = 2  # [0: Left arrow, 1: Right arrow]

        self.connectivity_ratio = connectivity_ratio
        self.granule_connectivity = granule_connectivity
        self.locality_sigma = locality_sigma
        self.inhibitory_fraction = inhibitory_fraction
        self.weight_learning_rate = weight_learning_rate
        self.bias_proportional_gain = bias_proportional_gain
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.vel_trace_decay = vel_trace_decay
        self.v1_2_state_decay = v1_2_state_decay
        self.action_deadzone = action_deadzone
        self.seed = seed
        self.device = torch.device("cpu")

        generator = torch.Generator().manual_seed(seed)

        # 1. V1_1: Unshared 5x5 oriented-line microcolumns over [inhibited_pos, vel_trace, acc_pos]
        self.v1 = SparseConnectionLayer(
            source_count=self.v1_1_source_size,
            target_count=self.v1_size,
            generator=generator,
            weight_low=0.10,
            weight_high=0.25,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=1.0,
        )
        base_line_mask = build_v1_line_mask(grid_size, v1_orientations).view(
            self.v1_size, self.pixel_count
        )
        self.single_stream_line_edge_count = int(base_line_mask.sum().item())
        self.v1.filter_edges(base_line_mask.repeat(1, 3).flatten())

        pix_coords = count_coordinates(self.pixel_count, 1)
        v1_coords = count_coordinates(self.v1_size, self.v1_orientations)
        v1_2_coords = count_coordinates(self.v1_2_size, self.v1_2_channels)
        gran_coords = count_coordinates(self.granule_size, 1)
        lp_coords = count_coordinates(self.purkinje_size, 1)

        # 2. V1_2: Second plastic cortical layer (local 2D integration over V1_1 orientations)
        self.v1_2 = SparseConnectionLayer(
            source_count=self.v1_size,
            target_count=self.v1_2_size,
            generator=generator,
            weight_low=0.08,
            weight_high=0.20,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=1.0,
        )
        m_v1_2 = build_spatial_mask(v1_coords, v1_2_coords, 0.04, 0.25, generator)
        self.v1_2.filter_edges(m_v1_2)

        # 3. V1_2 -> Input top-down 1-step prediction (directly subtracts/inhibits input neurons)
        self.v1_pred = SparseConnectionLayer(
            source_count=self.v1_2_size,
            target_count=self.pixel_count,
            generator=generator,
            weight_low=0.04,
            weight_high=0.12,
            bias_low=0.001,
            bias_high=0.005,
            connectivity_ratio=1.0,
        )
        m_pred = build_spatial_mask(v1_2_coords, pix_coords, 0.15, 0.30, generator)
        self.v1_pred.filter_edges(m_pred)

        # 4. Lg: Granule expansion receiving [v1_2_state, v1_1_out, inhibited_pos, prev_motor]
        self.lg_source_size = (
            self.v1_2_size + self.v1_size + self.pixel_count + self.motor_size
        )
        self.lg = SparseConnectionLayer(
            source_count=self.lg_source_size,
            target_count=self.granule_size,
            generator=generator,
            weight_low=0.08,
            weight_high=0.20,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=1.0,
        )
        if self.granule_connectivity < 1.0:
            m_lg_v2 = build_spatial_mask(
                v1_2_coords,
                gran_coords,
                max(self.granule_connectivity, 0.08),
                0.75,
                generator,
            ).view(self.granule_size, self.v1_2_size)
            m_lg_v1 = build_spatial_mask(
                v1_coords,
                gran_coords,
                max(self.granule_connectivity, 0.05),
                0.75,
                generator,
            ).view(self.granule_size, self.v1_size)
            m_lg_res = build_spatial_mask(
                pix_coords,
                gran_coords,
                max(self.granule_connectivity, 0.08),
                0.75,
                generator,
            ).view(self.granule_size, self.pixel_count)
            m_lg_mot = torch.ones(self.granule_size, self.motor_size, dtype=torch.bool)
            self.lg.filter_edges(
                torch.cat([m_lg_v2, m_lg_v1, m_lg_res, m_lg_mot], dim=1).flatten()
            )

        # 5. Lp: Purkinje 2D sheet (MPC controller) with broad parallel-fiber span + basket WTA
        self.lp = SparseConnectionLayer(
            source_count=self.granule_size,
            target_count=self.purkinje_size,
            generator=generator,
            weight_low=0.08,
            weight_high=0.20,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        lp_conn = max(self.connectivity_ratio, 0.12)
        if lp_conn < 1.0:
            m_lp = build_spatial_mask(gran_coords, lp_coords, lp_conn, 1.5, generator)
            self.lp.filter_edges(m_lp)

        # 6. L_motor: Purkinje -> Left / Right arrow controllers
        self.l_motor = SparseConnectionLayer(
            source_count=self.purkinje_size,
            target_count=self.motor_size,
            generator=generator,
            weight_low=0.05,
            weight_high=0.15,
            bias_low=0.001,
            bias_high=0.005,
            connectivity_ratio=1.0,
        )

        # Ordered layer registry: 0=v1_1, 1=v1_2, 2=v1_pred, 3=lg, 4=lp, 5=l_motor
        self.layers = [self.v1, self.v1_2, self.v1_pred, self.lg, self.lp, self.l_motor]

        # Fixed excitatory/inhibitory neuron signs for cortical & granule sheets
        type_gen = torch.Generator().manual_seed(seed + 1_000_003)

        def _signs(count: int) -> Tensor:
            inh = round(self.inhibitory_fraction * count)
            s = torch.ones(count)
            if inh > 0:
                idx = torch.randperm(count, generator=type_gen)[:inh]
                s[idx] = -1.0
            return s

        self.v1_output_sign = _signs(self.v1_size)
        self.v1_2_output_sign = _signs(self.v1_2_size)
        self.lg_output_sign = _signs(self.granule_size)
        self.lp_output_sign = _signs(self.purkinje_size)
        lg_src_sign = torch.cat(
            [
                self.v1_2_output_sign,
                self.v1_output_sign,
                torch.ones(self.pixel_count + self.motor_size),
            ]
        )
        self.layer_source_signs: list[Tensor | None] = [
            None,  # 0: v1_1 <- [inhibited_pos, vel_trace, acc_pos]
            self.v1_output_sign,  # 1: v1_2 <- v1_1
            self.v1_2_output_sign,  # 2: v1_pred <- v1_2
            lg_src_sign,  # 3: lg <- [v1_2_state, v1_1_out, inhibited_pos, prev_motor]
            self.lg_output_sign,  # 4: lp <- lg
            None,  # 5: l_motor <- lp (nonnegative motor readout)
        ]

        # Connectivity-matched basket-cell neighbor mask for Lp lateral WTA
        self.purkinje_basket_neighbor_mask: Tensor | None = None
        if self.connectivity_ratio < 1.0 and self.purkinje_size >= 4:
            lp_dist = torch.cdist(lp_coords, lp_coords, p=2)
            basket_radius = 0.5 * math.sqrt(self.connectivity_ratio)
            nbr_mask = (lp_dist > 0.0) & (lp_dist <= basket_radius)
            if nbr_mask.any():
                self.purkinje_basket_neighbor_mask = nbr_mask

        self.bias_controllers = [
            PICorrection(
                layer.edge_count,
                proportional_gain=bias_proportional_gain,
                integral_gain=bias_integral_gain,
                integral_decay=bias_integral_decay,
                integral_limit=bias_integral_limit,
            )
            for layer in self.layers
        ]
        self.recent_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.target_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.ais_threshold = [torch.zeros(layer.target_count) for layer in self.layers]

        self.prev_frame = torch.zeros(self.pixel_count)
        self.prev_vel = torch.zeros(self.pixel_count)
        self.vel_trace = torch.zeros(self.pixel_count)
        self.v1_1_source = torch.zeros(self.v1_1_source_size)
        self.v1_1_out = torch.zeros(self.v1_size)
        self.v1_2_state = torch.zeros(self.v1_2_size)
        self.prev_motor = torch.zeros(self.motor_size)
        self._has_prev_step = False

    def to(self, device: torch.device | str) -> DirectFeedbackV1CerebellarPong:
        dev = torch.device(device)
        self.device = dev
        for layer in self.layers:
            layer.to(dev)
        for ctrl in self.bias_controllers:
            ctrl.integral = ctrl.integral.to(dev)
        self.v1_output_sign = self.v1_output_sign.to(dev)
        self.v1_2_output_sign = self.v1_2_output_sign.to(dev)
        self.lg_output_sign = self.lg_output_sign.to(dev)
        self.lp_output_sign = self.lp_output_sign.to(dev)
        self.layer_source_signs = [
            s.to(dev) if s is not None else None for s in self.layer_source_signs
        ]
        if self.purkinje_basket_neighbor_mask is not None:
            self.purkinje_basket_neighbor_mask = self.purkinje_basket_neighbor_mask.to(
                dev
            )
        self.recent_squared_activity = [t.to(dev) for t in self.recent_squared_activity]
        self.target_squared_activity = [t.to(dev) for t in self.target_squared_activity]
        self.ais_threshold = [t.to(dev) for t in self.ais_threshold]
        self.prev_frame = self.prev_frame.to(dev)
        self.prev_vel = self.prev_vel.to(dev)
        self.vel_trace = self.vel_trace.to(dev)
        self.v1_1_source = self.v1_1_source.to(dev)
        self.v1_1_out = self.v1_1_out.to(dev)
        self.v1_2_state = self.v1_2_state.to(dev)
        self.prev_motor = self.prev_motor.to(dev)
        return self

    def reset_state(self) -> None:
        self.prev_frame = torch.zeros(self.pixel_count, device=self.device)
        self.prev_vel = torch.zeros(self.pixel_count, device=self.device)
        self.vel_trace = torch.zeros(self.pixel_count, device=self.device)
        self.v1_1_source = torch.zeros(self.v1_1_source_size, device=self.device)
        self.v1_1_out = torch.zeros(self.v1_size, device=self.device)
        self.v1_2_state = torch.zeros(self.v1_2_size, device=self.device)
        self.prev_motor = torch.zeros(self.motor_size, device=self.device)
        self._has_prev_step = False

    def _forward_sparse_layer(self, layer_index: int, source: Tensor) -> Tensor:
        layer = self.layers[layer_index]
        contribution = layer.edge_contribution(source)
        src_sign = self.layer_source_signs[layer_index]
        edge_sign = layer.edge_sign(src_sign)
        integrated = torch.zeros(
            layer.target_count, dtype=source.dtype, device=source.device
        )
        integrated.scatter_add_(0, layer.target_index, edge_sign * contribution)
        out = torch.relu(integrated - self.ais_threshold[layer_index])
        if layer_index == 4 and self.purkinje_basket_neighbor_mask is not None:
            out = self._apply_purkinje_basket_wta(out)
        return out

    def _apply_purkinje_basket_wta(self, activations: Tensor) -> Tensor:
        mask = self.purkinje_basket_neighbor_mask
        if mask is None:
            return activations
        n = activations.shape[0]
        nbr_vals = torch.where(
            mask,
            activations.unsqueeze(0).expand(n, n),
            torch.full_like(mask, -1.0, dtype=activations.dtype),
        )
        nbr_max = nbr_vals.max(dim=1).values
        idx = torch.arange(n, device=activations.device)
        tied = mask & (activations.unsqueeze(0).expand(n, n) == nbr_max.unsqueeze(1))
        tie_idx = torch.where(
            tied,
            idx.unsqueeze(0).expand(n, n),
            torch.full_like(mask, n, dtype=torch.long),
        )
        nbr_min_tie = tie_idx.min(dim=1).values
        is_peak = (activations > 0.0) & (
            (activations > nbr_max) | ((activations == nbr_max) & (idx < nbr_min_tie))
        )
        return torch.where(is_peak, activations, torch.zeros_like(activations))

    def select_action(self, motor_out: Tensor) -> int:
        """Convert [Left, Right] drives into paddle step {-1, 0, +1}."""
        left_drive = float(motor_out[0].item())
        right_drive = float(motor_out[1].item())
        if left_drive > right_drive + self.action_deadzone:
            return -1
        if right_drive > left_drive + self.action_deadzone:
            return 1
        return 0

    def forward(self, current_frame: Tensor) -> PongForwardRecord:
        """Execute 1 step: direct subtractive feedback -> V1_1(vel+acc) -> V1_2 -> cerebellar MPC."""
        frame_flat = current_frame.flatten().to(self.device)

        # Save t-1 cortical activations that generated x_hat[t|t-1]
        prev_v1_1_src = self.v1_1_source.clone()
        prev_v1_1_o = self.v1_1_out.clone()
        prev_v1_2_s = self.v1_2_state.clone()

        # 1. Direct per-neuron top-down prediction subtraction: e[t] = x[t] - x_hat[t|t-1]
        predicted_input = self._forward_sparse_layer(2, prev_v1_2_s).clamp(0.0, 1.5)
        signed_input_error = frame_flat - predicted_input
        inhibited_input_pos = torch.relu(signed_input_error)

        # 2. Direct temporal velocity & acceleration on the sensory pixels (0 extra 2N neurons)
        if self._has_prev_step:
            vel_pos = torch.relu(frame_flat - self.prev_frame)
            vel_trace = (self.vel_trace_decay * self.vel_trace + vel_pos).clamp(
                0.0, 2.0
            )
            acc_pos = torch.relu(vel_pos - self.prev_vel)
        else:
            vel_pos = torch.zeros_like(frame_flat)
            vel_trace = torch.zeros_like(frame_flat)
            acc_pos = torch.zeros_like(frame_flat)

        # 3. 2-layer plastic V1: V1_1 oriented microcolumns -> V1_2 local cortical state
        v1_1_source = torch.cat([inhibited_input_pos, vel_trace, acc_pos])
        v1_1_out = self._forward_sparse_layer(0, v1_1_source)
        v1_2_driven = self._forward_sparse_layer(1, v1_1_out)
        v1_2_state = (self.v1_2_state_decay * prev_v1_2_s + v1_2_driven).clamp(0.0, 2.0)

        # 4. Cerebellar MPC motor controller: [V1_2, V1_1, residual, prev_motor] -> Lg -> Lp -> L_motor
        lg_source = torch.cat(
            [v1_2_state, v1_1_out, inhibited_input_pos, self.prev_motor]
        )
        granule_lg = self._forward_sparse_layer(3, lg_source)
        purkinje_lp = self._forward_sparse_layer(4, granule_lg)
        motor_out = self._forward_sparse_layer(5, purkinje_lp)

        prev_m = self.prev_motor.clone()
        self.prev_frame = frame_flat
        self.prev_vel = vel_pos
        self.vel_trace = vel_trace
        self.v1_1_source = v1_1_source
        self.v1_1_out = v1_1_out
        self.v1_2_state = v1_2_state
        self.prev_motor = motor_out.detach().clamp(0.0, 2.0)
        self._has_prev_step = True

        return PongForwardRecord(
            frame=frame_flat,
            predicted_input=predicted_input,
            inhibited_input_pos=inhibited_input_pos,
            signed_input_error=signed_input_error,
            v1_1_source=v1_1_source,
            v1_1_out=v1_1_out,
            v1_2_state=v1_2_state,
            prev_v1_1_source=prev_v1_1_src,
            prev_v1_1_out=prev_v1_1_o,
            prev_v1_2_state=prev_v1_2_s,
            granule_lg=granule_lg,
            purkinje_lp=purkinje_lp,
            motor_out=motor_out,
            prev_motor=prev_m,
        )

    def _update_ema_homeostasis(
        self,
        layer_index: int,
        outputs: Tensor,
        *,
        regulate_bias: bool = True,
    ) -> None:
        sq = outputs * outputs
        gain = 0.01 if layer_index == 4 else 1e-3
        self.recent_squared_activity[layer_index].mul_(1.0 - gain).add_(sq * gain)
        self.target_squared_activity[layer_index].mul_(1.0 - 2e-5).add_(sq * 2e-5)
        if not regulate_bias:
            return
        layer = self.layers[layer_index]
        fast_rms = self.recent_squared_activity[layer_index].sqrt()
        slow_rms = self.target_squared_activity[layer_index].sqrt().clamp_min(1e-3)
        upper = 1.0 if layer_index in (3, 4) else 2.0
        rel_err = ((fast_rms - slow_rms) / slow_rms).clamp(-1.0, upper)
        drift = 0.1 * self.bias_proportional_gain * rel_err
        if layer_index in (1, 3) and torch.any(self.ais_threshold[layer_index] > 0):
            self.ais_threshold[layer_index].add_(drift).clamp_min_(0.0)
        else:
            layer.bias.add_(drift[layer.target_index]).clamp_min_(0.0)

    def _backout_layer(
        self,
        layer_index: int,
        source: Tensor,
        target: Tensor,
        target_error: Tensor,
        *,
        learning_rate_scale: float = 1.0,
    ) -> Tensor:
        layer = self.layers[layer_index]
        controller = self.bias_controllers[layer_index]
        src_active = source[layer.source_index] > 0
        if not torch.any(src_active):
            return torch.zeros_like(source)

        conn_density = layer.edge_count / max(
            layer.source_count * layer.target_count, 1
        )
        src_energy = float(source.square().sum().item()) * conn_density
        norm_factor = max(1.0, src_energy)

        src_sign = self.layer_source_signs[layer_index]
        edge_sign = layer.edge_sign(src_sign)
        assigned = edge_sign * target_error[layer.target_index] * src_active

        if layer_index not in (2, 5):
            deltas = controller.update(assigned / norm_factor)
            controller.advance_cycle()
            layer.bias.sub_(deltas).clamp_min_(0.0)

        effective_lr = (self.weight_learning_rate * learning_rate_scale) / norm_factor
        weight_update = effective_lr * assigned * source[layer.source_index]
        apply_soft_weight_update_(
            layer.weight,
            weight_update,
            minimum_weight=self.minimum_weight,
            maximum_weight=self.maximum_weight,
        )

        source_correction_sum = torch.zeros_like(source)
        active_error_weight_sum = torch.zeros_like(source)
        has_error = (target_error[layer.target_index].abs() > 1e-6) & src_active
        source_correction_sum.scatter_add_(
            0, layer.source_index, assigned * layer.weight
        )
        active_error_weight_sum.scatter_add_(
            0,
            layer.source_index,
            layer.weight * has_error.to(source.dtype),
        )
        mean_w = max(float(layer.weight.mean().item()), 1e-6)
        return (source_correction_sum / (active_error_weight_sum + mean_w)) * (
            source > 0
        )

    def correct(
        self,
        record: PongForwardRecord,
        lateral_error: float,
        *,
        ball_vy: int = 1,
    ) -> tuple[float, float]:
        """Update 2-layer plastic V1 prediction (t-1 -> t) and cerebellar MPC motor controller."""
        # 1. Cortical 2-layer V1 prediction update using exact t-1 activations -> frame[t]
        self._update_ema_homeostasis(0, record.v1_1_out, regulate_bias=False)
        self._update_ema_homeostasis(1, record.v1_2_state, regulate_bias=True)
        self._update_ema_homeostasis(2, record.predicted_input, regulate_bias=False)

        if torch.any(record.prev_v1_2_state > 0):
            delta_v1_2 = self._backout_layer(
                2,
                record.prev_v1_2_state,
                record.predicted_input,
                record.signed_input_error,
                learning_rate_scale=0.5,
            )
            delta_v1_1 = self._backout_layer(
                1,
                record.prev_v1_1_out,
                record.prev_v1_2_state,
                delta_v1_2,
                learning_rate_scale=0.5,
            )
            self._backout_layer(
                0,
                record.prev_v1_1_source,
                record.prev_v1_1_out,
                delta_v1_1,
                learning_rate_scale=0.25,
            )

        # 2. Cerebellar MPC climbing-fiber motor error -> L_motor -> Lp -> Lg
        self._update_ema_homeostasis(3, record.granule_lg, regulate_bias=True)
        self._update_ema_homeostasis(4, record.purkinje_lp, regulate_bias=True)
        self._update_ema_homeostasis(5, record.motor_out, regulate_bias=False)

        mag = min(1.0, max(0.35, abs(lateral_error) / 3.0))
        weight = 1.0 if ball_vy > 0 else 0.7
        if lateral_error < -0.5:
            net_target = -mag
        elif lateral_error > 0.5:
            net_target = mag
        else:
            net_target = 0.0

        net_pred = float((record.motor_out[1] - record.motor_out[0]).item())
        net_err = net_target - net_pred
        coact = torch.minimum(record.motor_out[0], record.motor_out[1])
        motor_error = (
            torch.stack([-net_err - 0.5 * coact, net_err - 0.5 * coact]) * weight
        )

        delta_lp = self._backout_layer(
            5,
            record.purkinje_lp,
            record.motor_out,
            motor_error,
            learning_rate_scale=2.0,
        )
        delta_lg = self._backout_layer(
            4,
            record.granule_lg,
            record.purkinje_lp,
            delta_lp,
            learning_rate_scale=1.5,
        )
        lg_source = torch.cat(
            [
                record.v1_2_state,
                record.v1_1_out,
                record.inhibited_input_pos,
                record.prev_motor,
            ]
        )
        self._backout_layer(
            3,
            lg_source,
            record.granule_lg,
            delta_lg,
            learning_rate_scale=1.0,
        )

        input_pred_mse = float(record.signed_input_error.square().mean().item())
        motor_mse = float(net_err * net_err)
        return input_pred_mse, motor_mse

    def calibrate(self, frames: list[Tensor]) -> None:
        """Open-loop trajectory calibration for 2-layer V1, Lg, Lp, and L_motor."""
        if not frames:
            raise ValueError("Calibration requires at least one frame")
        self.reset_state()
        sample_frames = torch.stack([f.flatten().to(self.device) for f in frames])

        # Build realistic [inhibited_pos, vel_trace, acc_pos] samples across sequential frames
        v1_src_list: list[Tensor] = []
        prev_f = sample_frames[0]
        prev_v = torch.zeros_like(prev_f)
        v_tr = torch.zeros_like(prev_f)
        for f in sample_frames:
            v_pos = torch.relu(f - prev_f)
            v_tr = (self.vel_trace_decay * v_tr + v_pos).clamp(0.0, 2.0)
            a_pos = torch.relu(v_pos - prev_v)
            v1_src_list.append(torch.cat([f, v_tr, a_pos]))
            prev_f = f
            prev_v = v_pos
        v1_sources = torch.stack(v1_src_list)

        # Calibrate V1_1 oriented microcolumns
        self.v1.bias.copy_(self.v1.weight * 0.05)
        self.v1.normalize_active_fan_in(v1_sources, scale_fan_in=True)
        v1_1_outs = torch.stack([self._forward_sparse_layer(0, s) for s in v1_sources])
        v1_1_sq = (v1_1_outs * v1_1_outs).mean(dim=0).clamp_min(1e-4)
        self.recent_squared_activity[0].copy_(v1_1_sq)
        self.target_squared_activity[0].copy_(v1_1_sq)

        # Calibrate V1_2 (~15-20% sparse 2nd cortical layer via 80th-pct AIS gate)
        self.v1_2.bias.copy_(self.v1_2.weight * 0.05)
        self.v1_2.normalize_active_fan_in(v1_1_outs, scale_fan_in=True)
        self.ais_threshold[1].zero_()
        v1_2_integs = torch.stack([self._forward_sparse_layer(1, s) for s in v1_1_outs])
        self.ais_threshold[1].copy_(
            torch.quantile(v1_2_integs, 0.75, dim=0).clamp_min(0.0)
        )
        v1_2_outs = torch.stack([self._forward_sparse_layer(1, s) for s in v1_1_outs])
        if float((v1_2_outs > 0).to(torch.float32).mean().item()) < 0.02:
            self.ais_threshold[1].mul_(0.5)
            v1_2_outs = torch.stack(
                [self._forward_sparse_layer(1, s) for s in v1_1_outs]
            )
        v1_2_sq = (v1_2_outs * v1_2_outs).mean(dim=0).clamp_min(1e-4)
        self.recent_squared_activity[1].copy_(v1_2_sq)
        self.target_squared_activity[1].copy_(v1_2_sq)

        # Quiet init for top-down prediction
        self.v1_pred.normalize_active_fan_in(v1_2_outs, scale_fan_in=True)
        self.v1_pred.weight.mul_(0.25)
        self.v1_pred.bias.zero_()

        # Calibrate Lg with coincidence gating and quiet motor-efference weights
        zero_mot = torch.zeros(
            sample_frames.shape[0], self.motor_size, device=self.device
        )
        lg_samples = torch.cat([v1_2_outs, v1_1_outs, sample_frames, zero_mot], dim=1)
        mot_start = self.v1_2_size + self.v1_size + self.pixel_count
        is_mot_edge = self.lg.source_index >= mot_start
        self.lg.bias.copy_(self.lg.weight * 0.05)
        self.lg.normalize_active_fan_in(lg_samples, scale_fan_in=True)
        self.lg.weight[is_mot_edge] *= 0.1
        self.lg.bias[is_mot_edge] *= 0.1
        self.ais_threshold[3].zero_()
        lg_integs = torch.stack([self._forward_sparse_layer(3, s) for s in lg_samples])
        self.ais_threshold[3].copy_(
            torch.quantile(lg_integs, 0.85, dim=0).clamp_min(0.0)
        )
        lg_outs = torch.stack([self._forward_sparse_layer(3, s) for s in lg_samples])
        if float((lg_outs > 0).to(torch.float32).mean().item()) < 0.02:
            self.ais_threshold[3].mul_(0.5)
            lg_outs = torch.stack(
                [self._forward_sparse_layer(3, s) for s in lg_samples]
            )
        lg_sq = (lg_outs * lg_outs).mean(dim=0).clamp_min(1e-4)
        self.recent_squared_activity[3].copy_(lg_sq)
        self.target_squared_activity[3].copy_(lg_sq)

        # Calibrate Lp + quiet L_motor
        self.lp.bias.copy_(self.lp.weight * 0.02)
        self.lp.normalize_active_fan_in(lg_outs, scale_fan_in=True)
        lp_outs = torch.stack([self._forward_sparse_layer(4, s) for s in lg_outs])
        lp_sq = (lp_outs * lp_outs).mean(dim=0).clamp_min(1e-4)
        self.recent_squared_activity[4].copy_(lp_sq)
        self.target_squared_activity[4].copy_(lp_sq)

        self.l_motor.normalize_active_fan_in(lp_outs, scale_fan_in=True)
        self.l_motor.weight.mul_(0.25)
        self.l_motor.bias.zero_()
        self.reset_state()

    def save(self, path: Path | str) -> Path:
        """Serialize configuration, trained synaptic weights, biases, and thresholds."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "config": {
                "grid_size": self.grid_size,
                "v1_orientations": self.v1_orientations,
                "v1_2_channels": self.v1_2_channels,
                "granule_side": self.granule_side,
                "purkinje_side": self.purkinje_side,
                "connectivity_ratio": self.connectivity_ratio,
                "granule_connectivity": self.granule_connectivity,
                "locality_sigma": self.locality_sigma,
                "inhibitory_fraction": self.inhibitory_fraction,
                "weight_learning_rate": self.weight_learning_rate,
                "bias_proportional_gain": self.bias_proportional_gain,
                "bias_integral_gain": self.bias_controllers[0].integral_gain,
                "bias_integral_decay": self.bias_controllers[0].integral_decay,
                "bias_integral_limit": self.bias_controllers[0].integral_limit,
                "minimum_weight": self.minimum_weight,
                "maximum_weight": self.maximum_weight,
                "vel_trace_decay": self.vel_trace_decay,
                "v1_2_state_decay": self.v1_2_state_decay,
                "action_deadzone": self.action_deadzone,
                "seed": self.seed,
            },
            "layers": [
                {
                    "source_index": layer.source_index.detach().cpu(),
                    "target_index": layer.target_index.detach().cpu(),
                    "weight": layer.weight.detach().cpu(),
                    "bias": layer.bias.detach().cpu(),
                }
                for layer in self.layers
            ],
            "controllers": [
                {"integral": c.integral.detach().cpu()} for c in self.bias_controllers
            ],
            "ais_threshold": [t.detach().cpu() for t in self.ais_threshold],
            "recent_squared_activity": [
                a.detach().cpu() for a in self.recent_squared_activity
            ],
            "target_squared_activity": [
                t.detach().cpu() for t in self.target_squared_activity
            ],
        }
        torch.save(data, save_path)
        return save_path

    @classmethod
    def load(
        cls, path: Path | str, device: torch.device | str = "cpu"
    ) -> DirectFeedbackV1CerebellarPong:
        """Instantiate and load a trained Pong controller from disk."""
        data = torch.load(path, map_location=device, weights_only=True)
        model = cls(**data["config"]).to(device)
        for layer, saved in zip(model.layers, data["layers"]):
            layer.source_index = saved["source_index"].to(device)
            layer.target_index = saved["target_index"].to(device)
            layer.weight = saved["weight"].to(device)
            layer.bias = saved["bias"].to(device)
        for ctrl, saved in zip(model.bias_controllers, data["controllers"]):
            ctrl.integral = saved["integral"].to(device)
        for idx, t in enumerate(data.get("ais_threshold", [])):
            if idx < len(model.ais_threshold):
                model.ais_threshold[idx] = t.to(device)
        for idx, a in enumerate(data.get("recent_squared_activity", [])):
            if idx < len(model.recent_squared_activity):
                model.recent_squared_activity[idx] = a.to(device)
        for idx, t in enumerate(data.get("target_squared_activity", [])):
            if idx < len(model.target_squared_activity):
                model.target_squared_activity[idx] = t.to(device)
        model.reset_state()
        return model
