"""2-layer plastic V1 + V1_3 efference copy + proximal sensorimotor bridge L_sm + optional cerebellar MPC Pong controller.

Architectural mechanisms (no autograd):
1. Temporal-difference opponent front-end (L_0):
   - OpponentFeedbackLayer L_0 produces paired pixel-interleaved [ON, OFF]
     temporal-difference channels over sensory pixels, naturally suppressing
     static walls without hardcoded frame subtraction.
2. Cortical V1 pipeline:
   - V1_1: Unshared 5x5 oriented-line microcolumns across 8-16 orientations
     reading pixel-interleaved 2-channel [L0_on, L0_off].
   - V1_2: Pure local 2D cortical layer integrating V1_1 orientations (or global V22c).
   - V1_3: 1-to-1 sensorimotor correction layer ([V1_2[j], ZOH L_motor[t-1]])
     predicting paired ON/OFF next-frame residuals via v1_pred, trained by
     backward local plasticity replay against [ReLU(dx), ReLU(-dx)].
3. Proximally connected Sensorimotor Bridge (L_sm) & Motor Control:
   - `L_sm` is a 2D retinotopic sheet (or 1D horizontal ground strip) with proximal
     (broader than V1, non-dense) receptive fields over V1_3 and lateral WTA.
   - `use_cerebellum=False` (default): `L_sm` projects 100% inhibitorily (-1)
     directly onto tonic `L_motor [Left, Right]` (theta = -1.0).
   - `use_cerebellum=True`: `L_sm` projects excitatorily (94% E / 6% I in 2D;
     paired +1/-1 in 1D) into Cerebellar Granule (Lg) -> GABAergic Purkinje
     (Lp with 2D basket WTA) -> tonic DCN `L_motor [Left, Right]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from experiments.common.adaptive_correction import (
    PICorrection,
    backout_sparse_layer,
    calibrate_bcm_state,
    update_bcm_activity,
)
from experiments.common.sparse_connections import (
    OpponentFeedbackLayer,
    SparseConnectionLayer,
    build_spatial_mask,
    count_coordinates,
    forward_sparse_layer,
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


def build_v1_random_patch_mask(
    grid_size: int,
    num_orientations: int,
    base_line_mask: Tensor,
    generator: torch.Generator,
    *,
    patch_radius: int = 2,
) -> Tensor:
    """Build [v1_size, pixel_count] random local 5x5 masks matched in fan-in to `base_line_mask`."""
    pixel_count = grid_size * grid_size
    v1_size = pixel_count * num_orientations
    base_mat = base_line_mask.view(v1_size, pixel_count)
    keep = torch.zeros(v1_size, pixel_count, dtype=torch.bool)

    ys = torch.arange(grid_size, dtype=torch.float32)
    xs = torch.arange(grid_size, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    flat_y = grid_y.flatten()
    flat_x = grid_x.flatten()

    for center_idx in range(pixel_count):
        cy = float(center_idx // grid_size)
        cx = float(center_idx % grid_size)
        candidates = torch.nonzero(
            ((flat_y - cy).abs() <= patch_radius)
            & ((flat_x - cx).abs() <= patch_radius),
            as_tuple=False,
        ).squeeze(1)
        for ch in range(num_orientations):
            v1_idx = center_idx * num_orientations + ch
            k = min(int(base_mat[v1_idx].sum().item()), int(candidates.numel()))
            perm = torch.randperm(int(candidates.numel()), generator=generator)[:k]
            keep[v1_idx, candidates[perm]] = True

    return keep.flatten()


@dataclass(frozen=True)
class PongForwardRecord:
    """Recorded activations for one discrete step of Pong control and t-1->t V1 prediction."""

    frame: Tensor
    prev_frame: Tensor
    has_prev_step: bool
    v1_pred_out: Tensor
    predicted_input: Tensor
    inhibited_input_pos: Tensor
    signed_input_error: Tensor
    signed_delta_error: Tensor
    v1_1_source: Tensor
    v1_1_out: Tensor
    v1_2_state: Tensor
    v1_3_source: Tensor
    v1_3_state: Tensor
    prev_v1_1_source: Tensor
    prev_v1_1_out: Tensor
    prev_v1_2_state: Tensor
    prev_v1_3_source: Tensor
    prev_v1_3_state: Tensor
    predicted_v1_3: Tensor
    sm_source: Tensor
    sm_out: Tensor
    prev_lg_source: Tensor
    prev_granule_lg: Tensor
    prev_purkinje_lp: Tensor
    granule_lg: Tensor
    purkinje_lp: Tensor
    motor_out: Tensor
    prev_motor: Tensor
    value_out: Tensor
    prev_value_out: Tensor


class DirectFeedbackV1CerebellarPong:
    """2-layer plastic V1 + V1_3 + proximal sensorimotor bridge L_sm + optional cerebellum."""

    def __init__(
        self,
        *,
        grid_size: int = 16,
        v1_orientations: int = 8,
        v1_2_channels: int = 8,
        v1_2_size: int | None = None,
        v1_2_mode: str = "local",
        v1_mask_mode: str = "lines",
        feedback_mode: Literal["l0_only_2ch", "l0_and_err"] = "l0_only_2ch",
        sm_side: int = 16,
        sm_channels: int = 1,
        sm_connectivity: float = 0.08,
        sm_sigma: float = 0.16,
        sm_layout: Literal["2d", "1d"] = "2d",
        granule_side: int = 32,
        purkinje_side: int = 16,
        granule_size: int | None = None,
        purkinje_size: int | None = None,
        use_cerebellum: bool = False,
        connectivity_ratio: float = 0.06,
        granule_connectivity: float = 0.06,
        locality_sigma: float = 0.35,
        inhibitory_fraction: float = 0.06,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 0.0,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        elastic_pullback_motor: float = 0.15,
        elastic_pullback_vis: float = 0.0,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 1.0,
        action_deadzone: float = 0.02,
        recurrent_granule: bool = False,
        use_golgi: bool = False,
        golgi_side: int = 8,
        golgi_decay: float = 0.5,
        somatic_h_scale: float = 0.5,
        reversal_scale: float = 2.0,
        leak_conductance: float = 1.0,
        vis_err_ema_decay: float = 0.002,
        vis_da_min: float = -5.0,
        seed: int = 42,
    ) -> None:
        if reversal_scale <= 0.0:
            raise ValueError(f"reversal_scale must be positive: {reversal_scale}")
        if leak_conductance < 0.0:
            raise ValueError(
                f"leak_conductance must be nonnegative: {leak_conductance}"
            )
        if not (0.0 < vis_err_ema_decay <= 1.0):
            raise ValueError(
                f"vis_err_ema_decay must be in (0, 1]: {vis_err_ema_decay}"
            )
        if vis_da_min > 0.0:
            raise ValueError(f"vis_da_min must be non-positive: {vis_da_min}")
        if elastic_pullback_motor < 0.0 or elastic_pullback_vis < 0.0:
            raise ValueError("elastic_pullback gains must be nonnegative")
        self.reversal_scale = float(reversal_scale)
        self.leak_conductance = float(leak_conductance)
        self.vis_err_ema_decay = float(vis_err_ema_decay)
        self.vis_da_min = float(vis_da_min)
        self.elastic_pullback_motor = float(elastic_pullback_motor)
        self.elastic_pullback_vis = float(elastic_pullback_vis)
        self.grid_size = grid_size
        self.pixel_count = grid_size * grid_size
        self.v1_orientations = v1_orientations
        self.v1_size = self.pixel_count * v1_orientations
        if feedback_mode not in ("l0_only_2ch", "l0_and_err"):
            raise ValueError(f"Unsupported feedback_mode: {feedback_mode}")
        self.feedback_mode = feedback_mode
        self.v1_1_channels = 6 if self.feedback_mode == "l0_and_err" else 2
        self.v1_1_source_size = self.v1_1_channels * self.pixel_count
        self.v1_2_channels = v1_2_channels
        if v1_mask_mode not in ("lines", "random"):
            raise ValueError(f"Unsupported v1_mask_mode: {v1_mask_mode}")
        self.v1_mask_mode = v1_mask_mode
        if v1_2_mode not in ("local", "global"):
            raise ValueError(f"Unsupported v1_2_mode: {v1_2_mode}")
        self.v1_2_mode = v1_2_mode
        default_v1_2 = (
            768 if self.v1_2_mode == "global" else self.pixel_count * v1_2_channels
        )
        self.v1_2_size = int(v1_2_size) if v1_2_size is not None else default_v1_2
        self.use_cerebellum = bool(use_cerebellum)
        if sm_layout not in ("2d", "1d"):
            raise ValueError(f"Unsupported sm_layout: {sm_layout}")
        self.sm_layout: Literal["2d", "1d"] = sm_layout
        self.sm_side = sm_side
        self.sm_channels = max(1, int(sm_channels))
        self.sm_connectivity = float(sm_connectivity)
        self.sm_sigma = float(sm_sigma)
        self.sm_size = (
            sm_side * self.sm_channels
            if self.sm_layout == "1d"
            else sm_side * sm_side * self.sm_channels
        )
        self.granule_side = granule_side
        self.purkinje_side = purkinje_side
        self.lg_interleaved_1d = (
            self.sm_layout == "1d"
            and self.sm_side == self.grid_size
            and self.v1_2_mode == "local"
            and self.v1_2_size == self.pixel_count * self.v1_2_channels
        )
        if granule_size is not None:
            self.granule_size = int(granule_size)
        elif self.lg_interleaved_1d:
            self.granule_size = self.pixel_count
        elif self.sm_layout == "1d":
            self.granule_size = 2 * self.sm_size
        else:
            self.granule_size = granule_side * granule_side
        if purkinje_size is not None:
            self.purkinje_size = int(purkinje_size)
        elif self.lg_interleaved_1d:
            self.purkinje_size = max(16, self.pixel_count // 4)
        elif self.sm_layout == "1d":
            self.purkinje_size = max(16, self.sm_size // 2)
        else:
            self.purkinje_size = purkinje_side * purkinje_side
        self.lg_spatial_size = (
            self.pixel_count * (self.v1_2_channels + self.sm_channels)
            if self.lg_interleaved_1d
            else self.sm_size
        )
        self.motor_size = 2  # [0: Left arrow, 1: Right arrow]

        self.connectivity_ratio = connectivity_ratio
        self.granule_connectivity = granule_connectivity
        self.locality_sigma = locality_sigma
        self.inhibitory_fraction = inhibitory_fraction
        self.weight_learning_rate = weight_learning_rate
        self.bias_proportional_gain = bias_proportional_gain
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.action_deadzone = action_deadzone
        self.recurrent_granule = recurrent_granule
        self.use_golgi = bool(use_golgi)
        self.golgi_side = max(1, int(golgi_side))
        self.golgi_decay = float(golgi_decay)
        self.golgi_size = (
            self.golgi_side * self.golgi_side
            if (self.use_cerebellum and self.use_golgi)
            else 0
        )
        self.somatic_h_scale = float(somatic_h_scale)
        self.seed = seed
        self.device = torch.device("cpu")

        generator = torch.Generator().manual_seed(seed)

        # 0. Temporal opponent-difference front-end L_0 -> paired pixel-interleaved [L0_on, L0_off]
        self.l0 = OpponentFeedbackLayer(
            sensory_source_count=self.pixel_count,
            column_count=self.pixel_count,
            generator=generator,
            channel_local=True,
        )
        self.l0.weight.fill_(1.0)
        self.l0.bias.zero_()
        self.l0.balance_feedback()

        # 1. V1_1: Unshared 5x5 oriented-line microcolumns over pixel-interleaved [L0_on, L0_off]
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
        if self.v1_mask_mode == "random":
            v1_base_mask = build_v1_random_patch_mask(
                grid_size, v1_orientations, base_line_mask.flatten(), generator
            ).view(self.v1_size, self.pixel_count)
        else:
            v1_base_mask = base_line_mask
        self.single_stream_line_edge_count = int(v1_base_mask.sum().item())
        # Interleave the 2 L0 channels [L0_on, L0_off] per pixel
        v1_interleaved_mask = (
            v1_base_mask.unsqueeze(-1)
            .expand(-1, -1, self.v1_1_channels)
            .reshape(self.v1_size, self.v1_1_source_size)
            .flatten()
        )
        self.v1.filter_edges(v1_interleaved_mask)
        self.v1.pad_to_uniform_fan_in()

        pix_pair_coords = count_coordinates(2 * self.pixel_count, 2)
        v1_coords = count_coordinates(self.v1_size, self.v1_orientations)
        v1_2_area_ch = max(1, self.v1_2_size // self.pixel_count)
        v1_2_coords = count_coordinates(self.v1_2_size, v1_2_area_ch)
        if self.sm_layout == "1d":
            sm_x_idx = torch.arange(self.sm_size) // self.sm_channels
            sm_x_coords = ((sm_x_idx.to(torch.float32) + 0.5) / self.sm_side).unsqueeze(
                1
            )
            sm_coords = torch.stack(
                [
                    torch.full(
                        (self.sm_size,),
                        (self.grid_size - 0.5) / max(1, self.grid_size),
                    ),
                    sm_x_coords[:, 0],
                ],
                dim=1,
            )
        else:
            sm_x_coords = None
            sm_coords = count_coordinates(self.sm_size, self.sm_channels)
        gran_coords = count_coordinates(self.granule_size, 1)
        lp_coords = count_coordinates(self.purkinje_size, 1)

        # 2. V1_2: Local 2D cortical or global V22c integration over V1_1
        if self.v1_2_mode == "global":
            self.v1_2 = SparseConnectionLayer(
                source_count=self.v1_size,
                target_count=self.v1_2_size,
                generator=generator,
                weight_low=0.08,
                weight_high=0.20,
                bias_low=0.005,
                bias_high=0.02,
                connectivity_ratio=0.05,
            )
        else:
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
            m_v1_2 = build_spatial_mask(v1_coords, v1_2_coords, 0.04, 0.08, generator)
            self.v1_2.filter_edges(m_v1_2)

        # 2b. V1_3: 1-to-1 sensorimotor correction layer ([V1_2[j], ZOH L_motor[t-1]] -> V1_3[j], K=3)
        self.v1_3_source_size = self.v1_2_size + self.motor_size
        v1_3_t = torch.arange(self.v1_2_size, dtype=torch.long).repeat_interleave(
            1 + self.motor_size
        )
        v1_3_s = torch.stack(
            [
                torch.arange(self.v1_2_size, dtype=torch.long),
                torch.full((self.v1_2_size,), self.v1_2_size, dtype=torch.long),
                torch.full((self.v1_2_size,), self.v1_2_size + 1, dtype=torch.long),
            ],
            dim=1,
        ).flatten()
        self.v1_3 = SparseConnectionLayer(
            source_count=self.v1_3_source_size,
            target_count=self.v1_2_size,
            generator=generator,
            weight_low=0.02,
            weight_high=0.05,
            bias_low=0.001,
            bias_high=0.005,
            connectivity_ratio=0.0,
        )
        self.v1_3.source_index = v1_3_s
        self.v1_3.target_index = v1_3_t
        self.v1_3.weight = torch.empty(v1_3_s.numel()).uniform_(
            0.02, 0.05, generator=generator
        )
        self.v1_3.bias = torch.empty(v1_3_s.numel()).uniform_(
            0.001, 0.005, generator=generator
        )
        self.v1_3._refresh_topology_cache()

        # 3. V1_3 -> Paired ON/OFF 1-step velocity residual prediction [Δx^+, Δx^-]
        self.v1_pred = SparseConnectionLayer(
            source_count=self.v1_2_size,
            target_count=2 * self.pixel_count,
            generator=generator,
            weight_low=0.05,
            weight_high=0.15,
            bias_low=0.001,
            bias_high=0.005,
            connectivity_ratio=1.0,
        )
        if self.v1_2_mode == "local":
            m_pred = build_spatial_mask(
                v1_2_coords, pix_pair_coords, 0.16, 0.14, generator
            )
            self.v1_pred.filter_edges(m_pred)

        # Fixed excitatory/inhibitory neuron signs helper
        type_gen = torch.Generator().manual_seed(seed + 1_000_003)

        def _signs(count: int, frac: float | None = None) -> Tensor:
            f = self.inhibitory_fraction if frac is None else frac
            inh = round(f * count)
            s = torch.ones(count)
            if inh > 0:
                idx = torch.randperm(count, generator=type_gen)[:inh]
                s[idx] = -1.0
            return s

        self.v1_output_sign = _signs(self.v1_size)
        self.v1_2_output_sign = _signs(self.v1_2_size)
        v1_2_src_sign = self.v1_output_sign
        v1_3_src_sign = torch.cat(
            [torch.ones(self.v1_2_size), torch.ones(self.motor_size)]
        )
        self.sm_source_size = self.v1_2_size
        self.lg_source_size = (
            self.lg_spatial_size
            + self.motor_size
            + (self.granule_size if self.recurrent_granule else 0)
            + self.golgi_size
        )

        # 4. Proximally connected Sensorimotor Bridge (L_sm) over V1_3 (both modes)
        self.l_sm = SparseConnectionLayer(
            source_count=self.sm_source_size,
            target_count=self.sm_size,
            generator=generator,
            weight_low=0.06,
            weight_high=0.18,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        v3_sigma = 10.0 if self.v1_2_mode == "global" else self.sm_sigma
        if self.sm_layout == "1d":
            if sm_x_coords is None:
                raise RuntimeError("1D L_sm layout requires x coordinates")
            v3_c, sm_c = v1_2_coords[:, 1:2], sm_x_coords
        else:
            v3_c, sm_c = v1_2_coords, sm_coords
        m_sm_v3 = build_spatial_mask(
            v3_c, sm_c, self.sm_connectivity, v3_sigma, generator
        ).view(self.sm_size, self.v1_2_size)
        self.l_sm.filter_edges(m_sm_v3.flatten())

        self.purkinje_basket_neighbor_mask: Tensor | None = None
        self.sm_basket_neighbor_mask: Tensor | None = None
        if self.sm_layout == "1d" and self.sm_size >= 4:
            if sm_x_coords is None:
                raise RuntimeError("1D L_sm layout requires x coordinates")
            sm_dist = torch.cdist(sm_x_coords, sm_x_coords, p=2)
            basket_radius = 1.5 / max(1, self.sm_side)
            eye_mask = torch.eye(self.sm_size, dtype=torch.bool)
            if self.sm_channels >= 2:
                polarity = torch.arange(self.sm_size) % 2
                same_pol = polarity.unsqueeze(0) == polarity.unsqueeze(1)
            else:
                same_pol = torch.ones((self.sm_size, self.sm_size), dtype=torch.bool)
            nbr_mask = (~eye_mask) & (sm_dist <= basket_radius) & same_pol
            if nbr_mask.any():
                self.sm_basket_neighbor_mask = nbr_mask
        elif self.connectivity_ratio < 1.0 and self.sm_size >= 4:
            sm_dist = torch.cdist(sm_coords, sm_coords, p=2)
            basket_radius = 0.5 * math.sqrt(self.connectivity_ratio / self.sm_channels)
            eye_mask = torch.eye(self.sm_size, dtype=torch.bool)
            nbr_mask = (~eye_mask) & (sm_dist <= basket_radius)
            if nbr_mask.any():
                self.sm_basket_neighbor_mask = nbr_mask

        sm_src_sign = self.v1_2_output_sign
        paired_1d_signs = (
            torch.where((torch.arange(self.sm_size) % 2) == 0, 1.0, -1.0)
            if (self.sm_layout == "1d" and self.sm_channels >= 2)
            else None
        )

        # 5. Motor Head: Cerebellar MPC (L_sm excitatory -> Lg -> Lp -> L_motor) OR Direct (L_sm inhibitory -> L_motor)
        if self.use_cerebellum:
            self.sm_output_sign = (
                paired_1d_signs if paired_1d_signs is not None else _signs(self.sm_size)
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
            if self.use_golgi:
                golgi_coords = count_coordinates(self.golgi_size, 1)
                dist_sq = torch.cdist(golgi_coords, gran_coords, p=2).square()
                pool = torch.exp(-dist_sq / (2.0 * 0.20 * 0.20))
                self.golgi_pool = pool / pool.sum(dim=1, keepdim=True).clamp_min(1e-12)
                m_lg_golgi = build_spatial_mask(
                    golgi_coords,
                    gran_coords,
                    min(1.0, 4.0 / max(1, self.golgi_size)),
                    0.25,
                    generator,
                ).view(self.granule_size, self.golgi_size)
            else:
                self.golgi_pool = torch.zeros(0, self.granule_size)
                m_lg_golgi = None
            if self.lg_interleaved_1d:
                lg_pix_channels = self.v1_2_channels + self.sm_channels
                lg_in_coords = count_coordinates(self.lg_spatial_size, lg_pix_channels)
                m_lg_spatial = build_spatial_mask(
                    lg_in_coords,
                    gran_coords,
                    max(self.granule_connectivity, 0.08),
                    0.35,
                    generator,
                ).view(self.granule_size, self.lg_spatial_size)
                m_lg_mot = torch.ones(
                    self.granule_size, self.motor_size, dtype=torch.bool
                )
                lg_mask_parts = [m_lg_spatial, m_lg_mot]
                if self.recurrent_granule:
                    m_lg_rec = build_spatial_mask(
                        gran_coords, gran_coords, 0.04, 0.35, generator
                    ).view(self.granule_size, self.granule_size)
                    lg_mask_parts.append(m_lg_rec)
                if m_lg_golgi is not None:
                    lg_mask_parts.append(m_lg_golgi)
                self.lg.filter_edges(torch.cat(lg_mask_parts, dim=1).flatten())
            elif self.granule_connectivity < 1.0:
                m_lg_sm = build_spatial_mask(
                    sm_coords,
                    gran_coords,
                    max(self.granule_connectivity, 0.08),
                    0.25,
                    generator,
                ).view(self.granule_size, self.sm_size)
                m_lg_mot = torch.ones(
                    self.granule_size, self.motor_size, dtype=torch.bool
                )
                lg_mask_parts = [m_lg_sm, m_lg_mot]
                if self.recurrent_granule:
                    m_lg_rec = build_spatial_mask(
                        gran_coords, gran_coords, 0.04, 0.35, generator
                    ).view(self.granule_size, self.granule_size)
                    lg_mask_parts.append(m_lg_rec)
                if m_lg_golgi is not None:
                    lg_mask_parts.append(m_lg_golgi)
                self.lg.filter_edges(torch.cat(lg_mask_parts, dim=1).flatten())
            elif m_lg_golgi is not None:
                m_lg_sm = torch.ones(self.granule_size, self.sm_size, dtype=torch.bool)
                m_lg_mot = torch.ones(
                    self.granule_size, self.motor_size, dtype=torch.bool
                )
                lg_mask_parts = [m_lg_sm, m_lg_mot]
                if self.recurrent_granule:
                    lg_mask_parts.append(
                        torch.ones(
                            self.granule_size, self.granule_size, dtype=torch.bool
                        )
                    )
                lg_mask_parts.append(m_lg_golgi)
                self.lg.filter_edges(torch.cat(lg_mask_parts, dim=1).flatten())

            self.lg_pred = SparseConnectionLayer(
                source_count=self.granule_size,
                target_count=self.v1_2_size,
                generator=generator,
                weight_low=0.05,
                weight_high=0.15,
                bias_low=0.001,
                bias_high=0.005,
                connectivity_ratio=1.0,
            )
            if self.granule_connectivity < 1.0:
                m_lg_pred = build_spatial_mask(
                    gran_coords,
                    v1_2_coords,
                    max(self.granule_connectivity, 0.04),
                    0.25,
                    generator,
                )
                self.lg_pred.filter_edges(m_lg_pred)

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
                m_lp = build_spatial_mask(
                    gran_coords,
                    lp_coords,
                    lp_conn,
                    0.35 if self.lg_interleaved_1d else 0.25,
                    generator,
                )
                self.lp.filter_edges(m_lp)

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

            self.lg_value = SparseConnectionLayer(
                source_count=self.granule_size,
                target_count=2,
                generator=generator,
                weight_low=0.05,
                weight_high=0.15,
                bias_low=0.001,
                bias_high=0.005,
                connectivity_ratio=1.0,
            )

            self.v1_3_idx = 8
            self.sm_idx = 9
            self.motor_hidden_idx = 4
            self.motor_idx = 5
            # 0=v1, 1=v1_2, 2=v1_pred, 3=lg, 4=lp, 5=l_motor, 6=lg_pred, 7=lg_value, 8=v1_3, 9=l_sm
            self.layers = [
                self.v1,
                self.v1_2,
                self.v1_pred,
                self.lg,
                self.lp,
                self.l_motor,
                self.lg_pred,
                self.lg_value,
                self.v1_3,
                self.l_sm,
            ]
            self.lg_output_sign = _signs(self.granule_size)
            self.lp_output_sign = -torch.ones(self.purkinje_size)
            if self.lg_interleaved_1d:
                v3_sign_2d = self.v1_2_output_sign.view(
                    self.grid_size, self.grid_size, self.v1_2_channels
                )
                sm_sign_2d = self.sm_output_sign.view(
                    1, self.grid_size, self.sm_channels
                ).expand(self.grid_size, self.grid_size, self.sm_channels)
                lg_src_sign_parts = [
                    torch.cat([v3_sign_2d, sm_sign_2d], dim=2).flatten(),
                    torch.ones(self.motor_size),
                ]
            else:
                lg_src_sign_parts = [
                    self.sm_output_sign,
                    torch.ones(self.motor_size),
                ]
            if self.recurrent_granule:
                lg_src_sign_parts.append(self.lg_output_sign)
            if self.use_golgi:
                lg_src_sign_parts.append(-torch.ones(self.golgi_size))
            lg_src_sign = torch.cat(lg_src_sign_parts)
            self.layer_source_signs: list[Tensor | None] = [
                None,
                v1_2_src_sign,
                self.v1_2_output_sign,
                lg_src_sign,
                self.lg_output_sign,
                self.lp_output_sign,
                self.lg_output_sign,
                self.lg_output_sign,
                v1_3_src_sign,
                sm_src_sign,
            ]
            if self.connectivity_ratio < 1.0 and self.purkinje_size >= 4:
                if self.sm_layout == "1d" and not self.lg_interleaved_1d:
                    lp_1d = (
                        (torch.arange(self.purkinje_size, dtype=torch.float32) + 0.5)
                        / self.purkinje_size
                    ).unsqueeze(1)
                    lp_dist = torch.cdist(lp_1d, lp_1d, p=2)
                    basket_radius = 3.5 / max(1, self.purkinje_size)
                else:
                    lp_dist = torch.cdist(lp_coords, lp_coords, p=2)
                    lp_side = max(1, math.ceil(math.sqrt(self.purkinje_size)))
                    basket_radius = max(
                        0.5 * math.sqrt(self.connectivity_ratio), 1.5 / lp_side
                    )
                nbr_mask = (lp_dist > 0.0) & (lp_dist <= basket_radius)
                if nbr_mask.any():
                    self.purkinje_basket_neighbor_mask = nbr_mask
        else:
            # Direct Sensorimotor Bridge: L_sm (100% inhibitory) -> tonic L_motor [Left, Right]
            self.sm_output_sign = -torch.ones(self.sm_size)
            self.l_motor = SparseConnectionLayer(
                source_count=self.sm_size,
                target_count=self.motor_size,
                generator=generator,
                weight_low=0.05,
                weight_high=0.15,
                bias_low=0.0,
                bias_high=0.0,
                connectivity_ratio=1.0,
            )
            self.lg = self.l_sm
            self.lp = self.l_sm
            self.lg_pred = self.v1_pred
            self.lg_value = self.l_motor

            self.v1_3_idx = 3
            self.sm_idx = 4
            self.motor_hidden_idx = 4
            self.motor_idx = 5
            # 0=v1, 1=v1_2, 2=v1_pred, 3=v1_3, 4=l_sm, 5=l_motor
            self.layers = [
                self.v1,
                self.v1_2,
                self.v1_pred,
                self.v1_3,
                self.l_sm,
                self.l_motor,
            ]
            self.lg_output_sign = torch.ones(0)
            self.lp_output_sign = torch.ones(0)
            self.golgi_pool = torch.zeros(0, self.granule_size)
            self.layer_source_signs = [
                None,
                v1_2_src_sign,
                self.v1_2_output_sign,
                v1_3_src_sign,
                sm_src_sign,
                self.sm_output_sign,
            ]

        self.layer_wta_masks: list[Tensor | None] = [None] * len(self.layers)
        self.layer_wta_col_sizes: list[int | None] = [None] * len(self.layers)
        if self.v1_2_mode == "local":
            self.layer_wta_col_sizes[self.v1_3_idx] = self.v1_2_channels
        self.layer_wta_masks[self.sm_idx] = self.sm_basket_neighbor_mask
        if self.use_cerebellum:
            self.layer_wta_masks[4] = self.purkinje_basket_neighbor_mask

        self.bias_controllers = [
            PICorrection(
                layer.weight.numel(),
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
        self.baseline_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.ais_threshold = [torch.zeros(layer.target_count) for layer in self.layers]
        self.neuron_weight = [torch.ones(layer.target_count) for layer in self.layers]
        self._zero_inhibitory_biases()
        self.correction_gain_adaptation_rate = 0.0
        self.minimum_gain_ratio = 0.25
        self.maximum_gain_ratio = 4.0
        self.derivative_gain = 0.25
        self._vis_err_ema = torch.tensor(-1.0)
        self._prev_drive = [torch.zeros(layer.target_count) for layer in self.layers]
        self.neuron_bias_proportional_gain = [
            torch.full((layer.target_count,), bias_proportional_gain)
            for layer in self.layers
        ]
        self.neuron_kp_w = [
            torch.full((layer.target_count,), weight_learning_rate)
            for layer in self.layers
        ]
        self.neuron_kp_b = [
            torch.full((layer.target_count,), bias_proportional_gain)
            for layer in self.layers
        ]
        self._integrals_advanced = False

        self.elig_decay = 0.92
        self.td_gamma = 0.93
        self.v1_pred_lr_scale = 4.0
        self.v1_2_lr_scale = 2.0
        self.prev_frame = torch.zeros(self.pixel_count)
        self.v1_1_source = torch.zeros(self.v1_1_source_size)
        self.v1_1_out = torch.zeros(self.v1_size)
        self.v1_2_state = torch.zeros(self.v1_2_size)
        self.v1_3_source = torch.zeros(self.v1_3_source_size)
        self.v1_3_state = torch.zeros(self.v1_2_size)
        self.prev_sm_source = torch.zeros(self.sm_source_size)
        self.prev_sm_out = torch.zeros(self.sm_size)
        self.prev_lg_source = torch.zeros(self.lg_source_size)
        self.prev_granule_lg = torch.zeros(self.granule_size)
        self.prev_purkinje_lp = torch.zeros(self.purkinje_size)
        self.prev_motor = torch.zeros(self.motor_size)
        self.prev_value_out = torch.zeros(2)
        self.golgi_state = torch.zeros(self.golgi_size)
        self._has_prev_step = False
        self.elig_sm_source = torch.zeros(self.sm_source_size)
        self.elig_sm = torch.zeros(self.sm_size)
        self.elig_lg_source = torch.zeros(self.lg_source_size)
        self.elig_lg = torch.zeros(self.granule_size)
        self.elig_lg_val = torch.zeros(self.granule_size)
        self.elig_lp = torch.zeros(self.purkinje_size)
        self.elig_motor = torch.zeros(self.motor_size)
        self._steps_since_impact = 0

    def to(self, device: torch.device | str) -> DirectFeedbackV1CerebellarPong:
        dev = torch.device(device)
        self.device = dev
        self.l0.to(dev)
        for layer in self.layers:
            layer.to(dev)
        for ctrl in self.bias_controllers:
            ctrl.integral = ctrl.integral.to(dev)
        self.v1_output_sign = self.v1_output_sign.to(dev)
        self.v1_2_output_sign = self.v1_2_output_sign.to(dev)
        self.lg_output_sign = self.lg_output_sign.to(dev)
        self.lp_output_sign = self.lp_output_sign.to(dev)
        self.sm_output_sign = self.sm_output_sign.to(dev)
        self.layer_source_signs = [
            s.to(dev) if s is not None else None for s in self.layer_source_signs
        ]
        if self.purkinje_basket_neighbor_mask is not None:
            self.purkinje_basket_neighbor_mask = self.purkinje_basket_neighbor_mask.to(
                dev
            )
        if self.sm_basket_neighbor_mask is not None:
            self.sm_basket_neighbor_mask = self.sm_basket_neighbor_mask.to(dev)
        self.layer_wta_masks = [
            m.to(dev) if m is not None else None for m in self.layer_wta_masks
        ]
        self.recent_squared_activity = [t.to(dev) for t in self.recent_squared_activity]
        self.target_squared_activity = [t.to(dev) for t in self.target_squared_activity]
        self.baseline_squared_activity = [
            t.to(dev) for t in self.baseline_squared_activity
        ]
        self.ais_threshold = [t.to(dev) for t in self.ais_threshold]
        self.neuron_weight = [w.to(dev) for w in self.neuron_weight]
        self.neuron_bias_proportional_gain = [
            g.to(dev) for g in self.neuron_bias_proportional_gain
        ]
        self.neuron_kp_w = [k.to(dev) for k in self.neuron_kp_w]
        self.neuron_kp_b = [k.to(dev) for k in self.neuron_kp_b]
        self._prev_drive = [d.to(dev) for d in self._prev_drive]
        self._vis_err_ema = self._vis_err_ema.to(dev)
        self.prev_frame = self.prev_frame.to(dev)
        self.v1_1_source = self.v1_1_source.to(dev)
        self.v1_1_out = self.v1_1_out.to(dev)
        self.v1_2_state = self.v1_2_state.to(dev)
        self.v1_3_source = self.v1_3_source.to(dev)
        self.v1_3_state = self.v1_3_state.to(dev)
        self.prev_sm_source = self.prev_sm_source.to(dev)
        self.prev_sm_out = self.prev_sm_out.to(dev)
        self.prev_lg_source = self.prev_lg_source.to(dev)
        self.prev_granule_lg = self.prev_granule_lg.to(dev)
        self.prev_purkinje_lp = self.prev_purkinje_lp.to(dev)
        self.prev_motor = self.prev_motor.to(dev)
        self.prev_value_out = self.prev_value_out.to(dev)
        self.elig_sm_source = self.elig_sm_source.to(dev)
        self.elig_sm = self.elig_sm.to(dev)
        self.elig_lg_source = self.elig_lg_source.to(dev)
        self.elig_lg = self.elig_lg.to(dev)
        self.elig_lg_val = self.elig_lg_val.to(dev)
        self.elig_lp = self.elig_lp.to(dev)
        self.elig_motor = self.elig_motor.to(dev)
        self.golgi_state = self.golgi_state.to(dev)
        self.golgi_pool = self.golgi_pool.to(dev)
        return self

    def reset_state(self) -> None:
        self.l0.reset_state()
        self.prev_frame = torch.zeros(self.pixel_count, device=self.device)
        self.v1_1_source = torch.zeros(self.v1_1_source_size, device=self.device)
        self.v1_1_out = torch.zeros(self.v1_size, device=self.device)
        self.v1_2_state = torch.zeros(self.v1_2_size, device=self.device)
        self.v1_3_source = torch.zeros(self.v1_3_source_size, device=self.device)
        self.v1_3_state = torch.zeros(self.v1_2_size, device=self.device)
        self.prev_sm_source = torch.zeros(self.sm_source_size, device=self.device)
        self.prev_sm_out = torch.zeros(self.sm_size, device=self.device)
        self.prev_lg_source = torch.zeros(self.lg_source_size, device=self.device)
        self.prev_granule_lg = torch.zeros(self.granule_size, device=self.device)
        self.prev_purkinje_lp = torch.zeros(self.purkinje_size, device=self.device)
        self.prev_motor = torch.zeros(self.motor_size, device=self.device)
        self.prev_value_out = torch.zeros(2, device=self.device)
        self.golgi_state = torch.zeros(self.golgi_size, device=self.device)
        self._has_prev_step = False
        self._integrals_advanced = False
        self.elig_sm_source.zero_()
        self.elig_sm.zero_()
        self.elig_lg_source.zero_()
        self.elig_lg.zero_()
        self.elig_lg_val.zero_()
        self.elig_lp.zero_()
        self.elig_motor.zero_()
        self._steps_since_impact = 0

    def _layer_resting_potential(self, layer_index: int) -> float:
        return 1.0 if layer_index == self.motor_idx else 0.0

    def _zero_inhibitory_biases(self, layer_index: int | None = None) -> None:
        """Keep inhibitory (GABA_A) dendritic biases locked to zero."""
        indices = range(len(self.layers)) if layer_index is None else (layer_index,)
        for idx in indices:
            layer = self.layers[idx]
            edge_sign = layer.edge_sign(self.layer_source_signs[idx])
            inh_mask = ~(edge_sign > 0)
            if torch.any(inh_mask):
                layer.bias.masked_fill_(inh_mask, 0.0)

    def _forward_sparse_layer(self, layer_index: int, source: Tensor) -> Tensor:
        target, _, _ = forward_sparse_layer(
            self.layers[layer_index],
            source,
            ais_threshold=self.ais_threshold[layer_index],
            neuron_weight=self.neuron_weight[layer_index],
            source_sign=self.layer_source_signs[layer_index],
            wta_neighbor_mask=self.layer_wta_masks[layer_index],
            wta_column_size=self.layer_wta_col_sizes[layer_index],
            leak_conductance=self.leak_conductance,
            resting_potential=self._layer_resting_potential(layer_index),
            excitatory_reversal=self.reversal_scale,
            inhibitory_reversal=-self.reversal_scale,
        )
        return target

    def apply_motor_efference(self, action: int) -> None:
        """Sync ZOH efference copy with an externally driven calibration action."""
        if action == -1:
            self.prev_motor = torch.tensor([0.8, 0.2], device=self.device)
        elif action == 1:
            self.prev_motor = torch.tensor([0.2, 0.8], device=self.device)
        else:
            self.prev_motor = torch.tensor([0.5, 0.5], device=self.device)

    def select_action(
        self,
        motor_out: Tensor,
        *,
        explore_prob: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> int:
        """Convert [Left, Right] drives into paddle step {-1, 0, +1}."""
        if explore_prob > 0.0:
            u = float(torch.rand((1,), generator=generator).item())
            if u < explore_prob:
                return int(torch.randint(-1, 2, (1,), generator=generator).item())
        left_drive = float(motor_out[0].item())
        right_drive = float(motor_out[1].item())
        if left_drive > right_drive + self.action_deadzone:
            return -1
        if right_drive > left_drive + self.action_deadzone:
            return 1
        return 0

    def _build_lg_source(
        self,
        sm_out: Tensor,
        v1_3_state: Tensor,
        prev_motor: Tensor,
        prev_lg: Tensor | None = None,
        golgi_state: Tensor | None = None,
    ) -> Tensor:
        """Assemble Granule input vector/batch with optional interleaved V1_3 + vertically tiled 1D L_sm."""
        is_batched = sm_out.dim() == 2
        if self.lg_interleaved_1d:
            if is_batched:
                bsz = sm_out.shape[0]
                v3_grid = v1_3_state.view(
                    bsz, self.grid_size, self.grid_size, self.v1_2_channels
                )
                sm_tiled = sm_out.view(bsz, 1, self.grid_size, self.sm_channels).expand(
                    bsz, self.grid_size, self.grid_size, self.sm_channels
                )
                spatial = torch.cat([v3_grid, sm_tiled], dim=3).reshape(bsz, -1)
            else:
                v3_grid = v1_3_state.view(
                    self.grid_size, self.grid_size, self.v1_2_channels
                )
                sm_tiled = sm_out.view(1, self.grid_size, self.sm_channels).expand(
                    self.grid_size, self.grid_size, self.sm_channels
                )
                spatial = torch.cat([v3_grid, sm_tiled], dim=2).flatten()
            parts = [spatial, prev_motor]
        else:
            parts = [sm_out, prev_motor]
        if self.recurrent_granule and prev_lg is not None:
            parts.append(prev_lg)
        if self.use_golgi and golgi_state is not None:
            parts.append(golgi_state)
        return torch.cat(parts, dim=1 if is_batched else 0)

    def forward(
        self,
        current_frame: Tensor,
        *,
        motor_noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> PongForwardRecord:
        """Execute 1 step: direct subtractive feedback -> V1_1..V1_3 -> L_sm -> (Lg->Lp->)L_motor."""
        self._integrals_advanced = False
        frame_flat = current_frame.flatten().to(self.device)

        # Save t-1 state cleanly before overwriting
        prev_f_saved = self.prev_frame.clone()
        had_prev = self._has_prev_step
        prev_v1_1_src = self.v1_1_source.clone()
        prev_v1_1_o = self.v1_1_out.clone()
        prev_v1_2_s = self.v1_2_state.clone()
        prev_v1_3_src = self.v1_3_source.clone()
        prev_v1_3_s = self.v1_3_state.clone()
        prev_lg_src = self.prev_lg_source.clone()
        prev_lg = self.prev_granule_lg.clone()
        prev_lp = self.prev_purkinje_lp.clone()
        prev_val = self.prev_value_out.clone()

        # 1. V1_3 predicts paired ON/OFF residual [Δx^+, Δx^-] -> Δx_hat = Δx^+ - Δx^- (for MSE eval & replay error)
        v1_pred_out = self._forward_sparse_layer(2, prev_v1_3_s)
        pred_pairs = v1_pred_out.view(self.pixel_count, 2)
        predicted_delta = pred_pairs[:, 0] - pred_pairs[:, 1]
        predicted_input = (
            (prev_f_saved + predicted_delta).clamp(0.0, 1.0)
            if had_prev
            else torch.zeros_like(frame_flat)
        )
        signed_input_error = frame_flat - predicted_input
        signed_delta_error = (
            (frame_flat - prev_f_saved) - predicted_delta
            if had_prev
            else torch.zeros_like(frame_flat)
        )
        # 2. OpponentFeedbackLayer L0 temporal velocity on sensory pixels -> pixel-interleaved [L0_on, L0_off]
        if not self._has_prev_step:
            source_0_init = torch.cat([frame_flat, self.l0.previous_feedback])
            self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(
                source_0_init
            ).clone()
            vel_pos = torch.zeros_like(frame_flat)
            vel_off = torch.zeros_like(frame_flat)
        else:
            source_0 = torch.cat([frame_flat, self.l0.previous_feedback])
            l0_out, _ = self.l0.forward(source_0)
            self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(
                source_0
            ).clone()
            l0_pairs = l0_out.view(self.pixel_count, 2)
            vel_pos = l0_pairs[:, 0]
            vel_off = l0_pairs[:, 1]

        inhibited_input_pos = vel_pos
        if self.feedback_mode == "l0_and_err":
            pred_on = pred_pairs[:, 0] if had_prev else torch.zeros_like(vel_pos)
            pred_off = pred_pairs[:, 1] if had_prev else torch.zeros_like(vel_off)
            on_under = torch.relu(vel_pos - pred_on)
            on_over = torch.relu(pred_on - vel_pos)
            off_under = torch.relu(vel_off - pred_off)
            off_over = torch.relu(pred_off - vel_off)
            v1_1_source = torch.stack(
                [vel_pos, vel_off, on_under, on_over, off_under, off_over], dim=1
            ).flatten()
        else:
            v1_1_source = torch.stack([vel_pos, vel_off], dim=1).flatten()

        # 3. Cortical V1: V1_1 -> V1_2 -> V1_3
        v1_1_out = self._forward_sparse_layer(0, v1_1_source)
        v1_2_state = self._forward_sparse_layer(1, v1_1_out)
        v1_3_source = torch.cat([v1_2_state, self.prev_motor])
        v1_3_state = self._forward_sparse_layer(self.v1_3_idx, v1_3_source)

        # 4. Proximally connected Sensorimotor Bridge (L_sm) -> Cerebellar MPC OR Direct Tonic L_motor
        sm_source = v1_3_state
        sm_out = self._forward_sparse_layer(self.sm_idx, sm_source)

        if self.use_cerebellum:
            predicted_v1_3 = (
                self._forward_sparse_layer(6, prev_lg)
                if had_prev
                else torch.zeros(self.lg_pred.target_count, device=self.device)
            )
            if self.use_golgi:
                if had_prev:
                    self.golgi_state = self.golgi_decay * self.golgi_state + (
                        1.0 - self.golgi_decay
                    ) * (self.golgi_pool @ prev_lg)
                else:
                    self.golgi_state.zero_()
            lg_source = self._build_lg_source(
                sm_out, v1_3_state, self.prev_motor, prev_lg, self.golgi_state
            )
            granule_lg = self._forward_sparse_layer(3, lg_source)
            purkinje_lp = self._forward_sparse_layer(4, granule_lg)
            motor_out = self._forward_sparse_layer(5, purkinje_lp)
            value_out = self._forward_sparse_layer(7, granule_lg)
        else:
            predicted_v1_3 = torch.zeros_like(v1_3_state)
            lg_source = torch.zeros(self.lg_source_size, device=self.device)
            granule_lg = torch.zeros(self.granule_size, device=self.device)
            purkinje_lp = torch.zeros(self.purkinje_size, device=self.device)
            value_out = torch.zeros(2, device=self.device)
            motor_out = self._forward_sparse_layer(5, sm_out)

        if motor_noise_std > 0.0:
            noise = (
                torch.randn(
                    motor_out.shape,
                    generator=generator,
                    dtype=motor_out.dtype,
                ).to(self.device)
                * motor_noise_std
            )
            motor_out = (motor_out + noise).clamp(0.0, 1.0)

        prev_m = self.prev_motor.clone()
        self.prev_frame = frame_flat
        self.v1_1_source = v1_1_source
        self.v1_1_out = v1_1_out
        self.v1_2_state = v1_2_state
        self.v1_3_source = v1_3_source
        self.v1_3_state = v1_3_state
        self.prev_sm_source = sm_source
        self.prev_sm_out = sm_out
        self.prev_lg_source = lg_source
        self.prev_granule_lg = granule_lg
        self.prev_purkinje_lp = purkinje_lp
        self.prev_motor = motor_out.detach()
        self.prev_value_out = value_out.detach()
        self._has_prev_step = True

        return PongForwardRecord(
            frame=frame_flat,
            prev_frame=prev_f_saved,
            has_prev_step=had_prev,
            v1_pred_out=v1_pred_out,
            predicted_input=predicted_input,
            inhibited_input_pos=inhibited_input_pos,
            signed_input_error=signed_input_error,
            signed_delta_error=signed_delta_error,
            v1_1_source=v1_1_source,
            v1_1_out=v1_1_out,
            v1_2_state=v1_2_state,
            v1_3_source=v1_3_source,
            v1_3_state=v1_3_state,
            prev_v1_1_source=prev_v1_1_src,
            prev_v1_1_out=prev_v1_1_o,
            prev_v1_2_state=prev_v1_2_s,
            prev_v1_3_source=prev_v1_3_src,
            prev_v1_3_state=prev_v1_3_s,
            predicted_v1_3=predicted_v1_3,
            sm_source=sm_source,
            sm_out=sm_out,
            prev_lg_source=prev_lg_src,
            prev_granule_lg=prev_lg,
            prev_purkinje_lp=prev_lp,
            granule_lg=granule_lg,
            purkinje_lp=purkinje_lp,
            motor_out=motor_out,
            prev_motor=prev_m,
            value_out=value_out,
            prev_value_out=prev_val,
        )

    def _update_ema_homeostasis(
        self,
        layer_index: int,
        outputs: Tensor,
        *,
        regulate_bias: bool = True,
    ) -> None:
        layer = self.layers[layer_index]
        mean_fan_in = max(1.0, layer.edge_count / max(layer.target_count, 1))
        use_somatic_ais = (
            layer_index in (1, 3, 4) if self.use_cerebellum else (layer_index == 1)
        )
        h_gain = (
            self.somatic_h_scale / math.sqrt(mean_fan_in)
            if (self.use_cerebellum and layer_index in (3, 4))
            else 1.0 / mean_fan_in
        )
        update_bcm_activity(
            layer,
            outputs,
            recent_squared_activity=self.recent_squared_activity[layer_index],
            sliding_activity_threshold=self.target_squared_activity[layer_index],
            neuron_bias_proportional_gain=self.neuron_bias_proportional_gain[
                layer_index
            ],
            bias_proportional_gain=self.bias_proportional_gain,
            recent_activity_gain=1e-2,
            sliding_threshold_gain=2e-5,
            minimum_ais_gain_ratio=self.minimum_gain_ratio,
            maximum_ais_gain_ratio=self.maximum_gain_ratio,
            baseline_squared_activity=self.baseline_squared_activity[layer_index],
            regulate_threshold=regulate_bias,
            ais_threshold=self.ais_threshold[layer_index],
            regulate_somatic_ais=use_somatic_ais,
            threshold_drift_gain=h_gain,
            upper_rel_clamp=1.0,
        )
        self._zero_inhibitory_biases(layer_index)

    def _motor_layer_indices(self) -> set[int]:
        """Return layer indices belonging to the motor / cerebellar control pathway."""
        idxs = {self.sm_idx, self.motor_hidden_idx, self.motor_idx}
        if self.use_cerebellum:
            idxs.add(3)
        return idxs

    def _ensure_integrals_advanced(self) -> None:
        if not self._integrals_advanced:
            for controller in self.bias_controllers:
                if controller.integral_gain > 0.0:
                    controller.advance_cycle()
            self._integrals_advanced = True

    def _backout_layer(
        self,
        layer_index: int,
        source: Tensor,
        target: Tensor,
        target_error: Tensor,
        *,
        learning_rate_scale: float = 1.0,
    ) -> Tensor:
        stop_grad_layers = (0, self.sm_idx)
        if self.derivative_gain > 0.0:
            prev = self._prev_drive[layer_index]
            damped_error = target_error + self.derivative_gain * (target_error - prev)
            self._prev_drive[layer_index] = 0.5 * prev + 0.5 * target_error.detach()
        else:
            damped_error = target_error
        return backout_sparse_layer(
            self.layers[layer_index],
            self.bias_controllers[layer_index],
            source,
            damped_error,
            neuron_weight=self.neuron_weight[layer_index],
            source_sign=self.layer_source_signs[layer_index],
            neuron_dendritic_bias_gain=self.neuron_kp_b[layer_index],
            neuron_dendritic_weight_gain=self.neuron_kp_w[layer_index],
            bias_proportional_gain=self.bias_proportional_gain,
            weight_learning_rate=self.weight_learning_rate,
            minimum_weight=self.minimum_weight,
            maximum_weight=self.maximum_weight,
            learning_rate_scale=learning_rate_scale,
            correction_gain_adaptation_rate=self.correction_gain_adaptation_rate,
            minimum_gain_ratio=self.minimum_gain_ratio,
            maximum_gain_ratio=self.maximum_gain_ratio,
            eligibility_mode="dendritic",
            normalization_mode="target_nlms",
            advance_cycle=False,
            compute_source_correction=(layer_index not in stop_grad_layers),
            leak_conductance=self.leak_conductance,
            resting_potential=self._layer_resting_potential(layer_index),
            excitatory_reversal=self.reversal_scale,
            inhibitory_reversal=-self.reversal_scale,
            elastic_pullback_gain=(
                self.elastic_pullback_motor
                if layer_index in self._motor_layer_indices()
                else self.elastic_pullback_vis
            ),
        )

    def _accumulate_motor_eligibility(self, record: PongForwardRecord) -> None:
        """Update replacing motor pathway eligibility traces on every forward step."""
        self._steps_since_impact += 1
        self.elig_sm_source = torch.maximum(
            self.elig_decay * self.elig_sm_source, record.sm_source
        )
        self.elig_sm = torch.maximum(self.elig_decay * self.elig_sm, record.sm_out)
        if self.use_cerebellum:
            self.elig_lg_source = torch.maximum(
                self.elig_decay * self.elig_lg_source, self.prev_lg_source
            )
            self.elig_lg = torch.maximum(
                self.elig_decay * self.elig_lg, record.granule_lg
            )
            self.elig_lg_val = torch.maximum(
                self.elig_decay * self.elig_lg_val, record.granule_lg
            )
            self.elig_lp = torch.maximum(
                self.elig_decay * self.elig_lp, record.purkinje_lp
            )
        self.elig_motor = torch.maximum(
            self.elig_decay * self.elig_motor, record.motor_out
        )

    def correct(
        self,
        record: PongForwardRecord,
        *,
        reward: float = 0.0,
        done: bool = False,
        prev_action: int | None = None,
    ) -> tuple[float, float]:
        """Update 2-layer plastic V1 prediction (t-1 -> t), homeostasis, and motor eligibility."""
        self._ensure_integrals_advanced()
        # 1. Cortical V1 prediction update using exact t-1 activations -> frame[t]
        self._update_ema_homeostasis(0, record.v1_1_out, regulate_bias=False)
        self._update_ema_homeostasis(1, record.v1_2_state, regulate_bias=True)
        self._update_ema_homeostasis(
            self.v1_3_idx, record.v1_3_state, regulate_bias=False
        )
        self._update_ema_homeostasis(2, record.v1_pred_out, regulate_bias=False)

        if record.has_prev_step:
            true_delta_vis = record.frame - record.prev_frame
            moving_f = (true_delta_vis.abs() > 0.1).to(record.frame.dtype)
            moving_count = moving_f.sum()
            has_moving = moving_count > 0
            cur_err = (
                record.signed_delta_error.square() * moving_f
            ).sum() / moving_count.clamp_min(1.0)
            ema_uninit = self._vis_err_ema < 0
            decay = self.vis_err_ema_decay
            delta_vis = torch.where(
                has_moving & (~ema_uninit),
                ((self._vis_err_ema - cur_err) / (self._vis_err_ema + 1e-4)).clamp(
                    self.vis_da_min, 1.0
                ),
                torch.zeros_like(cur_err),
            )
            new_ema = torch.where(
                ema_uninit, cur_err, (1.0 - decay) * self._vis_err_ema + decay * cur_err
            )
            self._vis_err_ema = torch.where(has_moving, new_ema, self._vis_err_ema)
            for idx, act in (
                (0, record.prev_v1_1_out),
                (1, record.prev_v1_2_state),
                (self.v1_3_idx, record.prev_v1_3_state),
                (2, record.v1_pred_out),
            ):
                self._modulate_kp_from_dopamine(idx, delta_vis, act, rate=0.02)

            pred_pairs = record.v1_pred_out.view(self.pixel_count, 2)
            v1_pred_err = torch.stack(
                [
                    torch.relu(true_delta_vis) - pred_pairs[:, 0],
                    torch.relu(-true_delta_vis) - pred_pairs[:, 1],
                ],
                dim=1,
            ).flatten()
            delta_v1_3 = self._backout_layer(
                2,
                record.prev_v1_3_state,
                record.v1_pred_out,
                v1_pred_err,
                learning_rate_scale=self.v1_pred_lr_scale,
            )
            delta_v1_3_source = self._backout_layer(
                self.v1_3_idx,
                record.prev_v1_3_source,
                record.prev_v1_3_state,
                delta_v1_3,
                learning_rate_scale=2.0,
            )
            delta_v1_2 = delta_v1_3_source[: self.v1_2_size]
            delta_v1_2_src = self._backout_layer(
                1,
                record.prev_v1_1_out,
                record.prev_v1_2_state,
                delta_v1_2,
                learning_rate_scale=self.v1_2_lr_scale,
            )
            delta_v1_1 = delta_v1_2_src[: self.v1_size]
            self._backout_layer(
                0,
                record.prev_v1_1_source,
                record.prev_v1_1_out,
                delta_v1_1,
                learning_rate_scale=1.0,
            )

        # 2. Sensorimotor bridge + motor pathway homeostasis & eligibility accumulation
        self._update_ema_homeostasis(self.sm_idx, record.sm_out, regulate_bias=True)
        if self.use_cerebellum:
            self._update_ema_homeostasis(3, record.granule_lg, regulate_bias=True)
            self._update_ema_homeostasis(4, record.purkinje_lp, regulate_bias=True)
            self._update_ema_homeostasis(5, record.motor_out, regulate_bias=True)
            if record.has_prev_step:
                v1_3_pred_err = record.v1_3_state - record.predicted_v1_3
                delta_lg_from_v1_pred = self._backout_layer(
                    6,
                    record.prev_granule_lg,
                    record.predicted_v1_3,
                    v1_3_pred_err,
                    learning_rate_scale=1.0,
                )
                self._backout_layer(
                    3,
                    record.prev_lg_source,
                    record.prev_granule_lg,
                    0.2 * delta_lg_from_v1_pred,
                    learning_rate_scale=1.0,
                )
        else:
            self._update_ema_homeostasis(5, record.motor_out, regulate_bias=True)

        self._accumulate_motor_eligibility(record)
        input_pred_mse = float(record.signed_input_error.square().mean().item())
        return input_pred_mse, 0.0

    def _modulate_kp_from_dopamine(
        self,
        layer_index: int,
        delta_da: float | Tensor,
        activity: Tensor,
        *,
        rate: float,
    ) -> None:
        """Consolidate uncommitted elastic Ki traces on positive dopamine while keeping Kp fixed."""
        del activity, rate
        da_val = (
            float(delta_da.item()) if torch.is_tensor(delta_da) else float(delta_da)
        )
        if da_val <= 0.0:
            return
        scale = max(0.0, 1.0 - da_val)
        if layer_index in self._motor_layer_indices():
            if self.elastic_pullback_motor > 0.0:
                self.bias_controllers[layer_index].consolidate(scale)
                if layer_index == self.motor_hidden_idx and self.use_cerebellum:
                    self.bias_controllers[3].consolidate(scale)
        elif self.elastic_pullback_vis > 0.0:
            self.bias_controllers[layer_index].consolidate(scale)

    def correct_impact(
        self,
        record: PongForwardRecord,
        *,
        hit: bool,
        miss: bool,
        impact_error: float,
    ) -> float:
        """Apply proportional external-validator motor correction on hit or miss events.

        Args:
            record: Forward record from the step that collided/missed at the paddle row.
            hit: Whether the ball hit the paddle.
            miss: Whether the ball missed the paddle.
            impact_error: Signed distance `ball_x - paddle_center` (positive => needed Right).
        """
        if not hit and not miss:
            return 0.0
        self._ensure_integrals_advanced()

        # Outcome-driven dopamine modulation of motor Kp (+ve hit crystallizes; -ve miss unfreezes)
        if hit:
            delta_mot = 0.6
        else:
            severity = min(1.0, abs(float(impact_error)) / 5.0)
            delta_mot = -(0.15 + 0.45 * severity)
        if self.use_cerebellum:
            self._modulate_kp_from_dopamine(
                self.sm_idx, delta_mot, self.elig_sm, rate=0.05
            )
            self._modulate_kp_from_dopamine(4, delta_mot, self.elig_lp, rate=0.05)
            self._modulate_kp_from_dopamine(5, delta_mot, self.elig_motor, rate=0.05)
        else:
            self._modulate_kp_from_dopamine(4, delta_mot, self.elig_sm, rate=0.05)
            self._modulate_kp_from_dopamine(5, delta_mot, self.elig_motor, rate=0.05)

        # Bounded signed motor error [-1, +1]: positive impact_error means ball is Right of paddle
        norm_err = max(-1.0, min(1.0, float(impact_error) / 2.5))
        step_scale = min(4.0, math.sqrt(float(max(1, self._steps_since_impact))))

        if miss:
            # Directional correction proportional to how far off the miss was
            motor_error = (
                torch.tensor(
                    [-norm_err, norm_err], dtype=torch.float32, device=self.device
                )
                * step_scale
            )
            lr_motor = 2.0
            lr_hidden = 1.5
        else:
            # Gentle centering nudge on hit + dopamine lock-in
            motor_error = torch.tensor(
                [-norm_err, norm_err], dtype=torch.float32, device=self.device
            ) * (0.25 * step_scale)
            lr_motor = 0.75
            lr_hidden = 0.5

        if self.use_cerebellum:
            if torch.any(self.elig_lp > 0):
                delta_lp = self._backout_layer(
                    5,
                    self.elig_lp,
                    record.motor_out,
                    motor_error,
                    learning_rate_scale=lr_motor,
                )
                if torch.any(self.elig_lg > 0):
                    delta_lg = self._backout_layer(
                        4,
                        self.elig_lg,
                        self.elig_lp,
                        delta_lp,
                        learning_rate_scale=lr_hidden,
                    )
                    if torch.any(self.elig_lg_source > 0):
                        delta_lg_src = self._backout_layer(
                            3,
                            self.elig_lg_source,
                            self.elig_lg,
                            delta_lg,
                            learning_rate_scale=1.0,
                        )
                        if torch.any(self.elig_sm_source > 0):
                            if self.lg_interleaved_1d:
                                sm_err = (
                                    delta_lg_src[: self.lg_spatial_size]
                                    .view(
                                        self.grid_size,
                                        self.grid_size,
                                        self.v1_2_channels + self.sm_channels,
                                    )[:, :, self.v1_2_channels :]
                                    .mean(dim=0)
                                    .flatten()
                                )
                            else:
                                sm_err = delta_lg_src[: self.sm_size]
                            self._backout_layer(
                                self.sm_idx,
                                self.elig_sm_source,
                                self.elig_sm,
                                sm_err,
                                learning_rate_scale=lr_hidden,
                            )
            # Update Lg -> [V+, V-] diagnostic readout gently on impact events
            if torch.any(self.elig_lg_val > 0):
                val_target = 1.0 if hit else -min(1.0, abs(float(impact_error)) / 6.0)
                v_curr = float((record.value_out[0] - record.value_out[1]).item())
                val_delta = max(-2.0, min(2.0, val_target - v_curr))
                self._backout_layer(
                    7,
                    self.elig_lg_val,
                    record.value_out,
                    torch.tensor(
                        [val_delta, -val_delta], dtype=torch.float32, device=self.device
                    ),
                    learning_rate_scale=2.0,
                )
        else:
            if torch.any(self.elig_sm > 0):
                delta_sm = self._backout_layer(
                    5,
                    self.elig_sm,
                    record.motor_out,
                    motor_error,
                    learning_rate_scale=lr_motor,
                )
                if torch.any(self.elig_sm_source > 0):
                    self._backout_layer(
                        4,
                        self.elig_sm_source,
                        self.elig_sm,
                        delta_sm,
                        learning_rate_scale=lr_hidden,
                    )

        if hit:
            # Softly carry partial trace across rally bounce
            self.elig_sm_source.mul_(0.5)
            self.elig_sm.mul_(0.5)
            self.elig_lg_source.mul_(0.5)
            self.elig_lg.mul_(0.5)
            self.elig_lg_val.mul_(0.5)
            self.elig_lp.mul_(0.5)
            self.elig_motor.mul_(0.5)
        else:
            # Clear episode eligibility on miss (do NOT roll back after corrective update)
            self.elig_sm_source.zero_()
            self.elig_sm.zero_()
            self.elig_lg_source.zero_()
            self.elig_lg.zero_()
            self.elig_lg_val.zero_()
            self.elig_lp.zero_()
            self.elig_motor.zero_()

        self._steps_since_impact = 0
        return float(motor_error.square().mean().item())

    def correct_terminal(
        self,
        record: PongForwardRecord,
        *,
        reward: float = -1.0,
        action: int | None = None,
        impact_error: float = 0.0,
    ) -> float:
        """Apply terminal impact/miss update right before episode reset."""
        err = impact_error
        if err == 0.0 and action is not None and action != 0:
            err = float(-action * 4.0)
        return self.correct_impact(
            record,
            hit=(reward > 0.0),
            miss=(reward <= 0.0),
            impact_error=err,
        )

    def _calibrate_bcm_state(self, layer_index: int, outputs: Tensor) -> None:
        """Initialize fast, slow, and baseline squared-activity EMAs with unvisited-column floor."""
        calibrate_bcm_state(
            outputs,
            recent_squared_activity=self.recent_squared_activity[layer_index],
            sliding_activity_threshold=self.target_squared_activity[layer_index],
            baseline_squared_activity=self.baseline_squared_activity[layer_index],
            neuron_bias_proportional_gain=self.neuron_bias_proportional_gain[
                layer_index
            ],
            bias_proportional_gain=self.bias_proportional_gain,
            min_floor_fraction=0.5,
            use_active_mean=True,
        )

    def calibrate(self, frames: list[Tensor]) -> None:
        """Open-loop trajectory calibration for 2-layer V1, L_sm, and motor heads."""
        if not frames:
            raise ValueError("Calibration requires at least one frame")
        self.reset_state()
        sample_frames = torch.stack([f.flatten().to(self.device) for f in frames])

        v1_src_list: list[Tensor] = []
        self.l0.reset_state()
        s0_init = torch.cat([sample_frames[0], self.l0.previous_feedback])
        self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(s0_init).clone()
        for f in sample_frames:
            s0 = torch.cat([f, self.l0.previous_feedback])
            l0_out, _ = self.l0.forward(s0)
            self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(s0).clone()
            l0_pairs = l0_out.view(self.pixel_count, 2)
            if self.feedback_mode == "l0_and_err":
                zero_ch = torch.zeros_like(l0_pairs[:, 0])
                v1_src_list.append(
                    torch.stack(
                        [
                            l0_pairs[:, 0],
                            l0_pairs[:, 1],
                            l0_pairs[:, 0],
                            zero_ch,
                            l0_pairs[:, 1],
                            zero_ch,
                        ],
                        dim=1,
                    ).flatten()
                )
            else:
                v1_src_list.append(
                    torch.stack([l0_pairs[:, 0], l0_pairs[:, 1]], dim=1).flatten()
                )
        v1_sources = torch.stack(v1_src_list)

        # Calibrate V1_1 oriented microcolumns
        self.v1.bias.copy_(self.v1.weight * 0.05)
        self.v1.normalize_active_fan_in(v1_sources, scale_fan_in=True)
        self.ais_threshold[0].zero_()
        v1_1_outs = torch.stack([self._forward_sparse_layer(0, s) for s in v1_sources])
        self._calibrate_bcm_state(0, v1_1_outs)

        tonic_mot = torch.full(
            (v1_1_outs.shape[0], self.motor_size), 0.5, device=self.device
        )
        is_v1_3_v2 = self.v1_3.source_index < self.v1_2_size
        self.v1_3.weight[is_v1_3_v2] = 1.0
        self.v1_3.bias[is_v1_3_v2] = 0.0
        self.v1_3.weight[~is_v1_3_v2] = 0.02
        self.v1_3.bias[~is_v1_3_v2] = 0.025
        self.ais_threshold[self.v1_3_idx].zero_()

        # Calibrate pure-visual local or global V1_2
        self.v1_2.bias.copy_(self.v1_2.weight * 0.05)
        self.v1_2.normalize_active_fan_in(v1_1_outs, scale_fan_in=True)
        self.ais_threshold[1].zero_()
        v1_2_integs = torch.stack([self._forward_sparse_layer(1, s) for s in v1_1_outs])
        if self.v1_2_mode == "global":
            self.ais_threshold[1].copy_(
                torch.quantile(v1_2_integs, 0.75, dim=0).clamp_min(0.0)
            )
        else:
            nz1 = v1_2_integs[v1_2_integs > 0]
            if nz1.numel() > 0:
                self.ais_threshold[1].fill_(float(torch.quantile(nz1, 0.35).item()))
        v1_2_outs = torch.stack([self._forward_sparse_layer(1, s) for s in v1_1_outs])
        if float((v1_2_outs > 0).to(torch.float32).mean().item()) < 0.005:
            self.ais_threshold[1].mul_(0.5)
            v1_2_outs = torch.stack(
                [self._forward_sparse_layer(1, s) for s in v1_1_outs]
            )
        self._calibrate_bcm_state(1, v1_2_outs)

        # Calibrate V1_3 1-to-1 sensorimotor correction layer
        v1_3_samples = torch.cat([v1_2_outs, tonic_mot], dim=1)
        v1_3_outs = torch.stack(
            [self._forward_sparse_layer(self.v1_3_idx, s) for s in v1_3_samples]
        )
        self._calibrate_bcm_state(self.v1_3_idx, v1_3_outs)

        # Quiet init for top-down prediction from V1_3
        self.v1_pred.normalize_active_fan_in(v1_3_outs, scale_fan_in=True)
        self.v1_pred.weight.mul_(0.25)
        self.v1_pred.bias.zero_()

        # Calibrate proximally connected Sensorimotor Bridge L_sm (WTA) over V1_3 in both modes
        sm_samples = v1_3_outs
        self.l_sm.bias.copy_(self.l_sm.weight * 0.02)
        self.l_sm.normalize_active_fan_in(sm_samples, scale_fan_in=True)
        self.ais_threshold[self.sm_idx].zero_()
        sm_outs = torch.stack(
            [self._forward_sparse_layer(self.sm_idx, s) for s in sm_samples]
        )
        pos_sm = sm_outs[sm_outs > 0]
        if pos_sm.numel() > 0:
            max_w_sm = max(float(self.l_sm.weight.max().item()), 1e-4)
            sm_scale = min(
                max(0.2 / max(float(pos_sm.mean().item()), 1e-4), 1.0),
                0.5 * self.maximum_weight / max_w_sm,
            )
            self.l_sm.weight.mul_(sm_scale)
            self.l_sm.bias.mul_(sm_scale)
            sm_outs = sm_outs * sm_scale
        self._calibrate_bcm_state(self.sm_idx, sm_outs)

        if self.use_cerebellum:
            zero_lg = (
                torch.zeros(v1_1_outs.shape[0], self.granule_size, device=self.device)
                if self.recurrent_granule
                else None
            )
            zero_golgi = (
                torch.zeros(v1_1_outs.shape[0], self.golgi_size, device=self.device)
                if self.use_golgi
                else None
            )
            lg_samples = self._build_lg_source(
                sm_outs, v1_3_outs, tonic_mot, zero_lg, zero_golgi
            )
            mot_start = self.lg_spatial_size
            is_aux_edge = self.lg.source_index >= mot_start
            self.lg.bias.copy_(self.lg.weight * 0.05)
            self.lg.normalize_active_fan_in(lg_samples, scale_fan_in=True)
            self.lg.weight[is_aux_edge] *= 0.1
            self.lg.bias[is_aux_edge] *= 0.1
            self.ais_threshold[3].zero_()
            lg_integs = torch.stack(
                [self._forward_sparse_layer(3, s) for s in lg_samples]
            )
            self.ais_threshold[3].copy_(
                (
                    lg_integs.mean(dim=0) + lg_integs.std(dim=0, unbiased=False)
                ).clamp_min(0.0)
            )
            lg_outs = torch.stack(
                [self._forward_sparse_layer(3, s) for s in lg_samples]
            )
            if float((lg_outs > 0).to(torch.float32).mean().item()) < 0.02:
                self.ais_threshold[3].mul_(0.5)
                lg_outs = torch.stack(
                    [self._forward_sparse_layer(3, s) for s in lg_samples]
                )
            pos_lg = lg_outs[lg_outs > 0]
            if pos_lg.numel() > 0:
                max_w = max(float(self.lg.weight.max().item()), 1e-4)
                out_scale = min(
                    max(0.2 / max(float(pos_lg.mean().item()), 1e-4), 1.0),
                    0.5 * self.maximum_weight / max_w,
                )
                self.lg.weight.mul_(out_scale)
                self.lg.bias.mul_(out_scale)
                self._zero_inhibitory_biases(3)
                self.ais_threshold[3].zero_()
                lg_integs = torch.stack(
                    [self._forward_sparse_layer(3, s) for s in lg_samples]
                )
                self.ais_threshold[3].copy_(
                    (
                        lg_integs.mean(dim=0) + lg_integs.std(dim=0, unbiased=False)
                    ).clamp_min(0.0)
                )
                lg_outs = torch.stack(
                    [self._forward_sparse_layer(3, s) for s in lg_samples]
                )
                if float((lg_outs > 0).to(torch.float32).mean().item()) < 0.02:
                    self.ais_threshold[3].mul_(0.5)
                    lg_outs = torch.stack(
                        [self._forward_sparse_layer(3, s) for s in lg_samples]
                    )
            self.lg_pred.normalize_active_fan_in(lg_outs, scale_fan_in=True)
            self.lg_pred.calibrate_biases(lambda: lg_outs, quantile=0.80)
            self.lg_pred.weight.mul_(0.25)
            self.lg_pred.bias.mul_(0.25)
            self._calibrate_bcm_state(3, lg_outs)

            self.lp.bias.copy_(self.lp.weight * 0.02)
            self._zero_inhibitory_biases(4)
            self.lp.normalize_active_fan_in(lg_outs, scale_fan_in=True)
            lp_outs = torch.stack([self._forward_sparse_layer(4, s) for s in lg_outs])
            pos_lp = lp_outs[lp_outs > 0]
            if pos_lp.numel() > 0:
                max_w_lp = max(float(self.lp.weight.max().item()), 1e-4)
                lp_scale = min(
                    max(0.2 / max(float(pos_lp.mean().item()), 1e-4), 1.0),
                    0.5 * self.maximum_weight / max_w_lp,
                )
                self.lp.weight.mul_(lp_scale)
                self.lp.bias.mul_(lp_scale)
                lp_outs = lp_outs * lp_scale
            self._calibrate_bcm_state(4, lp_outs)

            motor_weight_scale = (
                0.5 * self.leak_conductance / (self.reversal_scale + 0.5)
            )
            self.l_motor.normalize_active_fan_in(lp_outs, scale_fan_in=True)
            self.l_motor.weight.mul_(motor_weight_scale)
            self.l_motor.bias.zero_()
            self.ais_threshold[5].zero_()
            motor_outs = torch.stack(
                [self._forward_sparse_layer(5, s) for s in lp_outs]
            )
            self._calibrate_bcm_state(5, motor_outs)

            self.lg_value.normalize_active_fan_in(lg_outs, scale_fan_in=True)
            self.lg_value.weight.mul_(0.10)
            self.lg_value.bias.zero_()
        else:
            # L_sm projects 100% inhibitorily onto tonic L_motor [Left, Right]
            motor_weight_scale = (
                0.5 * self.leak_conductance / (self.reversal_scale + 0.5)
            )
            self.l_motor.normalize_active_fan_in(sm_outs, scale_fan_in=True)
            self.l_motor.weight.mul_(motor_weight_scale)
            self.l_motor.bias.zero_()
            self.ais_threshold[5].zero_()
            motor_outs = torch.stack(
                [self._forward_sparse_layer(5, s) for s in sm_outs]
            )
            self._calibrate_bcm_state(5, motor_outs)

        self._zero_inhibitory_biases()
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
                "v1_2_size": self.v1_2_size,
                "v1_2_mode": self.v1_2_mode,
                "v1_mask_mode": self.v1_mask_mode,
                "feedback_mode": self.feedback_mode,
                "sm_side": self.sm_side,
                "sm_channels": self.sm_channels,
                "sm_connectivity": self.sm_connectivity,
                "sm_sigma": self.sm_sigma,
                "sm_layout": self.sm_layout,
                "granule_side": self.granule_side,
                "purkinje_side": self.purkinje_side,
                "granule_size": self.granule_size,
                "purkinje_size": self.purkinje_size,
                "use_cerebellum": self.use_cerebellum,
                "connectivity_ratio": self.connectivity_ratio,
                "granule_connectivity": self.granule_connectivity,
                "locality_sigma": self.locality_sigma,
                "inhibitory_fraction": self.inhibitory_fraction,
                "weight_learning_rate": self.weight_learning_rate,
                "bias_proportional_gain": self.bias_proportional_gain,
                "bias_integral_gain": self.bias_controllers[0].integral_gain,
                "bias_integral_decay": self.bias_controllers[0].integral_decay,
                "bias_integral_limit": self.bias_controllers[0].integral_limit,
                "elastic_pullback_motor": self.elastic_pullback_motor,
                "elastic_pullback_vis": self.elastic_pullback_vis,
                "minimum_weight": self.minimum_weight,
                "maximum_weight": self.maximum_weight,
                "action_deadzone": self.action_deadzone,
                "recurrent_granule": self.recurrent_granule,
                "use_golgi": self.use_golgi,
                "golgi_side": self.golgi_side,
                "golgi_decay": self.golgi_decay,
                "somatic_h_scale": self.somatic_h_scale,
                "reversal_scale": self.reversal_scale,
                "leak_conductance": self.leak_conductance,
                "vis_err_ema_decay": self.vis_err_ema_decay,
                "vis_da_min": self.vis_da_min,
                "seed": self.seed,
            },
            "layers": [
                {
                    "source_index": layer.source_index.detach().cpu(),
                    "target_index": layer.target_index.detach().cpu(),
                    "weight": layer.weight.detach().cpu(),
                    "bias": layer.bias.detach().cpu(),
                    "valid_mask": (
                        layer.valid_mask.detach().cpu()
                        if layer.valid_mask is not None
                        else None
                    ),
                }
                for layer in self.layers
            ],
            "controllers": [
                {"integral": c.integral.detach().cpu()} for c in self.bias_controllers
            ],
            "ais_threshold": [t.detach().cpu() for t in self.ais_threshold],
            "neuron_weight": [w.detach().cpu() for w in self.neuron_weight],
            "recent_squared_activity": [
                a.detach().cpu() for a in self.recent_squared_activity
            ],
            "target_squared_activity": [
                t.detach().cpu() for t in self.target_squared_activity
            ],
            "baseline_squared_activity": [
                b.detach().cpu() for b in self.baseline_squared_activity
            ],
            "neuron_bias_proportional_gain": [
                g.detach().cpu() for g in self.neuron_bias_proportional_gain
            ],
            "neuron_kp_w": [k.detach().cpu() for k in self.neuron_kp_w],
            "neuron_kp_b": [k.detach().cpu() for k in self.neuron_kp_b],
            "golgi_pool": (
                self.golgi_pool.detach().cpu()
                if (self.use_cerebellum and self.use_golgi)
                else None
            ),
        }
        torch.save(data, save_path)
        return save_path

    @classmethod
    def load(
        cls, path: Path | str, device: torch.device | str = "cpu"
    ) -> DirectFeedbackV1CerebellarPong:
        """Instantiate and load a trained Pong controller from disk."""
        data = torch.load(path, map_location=device, weights_only=True)
        cfg = {
            k: v
            for k, v in data["config"].items()
            if k
            not in (
                "lock_inhibitory_bias",
                "conductance_mode",
                "vel_trace_decay",
                "feedback_mode",
            )
        }
        fb_mode = data["config"].get("feedback_mode", "l0_only_2ch")
        if fb_mode in ("l0_only_2ch", "l0_and_err"):
            cfg["feedback_mode"] = fb_mode
        model = cls(**cfg).to(device)
        for layer, saved in zip(model.layers, data["layers"]):
            layer.source_index = saved["source_index"].to(device)
            layer.target_index = saved["target_index"].to(device)
            layer.weight = saved["weight"].to(device)
            layer.bias = saved["bias"].to(device)
            vm = saved.get("valid_mask", None)
            layer.valid_mask = vm.to(device) if vm is not None else None
            layer._refresh_topology_cache()
        for ctrl, saved in zip(model.bias_controllers, data["controllers"]):
            ctrl.integral = saved["integral"].to(device)
        for idx, t in enumerate(data.get("ais_threshold", [])):
            if idx < len(model.ais_threshold):
                model.ais_threshold[idx] = t.to(device)
        for idx, w in enumerate(data.get("neuron_weight", [])):
            if idx < len(model.neuron_weight):
                model.neuron_weight[idx] = w.to(device)
        for idx, a in enumerate(data.get("recent_squared_activity", [])):
            if idx < len(model.recent_squared_activity):
                model.recent_squared_activity[idx] = a.to(device)
        for idx, t in enumerate(data.get("target_squared_activity", [])):
            if idx < len(model.target_squared_activity):
                model.target_squared_activity[idx] = t.to(device)
        for idx, b in enumerate(data.get("baseline_squared_activity", [])):
            if idx < len(model.baseline_squared_activity):
                model.baseline_squared_activity[idx] = b.to(device)
        for idx, g in enumerate(data.get("neuron_bias_proportional_gain", [])):
            if idx < len(model.neuron_bias_proportional_gain):
                model.neuron_bias_proportional_gain[idx] = g.to(device)
        for idx, k in enumerate(data.get("neuron_kp_w", [])):
            if idx < len(model.neuron_kp_w):
                model.neuron_kp_w[idx] = k.to(device)
        for idx, k in enumerate(data.get("neuron_kp_b", [])):
            if idx < len(model.neuron_kp_b):
                model.neuron_kp_b[idx] = k.to(device)
        if data.get("golgi_pool") is not None:
            model.golgi_pool = data["golgi_pool"].to(device)
        model.reset_state()
        return model
