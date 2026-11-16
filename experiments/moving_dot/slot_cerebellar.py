"""Phase 2: 2-Slot Neural Transformer + Shared Cerebellar Predictor (no autograd).

Routes active velocity/acceleration pixels [L0, L1] into K=2 persistent object
slots via spatial-continuity + velocity-coincidence matching and Carandini-Heeger
divisive normalization across slots, then runs a shared cerebellar predictor
(L2 + Lg -> Lp -> Lout) per slot.
"""

from __future__ import annotations

import torch
from torch import Tensor

from experiments.moving_dot.cerebellar_network import (
    CerebellarMovingDotPredictor,
    CerebellarRecord,
    count_coordinates,
)


class SlotTrackedCerebellarPredictor:
    """K-slot neural cross-attention router paired with a shared cerebellar engine."""

    def __init__(
        self,
        grid_size: int,
        *,
        num_slots: int = 2,
        embedding_side: int = 16,
        granule_side: int = 40,
        purkinje_side: int = 16,
        connectivity_ratio: float = 0.06,
        granule_connectivity: float = 0.04,
        embedding_connectivity: float = 0.10,
        locality_sigma: float = 0.40,
        inhibitory_fraction: float = 0.06,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        seed: int = 42,
        divisive_sigma: float = 0.05,
    ) -> None:
        self.grid_size = grid_size
        self.pixel_count = grid_size * grid_size
        self.l0_size = 2 * self.pixel_count
        self.num_slots = num_slots
        self.divisive_sigma = divisive_sigma

        # Shared full cerebellar predictor (L2 + l2_vel_head + Lg + Lp + Lout)
        self.engine = CerebellarMovingDotPredictor(
            grid_size=grid_size,
            embedding_side=embedding_side,
            granule_side=granule_side,
            purkinje_side=purkinje_side,
            connectivity_ratio=connectivity_ratio,
            granule_connectivity=granule_connectivity,
            embedding_connectivity=embedding_connectivity,
            locality_sigma=locality_sigma,
            inhibitory_fraction=inhibitory_fraction,
            weight_learning_rate=weight_learning_rate,
            bias_proportional_gain=bias_proportional_gain,
            bias_integral_gain=bias_integral_gain,
            seed=seed,
        )
        self.device = self.engine.device

        # 2D Gaussian spatial continuity kernel [pixel_count, pixel_count]
        pix_coords = count_coordinates(self.pixel_count, 1)
        dist_sq = torch.cdist(pix_coords, pix_coords, p=2).square()
        self.spatial_sim = torch.exp(-dist_sq / (2.0 * 0.30 * 0.30)).to(self.device)

        # Per-slot recurrent state
        self.slot_queries: list[Tensor] = []
        self.slot_last_pix: list[Tensor] = []
        self.slot_previous_lp: list[Tensor] = []
        self.slot_activity_ema: Tensor = torch.zeros(num_slots)
        self.reset_state()

    def to(self, device: torch.device | str) -> SlotTrackedCerebellarPredictor:
        self.engine.to(device)
        self.device = self.engine.device
        self.spatial_sim = self.spatial_sim.to(self.device)
        self.slot_queries = [q.to(self.device) for q in self.slot_queries]
        self.slot_last_pix = [p.to(self.device) for p in self.slot_last_pix]
        self.slot_previous_lp = [lp.to(self.device) for lp in self.slot_previous_lp]
        self.slot_activity_ema = self.slot_activity_ema.to(self.device)
        return self

    def reset_state(self) -> None:
        self.engine.reset_state()
        self.slot_queries = [
            torch.zeros(self.l0_size, device=self.device) for _ in range(self.num_slots)
        ]
        self.slot_last_pix = [
            torch.zeros(self.pixel_count, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.slot_previous_lp = [
            torch.zeros(self.engine.purkinje_size, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.slot_activity_ema = torch.zeros(self.num_slots, device=self.device)

    def prime_state(self, first_frame: Tensor) -> None:
        self.reset_state()
        self.engine.prime_state(first_frame)

    def calibrate(self, scenes: list[Tensor], *, quantile: float = 0.70) -> None:
        self.engine.calibrate(scenes, quantile=quantile)
        self.reset_state()

    def _compute_slot_routing(self, l0_out: Tensor) -> Tensor:
        """Compute [num_slots, pixel_count] routing weights via continuity + coincidence + Carandini-Heeger."""
        l0_pix = l0_out.view(self.pixel_count, 2).sum(dim=1)
        affinities = []
        for k in range(self.num_slots):
            q_k = self.slot_queries[k].clamp_min(0.0)
            vel_coinc = torch.minimum(q_k, l0_out).view(self.pixel_count, 2).sum(dim=1)
            # Spatial continuity from slot k's previous active L0 pixels
            cont_k = (self.spatial_sim @ self.slot_last_pix[k]) * l0_pix
            affinities.append(vel_coinc + cont_k)
        aff_mat = torch.stack(affinities, dim=0)  # [K, pixel_count]

        # Assign unclaimed active pixels one-by-one to the quietest slot
        total_aff = aff_mat.sum(dim=0)
        unclaimed_idx = torch.nonzero((l0_pix > 0.05) & (total_aff < 0.05)).squeeze(-1)
        if unclaimed_idx.numel() > 0:
            temp_load = self.slot_activity_ema.clone()
            for idx in unclaimed_idx.tolist():
                quietest = int(torch.argmin(temp_load).item())
                aff_mat[quietest, idx] = l0_pix[idx]
                temp_load[quietest] += float(l0_pix[idx].item())

        # Carandini-Heeger divisive normalization across slots per pixel
        denom = self.divisive_sigma + aff_mat.sum(dim=0, keepdim=True)
        return aff_mat / denom

    def forward_and_record(
        self, current_frame: Tensor
    ) -> tuple[Tensor, list[CerebellarRecord], Tensor]:
        """Run 1 step: L0/L1 -> slot routing -> shared cerebellar engine per slot."""
        frame_flat = current_frame.flatten().to(self.device)

        source_0 = torch.cat([frame_flat, self.engine.l0.previous_feedback])
        l0_out, _ = self.engine.l0.forward(source_0)
        self.engine.l0.previous_feedback = self.engine.l0.uninhibited_sensory_drive(
            source_0
        ).clone()

        source_1 = torch.cat([l0_out, self.engine.l1.previous_feedback])
        l1_out, _ = self.engine.l1.forward(source_1)
        self.engine.l1.previous_feedback = self.engine.l1.uninhibited_sensory_drive(
            source_1
        ).clone()

        alpha = self._compute_slot_routing(l0_out)  # [K, pixel_count]

        slot_records: list[CerebellarRecord] = []
        total_pred_v = torch.zeros(self.l0_size, device=self.device)

        for k in range(self.num_slots):
            gate_l0 = alpha[k].repeat_interleave(2)
            gate_l1 = alpha[k].repeat_interleave(4)
            l0_k = l0_out * gate_l0
            l1_k = l1_out * gate_l1
            fb_k = self.slot_previous_lp[k].clone()

            l2_source_k = torch.cat([l0_k, l1_k, fb_k.clamp(0.0, 1.0)])
            l2_out_k = self.engine._forward_sparse_layer(2, l2_source_k)
            lg_out_k = self.engine._forward_sparse_layer(3, l2_out_k)
            predicted_l2_k = self.engine._forward_sparse_layer(6, lg_out_k)
            lp_out_k = self.engine._forward_sparse_layer(4, lg_out_k)

            baseline_v_k = self.engine._forward_sparse_layer(7, l2_out_k)
            refinement_v_k = self.engine._forward_sparse_layer(5, lp_out_k)
            pred_v_k = baseline_v_k + refinement_v_k

            self.slot_previous_lp[k] = lp_out_k.clone()
            self.slot_queries[k] = pred_v_k.clone()
            self.slot_last_pix[k] = (
                l0_k.view(self.pixel_count, 2).sum(dim=1).clamp(0.0, 1.0)
            )
            self.slot_activity_ema[k] = 0.98 * self.slot_activity_ema[k] + 0.02 * float(
                l0_k.sum().item()
            )
            total_pred_v = total_pred_v + pred_v_k

            slot_records.append(
                CerebellarRecord(
                    frame=frame_flat,
                    velocity_l0=l0_k,
                    acceleration_l1=l1_k,
                    embedding_l2=l2_out_k,
                    granule_lg=lg_out_k,
                    purkinje_lp=lp_out_k,
                    predicted_velocity_l0=pred_v_k,
                    predicted_embedding_l2=predicted_l2_k,
                    feedback_lp=fb_k,
                    baseline_velocity_l0=baseline_v_k,
                    refinement_velocity_l0=refinement_v_k,
                )
            )

        return total_pred_v, slot_records, alpha

    def correct(
        self,
        total_pred_v: Tensor,
        slot_records: list[CerebellarRecord],
        alpha: Tensor,
        observed_next_velocity_l0: Tensor,
    ) -> float:
        """Route pixel error back through each slot weighted by its routing responsibility."""
        obs_v = observed_next_velocity_l0.to(self.device)
        total_error = self.engine._opponent_velocity_error(obs_v, total_pred_v)

        for k, rec in enumerate(slot_records):
            gate_l0 = alpha[k].repeat_interleave(2)
            slot_err = total_error * (0.2 + 0.8 * gate_l0)

            self.engine._update_bcm_activity(
                2, rec.embedding_l2, regulate_ais_threshold=True
            )
            self.engine._update_bcm_activity(
                3, rec.granule_lg, regulate_ais_threshold=True
            )
            self.engine._update_bcm_activity(
                4, rec.purkinje_lp, regulate_ais_threshold=True
            )
            self.engine._update_bcm_activity(
                5, rec.predicted_velocity_l0, regulate_ais_threshold=False
            )
            baseline_v = (
                rec.baseline_velocity_l0
                if rec.baseline_velocity_l0 is not None
                else torch.zeros_like(rec.predicted_velocity_l0)
            )
            self.engine._update_bcm_activity(
                7, baseline_v, regulate_ais_threshold=False
            )

            delta_l2_vel = self.engine._backout_source_error(
                7, rec.embedding_l2, baseline_v, slot_err
            )
            delta_lp = self.engine._backout_source_error(
                5,
                rec.purkinje_lp,
                rec.predicted_velocity_l0,
                slot_err,
                learning_rate_scale=0.5,
            )
            delta_lg = self.engine._backout_source_error(
                4, rec.granule_lg, rec.purkinje_lp, delta_lp
            )
            delta_l2_lg = self.engine._backout_source_error(
                3, rec.embedding_l2, rec.granule_lg, delta_lg
            )
            delta_l2 = delta_l2_vel + 0.2 * delta_l2_lg
            fb_k = rec.feedback_lp if rec.feedback_lp is not None else rec.purkinje_lp
            l2_source_k = torch.cat(
                [rec.velocity_l0, rec.acceleration_l1, fb_k.clamp(0.0, 1.0)]
            )
            self.engine._backout_source_error(
                2, l2_source_k, rec.embedding_l2, delta_l2
            )

        return float((obs_v - total_pred_v).square().mean().item())
