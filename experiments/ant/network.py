"""Parietal-cerebellar BILP network for MuJoCo Ant-v5 proprioceptive control."""

from __future__ import annotations

import math
from dataclasses import dataclass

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


@dataclass(frozen=True)
class AntForwardRecord:
    """Per-step activations, leaf predictions, and motor outputs."""

    obs_encoded: Tensor
    obs_unit: Tensor
    l0_residual: Tensor
    par1_source: Tensor
    par1_out: Tensor
    par2_source: Tensor
    par2_out: Tensor
    par3_source: Tensor
    par3_out: Tensor
    lg_source: Tensor
    lg_out: Tensor
    lp_source: Tensor
    lp_out: Tensor
    motor_source: Tensor
    motor_out: Tensor
    motor_noisy: Tensor
    motor_noise: Tensor
    torque_action: Tensor
    pred_source: Tensor
    pred_out: Tensor
    pred_delta: Tensor
    lg_pred_source: Tensor
    lg_pred_out: Tensor
    lg_pred_delta: Tensor
    value_source: Tensor
    value_out: Tensor
    value_scalar: float
    has_prev_step: bool


def _signed_from_paired(vec: Tensor) -> Tensor:
    """Convert interleaved [+, -] non-negative channels to signed [N//2]."""
    return vec[0::2] - vec[1::2]


def _paired_from_signed(vec: Tensor) -> Tensor:
    """Convert signed vector [N] to interleaved non-negative [+, -] channels [2N]."""
    out = torch.empty(vec.numel() * 2, dtype=vec.dtype, device=vec.device)
    out[0::2] = torch.relu(vec)
    out[1::2] = torch.relu(-vec)
    return out


class ParietalCerebellarAnt:
    """Local BILP circuit: Somatotopic/Parietal cortex -> Cerebellum -> Tonic Antagonists."""

    def __init__(
        self,
        *,
        obs_dim: int = 54,
        par1_size: int = 128,
        par2_size: int = 256,
        par3_size: int = 256,
        granule_size: int = 512,
        purkinje_size: int = 128,
        motor_size: int = 16,
        prediction_mode: str = "option_b",
        par2_connectivity: float = 0.25,
        granule_connectivity: float = 0.16,
        purkinje_connectivity: float = 0.25,
        use_golgi: bool = True,
        golgi_size: int = 32,
        golgi_decay: float = 0.5,
        leak_conductance: float = 1.0,
        reversal_scale: float = 2.0,
        lateral_gamma: float = 1.0,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 0.05,
        bias_integral_gain: float = 0.01,
        bias_integral_decay: float = 0.96,
        derivative_gain: float = 0.25,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 1.0,
        minimum_gain_ratio: float = 0.25,
        maximum_gain_ratio: float = 4.0,
        ou_alpha: float = 0.80,
        ou_sigma: float = 0.22,
        elig_decay: float = 0.85,
        td_gamma: float = 0.95,
        motor_gain: float = 0.20,
        energy_cocontract: float = 0.01,
        seed: int = 42,
    ) -> None:
        if prediction_mode not in ("option_a", "option_b"):
            raise ValueError(
                f"prediction_mode must be 'option_a' or 'option_b', got {prediction_mode!r}"
            )
        self.obs_dim = obs_dim
        self.unit_dim = obs_dim // 2
        self.par1_in_dim = obs_dim * 2  # 54 encoded + 54 paired L_par0 [Δpos±, Δvel±]
        self.pred_dim = obs_dim * 2  # Paired [Δŝ⁺, Δŝ⁻] for each of 54 encoded ch
        self.par1_size = par1_size
        self.par2_size = par2_size
        self.par3_size = par3_size
        self.lg_pred_dim = par3_size * 2  # Paired [ΔL_par3⁺, ΔL_par3⁻] residuals
        self.granule_size = granule_size
        self.purkinje_size = purkinje_size
        self.motor_size = motor_size
        self.prediction_mode = prediction_mode
        self.use_golgi = use_golgi
        self.golgi_size = golgi_size if use_golgi else 0
        self.golgi_decay = golgi_decay
        self.leak_conductance = leak_conductance
        self.reversal_scale = reversal_scale
        self.lateral_gamma = lateral_gamma
        self.weight_learning_rate = weight_learning_rate
        self.bias_proportional_gain = bias_proportional_gain
        self.bias_integral_gain = bias_integral_gain
        self.bias_integral_decay = bias_integral_decay
        self.derivative_gain = derivative_gain
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.minimum_gain_ratio = minimum_gain_ratio
        self.maximum_gain_ratio = maximum_gain_ratio
        self.ou_alpha = ou_alpha
        self.ou_sigma = ou_sigma
        self.elig_decay = elig_decay
        self.td_gamma = td_gamma
        self.motor_gain = motor_gain
        self.energy_cocontract = energy_cocontract
        self.seed = seed

        gen = torch.Generator().manual_seed(seed)
        self.generator = gen

        # L_par0: OpponentFeedbackLayer computing paired [Δpos±, Δvel±] (acceleration)
        self.l_par0 = OpponentFeedbackLayer(
            self.unit_dim,
            self.unit_dim,
            generator=gen,
            weight_low=1.0,
            weight_high=1.0,
            bias_low=0.0,
            bias_high=0.0,
            channel_local=True,
        )

        # 0: L_par1 (fully connected over 108-D encoded state + L_par0 residuals)
        self.l_par1 = SparseConnectionLayer(
            self.par1_in_dim,
            par1_size,
            generator=gen,
            weight_low=0.06,
            weight_high=0.18,
            bias_low=0.0,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )

        # 1: L_par2 (fully connected non-sparse parietal layer, col_size=8 lateral GABA_A)
        self.l_par2 = SparseConnectionLayer(
            par1_size,
            par2_size,
            generator=gen,
            weight_low=0.06,
            weight_high=0.18,
            bias_low=0.0,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )

        # 2: L_par3 (1-to-1 L_par2 + vertical ZOH L_motor[t-1] broadcast to every neuron)
        par3_src_size = par2_size + motor_size
        self.l_par3 = SparseConnectionLayer(
            par3_src_size,
            par3_size,
            generator=gen,
            weight_low=0.02,
            weight_high=0.05,
            bias_low=0.0,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        par3_keep = torch.zeros(par3_size * par3_src_size, dtype=torch.bool)
        for j in range(par3_size):
            row_start = j * par3_src_size
            par3_keep[row_start + (j % par2_size)] = True
            par3_keep[row_start + par2_size : row_start + par3_src_size] = True
        self.l_par3.filter_edges(par3_keep)

        # 3: L_g (Cerebellar granule: sparse L_par3 + vertical L_motor[t-1] + optional Golgi)
        lg_spatial_size = par3_size + motor_size
        lg_src_size = lg_spatial_size + self.golgi_size
        self.l_g = SparseConnectionLayer(
            lg_src_size,
            granule_size,
            generator=gen,
            weight_low=0.05,
            weight_high=0.16,
            bias_low=0.0,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        par3_coords = count_coordinates(par3_size, channels=8)
        lg_coords = count_coordinates(granule_size, channels=8)
        lg_par_mask = build_spatial_mask(
            par3_coords, lg_coords, granule_connectivity, sigma=0.25, generator=gen
        ).view(granule_size, par3_size)
        lg_keep = torch.zeros(granule_size * lg_src_size, dtype=torch.bool)
        lg_grid = lg_keep.view(granule_size, lg_src_size)
        lg_grid[:, :par3_size] = lg_par_mask
        lg_grid[:, par3_size:lg_spatial_size] = True  # vertical efference to granule
        if self.use_golgi:
            golgi_coords = count_coordinates(self.golgi_size, channels=1)
            golgi_mask = build_spatial_mask(
                golgi_coords, lg_coords, 0.25, sigma=0.25, generator=gen
            ).view(granule_size, self.golgi_size)
            lg_grid[:, lg_spatial_size:] = golgi_mask
            self.golgi_pool = (
                build_spatial_mask(
                    lg_coords, golgi_coords, 0.25, sigma=0.25, generator=gen
                )
                .view(self.golgi_size, granule_size)
                .to(torch.float32)
            )
            self.golgi_pool /= self.golgi_pool.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            self.golgi_pool = torch.zeros(0, granule_size)
        self.l_g.filter_edges(lg_keep)

        # Sign vector for l_g sources: excitatory L_par3 & L_motor, inhibitory Golgi
        lg_sign = torch.ones(lg_src_size, dtype=torch.float32)
        if self.use_golgi:
            lg_sign[lg_spatial_size:] = -1.0

        # 4: L_p (Purkinje microzones: 16 microzones x 8 cells; 100% inhibitory onto L_motor)
        self.l_p = SparseConnectionLayer(
            granule_size,
            purkinje_size,
            generator=gen,
            weight_low=0.05,
            weight_high=0.16,
            bias_low=0.0,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        lp_coords = count_coordinates(purkinje_size, channels=8)
        lp_mask = build_spatial_mask(
            lg_coords, lp_coords, purkinje_connectivity, sigma=0.25, generator=gen
        )
        self.l_p.filter_edges(lp_mask)

        # 5: L_motor (16 tonic antagonist channels; 8 Purkinje cells per motor microzone, 100% I)
        self.l_motor = SparseConnectionLayer(
            purkinje_size,
            motor_size,
            generator=gen,
            weight_low=0.05,
            weight_high=0.15,
            bias_low=0.0,
            bias_high=0.0,
            connectivity_ratio=1.0,
        )
        cells_per_mot = purkinje_size // motor_size
        mot_keep = torch.zeros(motor_size * purkinje_size, dtype=torch.bool)
        mot_grid = mot_keep.view(motor_size, purkinje_size)
        for m in range(motor_size):
            mot_grid[m, m * cells_per_mot : (m + 1) * cells_per_mot] = True
        self.l_motor.filter_edges(mot_keep)
        self.l_motor.bias.zero_()

        # 6: L_pred (108 paired [Δŝ⁺, Δŝ⁻] channels predicting next proprioception)
        pred_src_dim = (
            par3_size if prediction_mode == "option_a" else par3_size + motor_size
        )
        self.l_pred = SparseConnectionLayer(
            pred_src_dim,
            self.pred_dim,
            generator=gen,
            weight_low=0.02,
            weight_high=0.06,
            bias_low=0.0,
            bias_high=0.0,
            connectivity_ratio=1.0,
        )

        # 7: lg_pred (Granule predicts paired next-step change ΔL_par3⁺ / ΔL_par3⁻)
        lg_pred_src_dim = (
            granule_size if prediction_mode == "option_a" else granule_size + motor_size
        )
        self.lg_pred = SparseConnectionLayer(
            lg_pred_src_dim,
            self.lg_pred_dim,
            generator=gen,
            weight_low=0.02,
            weight_high=0.06,
            bias_low=0.0,
            bias_high=0.0,
            connectivity_ratio=0.35,
        )

        # 8: L_value (L_par3 -> paired [V⁺, V⁻])
        self.l_value = SparseConnectionLayer(
            par3_size,
            2,
            generator=gen,
            weight_low=0.01,
            weight_high=0.04,
            bias_low=0.0,
            bias_high=0.0,
            connectivity_ratio=1.0,
        )

        self.layers = [
            self.l_par1,  # 0
            self.l_par2,  # 1
            self.l_par3,  # 2
            self.l_g,  # 3
            self.l_p,  # 4
            self.l_motor,  # 5
            self.l_pred,  # 6
            self.lg_pred,  # 7
            self.l_value,  # 8
        ]
        self.layer_source_signs: list[Tensor | None] = [
            None,
            None,
            None,
            lg_sign,
            None,
            torch.full((purkinje_size,), -1.0),
            None,
            None,
            None,
        ]
        self.layer_wta_col_sizes: list[int | None] = [
            None,
            8,  # L_par2 minicolumns
            None,  # L_par3 preserves 1-to-1 L_par2 competition + efference mixing
            None,
            8,  # Purkinje microzones
            None,
            None,
            None,
            None,
        ]
        self.bias_controllers = [
            PICorrection(
                layer.weight.numel(),
                proportional_gain=bias_proportional_gain,
                integral_gain=bias_integral_gain,
                integral_decay=bias_integral_decay,
            )
            for layer in self.layers
        ]
        n = len(self.layers)
        self.recent_squared_activity = [
            torch.zeros(l.target_count) for l in self.layers
        ]
        self.target_squared_activity = [
            torch.zeros(l.target_count) for l in self.layers
        ]
        self.baseline_squared_activity = [
            torch.zeros(l.target_count) for l in self.layers
        ]
        self.neuron_bias_proportional_gain = [
            torch.full((l.target_count,), bias_proportional_gain) for l in self.layers
        ]
        self.ais_threshold = [torch.zeros(l.target_count) for l in self.layers]
        self.neuron_weight = [torch.ones(l.target_count) for l in self.layers]
        self.neuron_kp_w = [
            torch.full((l.target_count,), weight_learning_rate) for l in self.layers
        ]
        self.neuron_kp_b = [
            torch.full((l.target_count,), bias_proportional_gain) for l in self.layers
        ]
        self._prev_drive = [torch.zeros(l.target_count) for l in self.layers]

        # Short-term recurrent & trace buffers (reset on episode boundaries)
        self.prev_motor = torch.full((motor_size,), 0.5)
        self.golgi_state = torch.zeros(self.golgi_size)
        self.ou_noise = torch.zeros(motor_size)
        self.motor_elig = torch.zeros(motor_size)
        self.prev_obs = torch.zeros(obs_dim)
        self._sens_err_ema = torch.tensor(-1.0)
        self._integrals_advanced = False
        self._has_prev_step = False

    def reset_state(self) -> None:
        """Reset episode-level L_par0 ZOH, efference, Golgi, OU, and eligibility traces."""
        self.l_par0.reset_state()
        self.prev_motor.fill_(0.5)
        self.golgi_state.zero_()
        self.ou_noise.zero_()
        self.motor_elig.zero_()
        self.prev_obs.zero_()
        self._has_prev_step = False

    def _resting_potential(self, layer_index: int) -> float:
        return 1.0 if layer_index == 5 else 0.0

    def _zero_inhibitory_biases(self, layer_index: int) -> None:
        if layer_index == 5:
            self.l_motor.bias.zero_()
        elif layer_index == 3 and self.use_golgi:
            golgi_start = self.par3_size + self.motor_size
            self.l_g.bias[self.l_g.source_index >= golgi_start] = 0.0

    def _forward_layer(self, layer_index: int, source: Tensor) -> Tensor:
        out, _, _ = forward_sparse_layer(
            self.layers[layer_index],
            source,
            ais_threshold=self.ais_threshold[layer_index],
            neuron_weight=self.neuron_weight[layer_index],
            source_sign=self.layer_source_signs[layer_index],
            wta_column_size=self.layer_wta_col_sizes[layer_index],
            lateral_gamma=self.lateral_gamma,
            leak_conductance=self.leak_conductance,
            resting_potential=self._resting_potential(layer_index),
            excitatory_reversal=self.reversal_scale,
            inhibitory_reversal=-self.reversal_scale,
        )
        if layer_index == 5:
            return out.clamp(0.0, 1.0)
        return out

    def _update_bcm(
        self, layer_index: int, out: Tensor, *, regulate_bias: bool = True
    ) -> None:
        layer = self.layers[layer_index]
        mean_fan_in = max(1.0, layer.edge_count / max(layer.target_count, 1))
        use_ais = layer_index in (1, 3, 4)
        update_bcm_activity(
            layer,
            out,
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
            regulate_somatic_ais=use_ais,
            threshold_drift_gain=0.5 / math.sqrt(mean_fan_in),
            upper_rel_clamp=1.0,
        )
        self._zero_inhibitory_biases(layer_index)

    def _calibrate_layer_bcm(self, layer_index: int, outs: Tensor) -> None:
        calibrate_bcm_state(
            outs,
            recent_squared_activity=self.recent_squared_activity[layer_index],
            sliding_activity_threshold=self.target_squared_activity[layer_index],
            baseline_squared_activity=self.baseline_squared_activity[layer_index],
            neuron_bias_proportional_gain=self.neuron_bias_proportional_gain[
                layer_index
            ],
            bias_proportional_gain=self.bias_proportional_gain,
            min_floor_fraction=0.25,
            use_active_mean=True,
        )

    def _backout(
        self,
        layer_index: int,
        source: Tensor,
        target_error: Tensor,
        *,
        lr_scale: float = 1.0,
        compute_source_correction: bool = True,
    ) -> Tensor:
        prev = self._prev_drive[layer_index]
        damped = (
            target_error + self.derivative_gain * (target_error - prev)
            if self.derivative_gain > 0.0
            else target_error
        )
        self._prev_drive[layer_index] = 0.5 * prev + 0.5 * target_error.detach()
        res = backout_sparse_layer(
            self.layers[layer_index],
            self.bias_controllers[layer_index],
            source,
            damped,
            neuron_weight=self.neuron_weight[layer_index],
            source_sign=self.layer_source_signs[layer_index],
            neuron_dendritic_bias_gain=self.neuron_kp_b[layer_index],
            neuron_dendritic_weight_gain=self.neuron_kp_w[layer_index],
            bias_proportional_gain=self.bias_proportional_gain,
            weight_learning_rate=self.weight_learning_rate,
            minimum_weight=self.minimum_weight,
            maximum_weight=self.maximum_weight,
            learning_rate_scale=lr_scale,
            correction_gain_adaptation_rate=0.0,
            minimum_gain_ratio=self.minimum_gain_ratio,
            maximum_gain_ratio=self.maximum_gain_ratio,
            eligibility_mode="dendritic",
            normalization_mode="target_nlms",
            advance_cycle=False,
            compute_source_correction=compute_source_correction,
            leak_conductance=self.leak_conductance,
            resting_potential=self._resting_potential(layer_index),
            excitatory_reversal=self.reversal_scale,
            inhibitory_reversal=-self.reversal_scale,
        )
        self._zero_inhibitory_biases(layer_index)
        return res

    def _modulate_kp(
        self,
        layer_index: int,
        delta_da: float | Tensor,
        activity: Tensor,
        *,
        rate: float = 0.05,
    ) -> None:
        a_max = activity.max()
        gate = torch.where(
            a_max > 1e-8, activity / a_max.clamp_min(1e-8), torch.zeros_like(activity)
        )
        kp_w0 = self.weight_learning_rate
        kp_b0 = self.bias_proportional_gain
        self.neuron_kp_w[layer_index].add_(-rate * kp_w0 * delta_da * gate).clamp_(
            min=self.minimum_gain_ratio * kp_w0,
            max=self.maximum_gain_ratio * kp_w0,
        )
        self.neuron_kp_b[layer_index].add_(-rate * kp_b0 * delta_da * gate).clamp_(
            min=self.minimum_gain_ratio * kp_b0,
            max=self.maximum_gain_ratio * kp_b0,
        )

    def _rescale_layer_to_target(
        self,
        layer_index: int,
        samples: Tensor,
        *,
        target_mean: float = 0.35,
        min_active_frac: float = 0.15,
        max_weight_frac: float = 0.65,
    ) -> Tensor:
        """Rescale (weight, bias) until calm and active frames overcome Eq. 3.1 leak/GABA_A."""
        layer = self.layers[layer_index]
        for _ in range(16):
            outs = torch.stack([self._forward_layer(layer_index, x) for x in samples])
            pos = outs[outs > 0]
            per_frame_act = (outs > 0).to(torch.float32).mean(dim=1)
            q25_act = float(torch.quantile(per_frame_act, 0.25).item())
            w_max = max(float(layer.weight.max().item()), 1e-4)
            headroom = (max_weight_frac * self.maximum_weight) / w_max
            if headroom <= 1.001:
                return outs
            if pos.numel() == 0 or q25_act < min_active_frac:
                scale = min(1.8, headroom)
            else:
                cur_mean = max(float(pos.mean().item()), 1e-4)
                if cur_mean >= target_mean:
                    return outs
                scale = min(max(target_mean / cur_mean, 1.0), headroom)
            if scale <= 1.001:
                return outs
            layer.weight.mul_(scale)
            layer.bias.mul_(scale)
            self._zero_inhibitory_biases(layer_index)
        return torch.stack([self._forward_layer(layer_index, x) for x in samples])

    def calibrate(
        self,
        sample_obs: Tensor | list[Tensor],
        sample_unit: Tensor | list[Tensor] | None = None,
    ) -> None:
        """Homeostatic threshold & weight calibration on unlabeled Ant states."""
        obs_seq = (
            torch.stack(sample_obs) if isinstance(sample_obs, list) else sample_obs
        ).to(torch.float32)
        if sample_unit is None:
            unit_seq = 0.5 * (1.0 + (obs_seq[:, 0::2] - obs_seq[:, 1::2]))
        else:
            unit_seq = (
                torch.stack(sample_unit)
                if isinstance(sample_unit, list)
                else sample_unit
            ).to(torch.float32)

        self.l_par0.reset_state()
        self.l_par0.previous_feedback = unit_seq[0].clone()
        l0_res_list: list[Tensor] = []
        for u in unit_seq:
            l0_src = torch.cat([u, self.l_par0.previous_feedback])
            res, _ = self.l_par0.forward(l0_src)
            l0_res_list.append(res)
            self.l_par0.previous_feedback = self.l_par0.uninhibited_sensory_drive(
                l0_src
            ).clone()
        par1_ins = torch.cat([obs_seq, torch.stack(l0_res_list)], dim=1)

        # 0: L_par1 (keep calm upright states alive as well as high-velocity frames)
        self.l_par1.bias.copy_(self.l_par1.weight * 0.01)
        self.l_par1.normalize_active_fan_in(par1_ins, scale_fan_in=True)
        self.ais_threshold[0].zero_()
        par1_outs = self._rescale_layer_to_target(
            0, par1_ins, target_mean=0.45, min_active_frac=0.35, max_weight_frac=0.70
        )
        self._calibrate_layer_bcm(0, par1_outs)

        # 1: L_par2 (sparse local parietal movement-order layer + minicolumn GABA_A)
        self.l_par2.bias.copy_(self.l_par2.weight * 0.01)
        self.l_par2.normalize_active_fan_in(par1_outs, scale_fan_in=True)
        self.ais_threshold[1].zero_()
        par2_outs = self._rescale_layer_to_target(
            1, par1_outs, target_mean=0.40, min_active_frac=0.15, max_weight_frac=0.80
        )
        nz1 = par2_outs[par2_outs > 0]
        if nz1.numel() > 0:
            self.ais_threshold[1].fill_(float(torch.quantile(nz1, 0.15).item()))
        par2_outs = torch.stack([self._forward_layer(1, x) for x in par1_outs])
        if float((par2_outs > 0).to(torch.float32).mean(dim=1).min().item()) < 0.05:
            self.ais_threshold[1].zero_()
            par2_outs = torch.stack([self._forward_layer(1, x) for x in par1_outs])
        self._calibrate_layer_bcm(1, par2_outs)

        # 2: L_par3 (1-to-1 L_par2 + vertical motor efference, without swamping silent columns)
        tonic_mot = torch.full((obs_seq.shape[0], self.motor_size), 0.5)
        is_par3_par2 = self.l_par3.source_index < self.par2_size
        self.l_par3.weight[is_par3_par2] = 1.0
        self.l_par3.bias[is_par3_par2] = 0.0
        self.l_par3.weight[~is_par3_par2] = 0.04
        self.l_par3.bias[~is_par3_par2] = 0.022
        self.ais_threshold[2].zero_()
        par3_srcs = torch.cat([par2_outs, tonic_mot], dim=1)
        par3_outs = torch.stack([self._forward_layer(2, x) for x in par3_srcs])
        self._calibrate_layer_bcm(2, par3_outs)

        # 3: L_g (Sparse Marr-Albus cerebellar granule expansion)
        zero_golgi = torch.zeros(obs_seq.shape[0], self.golgi_size)
        lg_srcs = (
            torch.cat([par3_outs, tonic_mot, zero_golgi], dim=1)
            if self.use_golgi
            else torch.cat([par3_outs, tonic_mot], dim=1)
        )
        self.l_g.bias.copy_(self.l_g.weight * 0.02)
        self._zero_inhibitory_biases(3)
        self.l_g.normalize_active_fan_in(lg_srcs, scale_fan_in=True)
        is_lg_aux = self.l_g.source_index >= self.par3_size
        self.l_g.weight[is_lg_aux] *= 0.20
        self._zero_inhibitory_biases(3)
        self.ais_threshold[3].zero_()
        lg_outs = self._rescale_layer_to_target(
            3, lg_srcs, target_mean=0.35, min_active_frac=0.20, max_weight_frac=0.80
        )
        # Keep Golgi feedback weights gentle so delayed inhibition damps rather than oscillates
        if self.use_golgi:
            golgi_start = self.par3_size + self.motor_size
            is_golgi = self.l_g.source_index >= golgi_start
            self.l_g.weight[is_golgi] = self.l_g.weight[is_golgi].clamp(0.02, 0.08)
            self.l_g.bias[is_golgi] = 0.0
        nz_g = lg_outs[lg_outs > 0]
        if nz_g.numel() > 0:
            self.ais_threshold[3].fill_(float(torch.quantile(nz_g, 0.40).item()))
        lg_outs = torch.stack([self._forward_layer(3, x) for x in lg_srcs])
        if float((lg_outs > 0).to(torch.float32).mean(dim=1).min().item()) < 0.08:
            self.ais_threshold[3].mul_(0.4)
            lg_outs = torch.stack([self._forward_layer(3, x) for x in lg_srcs])
        self._calibrate_layer_bcm(3, lg_outs)

        # 4: L_p (Purkinje microzones)
        self.l_p.bias.copy_(self.l_p.weight * 0.01)
        self.l_p.normalize_active_fan_in(lg_outs, scale_fan_in=True)
        self.ais_threshold[4].zero_()
        lp_outs = self._rescale_layer_to_target(
            4, lg_outs, target_mean=0.35, min_active_frac=0.15, max_weight_frac=0.85
        )
        self._calibrate_layer_bcm(4, lp_outs)

        # 5: L_motor (Tonic antagonist disinhibition, b_ij == 0 locked)
        motor_w_scale = 0.8 * self.leak_conductance / (self.reversal_scale + 0.5)
        self.l_motor.normalize_active_fan_in(lp_outs, scale_fan_in=True)
        self.l_motor.weight.mul_(motor_w_scale)
        self.l_motor.bias.zero_()
        self.ais_threshold[5].zero_()
        motor_outs = torch.stack([self._forward_layer(5, x) for x in lp_outs])
        self._calibrate_layer_bcm(5, motor_outs)

        # 6: L_pred (quiet init)
        pred_srcs = (
            par3_outs
            if self.prediction_mode == "option_a"
            else torch.cat([par3_outs, motor_outs], dim=1)
        )
        self.l_pred.normalize_active_fan_in(pred_srcs, scale_fan_in=True)
        self.l_pred.weight.mul_(0.15)
        self.l_pred.bias.zero_()

        # 7: lg_pred (quiet init)
        lg_pred_srcs = (
            lg_outs
            if self.prediction_mode == "option_a"
            else torch.cat([lg_outs, motor_outs], dim=1)
        )
        self.lg_pred.normalize_active_fan_in(lg_pred_srcs, scale_fan_in=True)
        self.lg_pred.weight.mul_(0.15)
        self.lg_pred.bias.zero_()

        # 8: L_value
        self.l_value.normalize_active_fan_in(par3_outs, scale_fan_in=True)
        self.l_value.weight.mul_(0.10)
        self.l_value.bias.zero_()
        self.reset_state()

    def forward(
        self,
        obs_encoded: Tensor,
        obs_unit: Tensor | None = None,
        *,
        explore: bool = True,
        generator: torch.Generator | None = None,
    ) -> AntForwardRecord:
        """Stage 1: Motor action via ZOH L_motor[t-1]. Stage 2: Leaf predictors & TD value."""
        gen = self.generator if generator is None else generator
        obs_in = obs_encoded.to(torch.float32).flatten()
        if obs_unit is None:
            u_in = 0.5 * (1.0 + (obs_in[0::2] - obs_in[1::2]))
        else:
            u_in = obs_unit.to(torch.float32).flatten()
        if not self._has_prev_step:
            self.l_par0.previous_feedback = u_in.clone()

        l0_src = torch.cat([u_in, self.l_par0.previous_feedback])
        l0_res, _ = self.l_par0.forward(l0_src)
        self.l_par0.previous_feedback = self.l_par0.uninhibited_sensory_drive(
            l0_src
        ).clone()

        par1_src = torch.cat([obs_in, l0_res])
        par1_out = self._forward_layer(0, par1_src)
        par2_out = self._forward_layer(1, par1_out)

        par3_src = torch.cat([par2_out, self.prev_motor])
        par3_out = self._forward_layer(2, par3_src)

        lg_parts = [par3_out, self.prev_motor]
        if self.use_golgi:
            lg_parts.append(self.golgi_state)
        lg_src = torch.cat(lg_parts)
        lg_out = self._forward_layer(3, lg_src)

        lp_out = self._forward_layer(4, lg_out)
        motor_out = self._forward_layer(5, lp_out)

        if explore:
            eps = torch.randn(self.motor_size, generator=gen)
            self.ou_noise = self.ou_alpha * self.ou_noise + self.ou_sigma * eps
            motor_noisy = (motor_out + self.ou_noise).clamp(0.0, 1.0)
        else:
            motor_noisy = motor_out
        eff_noise = motor_noisy - motor_out
        torque = (motor_noisy[0::2] - motor_noisy[1::2]).clamp(-1.0, 1.0)

        # Stage 2 leaf heads (no cycle back into motor_out[t])
        pred_src = (
            par3_out
            if self.prediction_mode == "option_a"
            else torch.cat([par3_out, motor_noisy])
        )
        pred_out = self._forward_layer(6, pred_src)
        pred_delta = _signed_from_paired(pred_out)

        lg_pred_src = (
            lg_out
            if self.prediction_mode == "option_a"
            else torch.cat([lg_out, motor_noisy])
        )
        lg_pred_out = self._forward_layer(7, lg_pred_src)
        lg_pred_delta = _signed_from_paired(lg_pred_out)

        val_out = self._forward_layer(8, par3_out)
        val_scalar = float((val_out[0] - val_out[1]).item())

        has_prev = self._has_prev_step
        self.prev_motor = motor_noisy.detach().clone()
        if self.use_golgi:
            self.golgi_state = (
                self.golgi_decay * self.golgi_state + self.golgi_pool @ lg_out.detach()
            )
        self._has_prev_step = True

        return AntForwardRecord(
            obs_encoded=obs_in,
            obs_unit=u_in,
            l0_residual=l0_res,
            par1_source=par1_src,
            par1_out=par1_out,
            par2_source=par1_out,
            par2_out=par2_out,
            par3_source=par3_src,
            par3_out=par3_out,
            lg_source=lg_src,
            lg_out=lg_out,
            lp_source=lg_out,
            lp_out=lp_out,
            motor_source=lp_out,
            motor_out=motor_out,
            motor_noisy=motor_noisy,
            motor_noise=eff_noise,
            torque_action=torque,
            pred_source=pred_src,
            pred_out=pred_out,
            pred_delta=pred_delta,
            lg_pred_source=lg_pred_src,
            lg_pred_out=lg_pred_out,
            lg_pred_delta=lg_pred_delta,
            value_source=par3_out,
            value_out=val_out,
            value_scalar=val_scalar,
            has_prev_step=has_prev,
        )

    def _ensure_integrals(self) -> None:
        if not self._integrals_advanced:
            for c in self.bias_controllers:
                c.advance_cycle()
            self._integrals_advanced = True

    def correct_sensory(
        self, rec: AntForwardRecord, prev_rec: AntForwardRecord | None
    ) -> float:
        """Update cortical prediction, granule L_par3 prediction, and BCM homeostasis."""
        self._ensure_integrals()
        self._update_bcm(0, rec.par1_out, regulate_bias=False)
        self._update_bcm(1, rec.par2_out, regulate_bias=True)
        self._update_bcm(2, rec.par3_out, regulate_bias=False)
        self._update_bcm(3, rec.lg_out, regulate_bias=True)
        self._update_bcm(4, rec.lp_out, regulate_bias=True)
        self._update_bcm(5, rec.motor_out, regulate_bias=False)

        if prev_rec is None or not rec.has_prev_step:
            self.prev_obs = rec.obs_encoded.detach().clone()
            return 0.0

        true_delta = rec.obs_encoded - prev_rec.obs_encoded
        pred_mse = float((true_delta - prev_rec.pred_delta).square().mean().item())
        cur_err = torch.tensor(pred_mse, dtype=torch.float32)
        if float(self._sens_err_ema.item()) < 0.0:
            self._sens_err_ema.copy_(cur_err)
        else:
            delta_sens = (
                (self._sens_err_ema - cur_err) / (self._sens_err_ema + 1e-4)
            ).clamp(-1.0, 1.0)
            self._modulate_kp(0, delta_sens, prev_rec.par1_out, rate=0.04)
            self._modulate_kp(1, delta_sens, prev_rec.par2_out, rate=0.04)
            self._modulate_kp(6, delta_sens, prev_rec.pred_out, rate=0.04)
            self._sens_err_ema.mul_(0.95).add_(0.05 * cur_err)

        # Paired ON/OFF proprioceptive residual target
        target_pred = _paired_from_signed(true_delta)
        pred_err = target_pred - prev_rec.pred_out
        delta_pred_src = self._backout(
            6,
            prev_rec.pred_source,
            pred_err,
            lr_scale=1.0,
            compute_source_correction=True,
        )
        delta_par3 = delta_pred_src[: self.par3_size]
        delta_par3_src = self._backout(
            2,
            prev_rec.par3_source,
            delta_par3,
            lr_scale=0.5,
            compute_source_correction=True,
        )
        delta_par2 = delta_par3_src[: self.par2_size]
        delta_par1 = self._backout(
            1,
            prev_rec.par2_source,
            delta_par2,
            lr_scale=1.0,
            compute_source_correction=True,
        )
        self._backout(
            0,
            prev_rec.par1_source,
            delta_par1,
            lr_scale=1.0,
            compute_source_correction=False,
        )

        # Granule self-supervised paired [ΔL_par3⁺, ΔL_par3⁻] prediction
        true_lg_delta = rec.par3_out - prev_rec.par3_out
        target_lg_pred = _paired_from_signed(true_lg_delta)
        lg_pred_err = target_lg_pred - prev_rec.lg_pred_out
        delta_lg_pred_src = self._backout(
            7,
            prev_rec.lg_pred_source,
            lg_pred_err,
            lr_scale=1.0,
            compute_source_correction=True,
        )
        delta_lg = delta_lg_pred_src[: self.granule_size]
        self._backout(
            3,
            prev_rec.lg_source,
            0.25 * delta_lg,
            lr_scale=0.5,
            compute_source_correction=False,
        )
        self.prev_obs = rec.obs_encoded.detach().clone()
        return pred_mse

    @staticmethod
    def prioritized_reward(
        *,
        terminated: bool,
        torso_z: float,
        x_velocity: float,
        torque_action: Tensor,
    ) -> float:
        """Compute hierarchical survival > forward velocity > energy score."""
        if terminated:
            return -3.0 - 0.05 * float(torque_action.square().mean().item())
        tilt_pen = 0.5 * max(0.0, (0.35 - torso_z) / 0.15)
        fwd_term = 2.0 * max(-1.5, min(3.0, x_velocity))
        energy_pen = 0.05 * float(torque_action.square().mean().item())
        return -tilt_pen + fwd_term - energy_pen

    def correct_motor(
        self,
        rec: AntForwardRecord | None,
        prev_rec: AntForwardRecord,
        *,
        terminated: bool,
        torso_z: float,
        x_velocity: float,
    ) -> tuple[float, float]:
        """Update TD critic and 3-factor motor pathway (L_motor -> L_p -> L_g)."""
        self._ensure_integrals()
        r_prio = self.prioritized_reward(
            terminated=terminated,
            torso_z=torso_z,
            x_velocity=x_velocity,
            torque_action=prev_rec.torque_action,
        )
        v_next = 0.0 if (terminated or rec is None) else rec.value_scalar
        td_target = r_prio + self.td_gamma * v_next
        td_delta = td_target - prev_rec.value_scalar

        val_target = _paired_from_signed(torch.tensor([td_target]))
        val_err = (val_target - prev_rec.value_out).clamp(-2.0, 2.0)
        self._backout(
            8,
            prev_rec.value_source,
            val_err,
            lr_scale=0.5,
            compute_source_correction=False,
        )

        self.motor_elig = self.elig_decay * self.motor_elig + prev_rec.motor_noise
        # Local co-contraction penalty discourages saturating both Flexor & Extensor at 1.0
        pair_sum = prev_rec.motor_out[0::2] + prev_rec.motor_out[1::2]
        cocontract = (pair_sum - 1.0).clamp_min(0.0)
        cocontract_vec = torch.empty_like(prev_rec.motor_out)
        cocontract_vec[0::2] = cocontract
        cocontract_vec[1::2] = cocontract

        motor_corr = (
            self.motor_gain * td_delta * self.motor_elig
            - self.energy_cocontract * cocontract_vec
        ).clamp(-0.35, 0.35)

        da_signal = max(-1.0, min(1.0, td_delta / 1.5))
        self._modulate_kp(5, da_signal, prev_rec.motor_out, rate=0.05)
        self._modulate_kp(4, da_signal, prev_rec.lp_out, rate=0.05)

        delta_lp = self._backout(
            5,
            prev_rec.motor_source,
            motor_corr,
            lr_scale=1.0,
            compute_source_correction=True,
        )
        delta_lg = self._backout(
            4,
            prev_rec.lp_source,
            delta_lp,
            lr_scale=1.0,
            compute_source_correction=True,
        )
        self._backout(
            3,
            prev_rec.lg_source,
            0.25 * delta_lg,
            lr_scale=0.5,
            compute_source_correction=False,
        )
        if terminated:
            self.motor_elig.zero_()
        self._integrals_advanced = False
        return r_prio, td_delta
