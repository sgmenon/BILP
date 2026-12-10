"""Standalone Paper 1 controlled ablation suite and multi-seed Pong benchmark.

Implements all Paper 1 ablations across:
  - Section A: Moving Dot (1 hidden layer, 3 seeds x 10k steps)
  - Section B: Deep Moving Dot (2L & 3L credit assignment / conductance, 3 seeds x 10k steps)
  - Section C: 16x16 Pong (3 seeds x 15k steps, including online-SGD/Adam CNN V1 baselines)
  - Section D: Final Long-Running Pong V56 (5 seeds x 40k steps + 100-episode top-spawn eval)

Design rule: core modules (`experiments/moving_dot/deep.py`, `experiments/pong/network.py`,
`experiments/common/`) are NEVER modified or polluted with ablation flags. All structural
and algorithmic ablations live inside context-managed hooks in this standalone script.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

import experiments.common.adaptive_correction as ac_mod
import experiments.common.sparse_connections as sc_mod
import experiments.moving_dot.deep as md_deep_mod
import experiments.pong.network as pong_net_mod
from experiments.moving_dot.deep import DeepMovingDotPredictor
from experiments.moving_dot.shallow import (
    sample_trajectory,
    sample_transition,
)
from experiments.pong.env import Pong16x16
from experiments.pong.network import DirectFeedbackV1CerebellarPong
from experiments.pong.train_pong import (
    _interior_mse_and_rms_gain,
    evaluate_pong,
    render_pong_gif,
)

# -----------------------------------------------------------------------------
# Statistical formatting & incremental JSON checkpointing
# -----------------------------------------------------------------------------


def mean_std(values: list[float]) -> tuple[float, float]:
    """Return (mean, sample std) across seeds, ignoring NaNs safely."""
    clean = [v for v in values if not math.isnan(v) and not math.isinf(v)]
    if not clean:
        return float("nan"), float("nan")
    m = sum(clean) / len(clean)
    if len(clean) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in clean) / (len(clean) - 1)
    return m, math.sqrt(var)


def fmt_ms(values: list[float], fmt: str = ".2f", suffix: str = "") -> str:
    """Format values as `mean ± std` (with optional suffix)."""
    m, s = mean_std(values)
    if math.isnan(m):
        return "NaN"
    std_fmt = fmt.lstrip("+")
    return f"{m:{fmt}}{suffix} ± {s:{std_fmt}}{suffix}"


def _fmt_delta_pair(
    runs: list[dict[str, float]],
    ref_runs: list[dict[str, float]] | None,
    keys: tuple[str, ...],
    fmt: str = "+.1f",
    suffix: str = "",
) -> str:
    """Format `mean(ablation) - mean(reference)` across one or more metrics."""
    if ref_runs is None:
        return "Baseline"
    parts: list[str] = []
    for k in keys:
        m_val, _ = mean_std([r.get(k, float("nan")) for r in runs])
        m_ref, _ = mean_std([r.get(k, float("nan")) for r in ref_runs])
        if math.isnan(m_val) or math.isnan(m_ref):
            parts.append("--")
        else:
            parts.append(f"{(m_val - m_ref):{fmt}}{suffix}")
    return " / ".join(parts)


def _load_section_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"variants": {}}


def _save_section_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


# -----------------------------------------------------------------------------
# Context-managed monkey-patch hooks (zero pollution of core model code)
# -----------------------------------------------------------------------------


@contextlib.contextmanager
def patch_additive_integration(model: Any | None = None) -> Iterator[None]:
    """Replace Eq. 3.1 conductance integration + sensitivity with naive additive sums."""
    orig_sc_int = sc_mod.integrate_sparse_layer
    orig_sc_fwd = sc_mod.forward_sparse_layer
    orig_md_int = md_deep_mod.integrate_sparse_layer
    orig_pong_fwd = pong_net_mod.forward_sparse_layer
    orig_pong_backout = pong_net_mod.backout_sparse_layer
    orig_ac_backout = ac_mod.backout_sparse_layer
    orig_eff_sign = (
        getattr(model, "_effective_edge_sign", None) if model is not None else None
    )

    def additive_integrate(
        layer: sc_mod.SparseConnectionLayer,
        source: Tensor,
        *,
        edge_sign: Tensor | None = None,
        source_sign: Tensor | None = None,
        leak_conductance: float = 1.0,
        resting_potential: float | Tensor = 0.0,
        excitatory_reversal: float = 2.0,
        inhibitory_reversal: float = -2.0,
    ) -> tuple[Tensor, Tensor]:
        contribution = layer.edge_contribution(source)
        sign = layer.edge_sign(source_sign) if edge_sign is None else edge_sign
        u = resting_potential + layer.sum_by_target(sign * contribution)
        return u, contribution

    def additive_forward(
        layer: sc_mod.SparseConnectionLayer,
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
        integrated, contribution = additive_integrate(
            layer,
            source,
            edge_sign=edge_sign,
            source_sign=source_sign,
            leak_conductance=leak_conductance,
            resting_potential=resting_potential,
            excitatory_reversal=excitatory_reversal,
            inhibitory_reversal=inhibitory_reversal,
        )
        activated = (
            torch.relu(integrated - ais_threshold)
            if ais_threshold is not None
            else torch.relu(integrated)
        )
        target = activated if neuron_weight is None else neuron_weight * activated
        if (
            wta_neighbor_mask is not None
            or (wta_column_size is not None and wta_column_size > 1)
        ) and lateral_gamma > 0.0:
            nbr_mean = sc_mod.lateral_neighbor_mean(
                target,
                wta_neighbor_mask,
                column_size=wta_column_size,
            )
            u_lat = integrated - lateral_gamma * nbr_mean
            act_lat = (
                torch.relu(u_lat - ais_threshold)
                if ais_threshold is not None
                else torch.relu(u_lat)
            )
            target = act_lat if neuron_weight is None else neuron_weight * act_lat
        return target, contribution > 0, contribution

    def additive_backout_sparse_layer(
        layer: sc_mod.SparseConnectionLayer,
        controller: ac_mod.PICorrection,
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
    ) -> Tensor:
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

        src_idx_m = layer.source_index[active_idx]
        tgt_idx_m = layer.target_index[active_idx]
        src_m = source[src_idx_m]
        sign_m = edge_sign[active_idx]
        # Additive integration has constant unit signed sensitivity (no shunting attenuation)
        sig_m = sign_m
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
        if (
            neuron_dendritic_weight_gain is not None
            and correction_gain_adaptation_rate > 0
        ):
            norm_assigned_full = source.new_zeros(layer.weight.numel())
            norm_assigned_full[active_idx] = norm_assigned_m
            ac_mod.update_correction_gains(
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

        exc_m = sign_m > 0
        if torch.any(exc_m):
            exc_pos = torch.nonzero(exc_m, as_tuple=False).squeeze(-1)
            exc_idx = active_idx[exc_pos]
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
        if eligibility_mode == "source":
            final_pos = torch.arange(active_idx.numel(), device=source.device)
        else:
            b_m_new = layer.bias[active_idx]
            final_pos = torch.nonzero(
                (w_m * src_m - b_m_new) > 0, as_tuple=False
            ).squeeze(-1)

        if final_pos.numel() > 0:
            final_idx = active_idx[final_pos]
            if neuron_dendritic_weight_gain is not None:
                base_lr_f: Tensor | float = (
                    neuron_dendritic_weight_gain[tgt_idx_m[final_pos]]
                    * learning_rate_scale
                )
            else:
                base_lr_f = weight_learning_rate * learning_rate_scale
            norm_f = norm_m[final_pos] if isinstance(norm_m, Tensor) else norm_m
            req_upd = (
                (base_lr_f / norm_f)
                * sig_m[final_pos]
                * drive_m[final_pos]
                * src_m[final_pos]
            )
            w_f = w_m[final_pos].clone()
            bounded_upd = torch.where(
                (w_f >= maximum_weight) & (req_upd > 0),
                torch.zeros_like(req_upd),
                req_upd,
            )
            ac_mod.apply_soft_weight_update_(
                w_f,
                bounded_upd,
                minimum_weight=minimum_weight,
                maximum_weight=maximum_weight,
            )
            layer.weight[final_idx] = w_f

        if not compute_source_correction:
            return torch.zeros_like(source)

        w_updated_m = layer.weight[active_idx]
        source_correction_sum = torch.zeros_like(source)
        active_error_weight_sum = torch.zeros_like(source)
        has_error_m = (drive_m.abs() > 1e-6).to(source.dtype)
        source_correction_sum.index_add_(0, src_idx_m, assigned_m * w_updated_m)
        active_error_weight_sum.index_add_(0, src_idx_m, w_updated_m * has_error_m)
        mean_weight = layer.weight.mean().clamp_min(1e-4)
        source_correction = source_correction_sum / (
            active_error_weight_sum + mean_weight
        )
        return source_correction * (source > 0).to(source.dtype)

    sc_mod.integrate_sparse_layer = additive_integrate
    sc_mod.forward_sparse_layer = additive_forward
    md_deep_mod.integrate_sparse_layer = additive_integrate
    pong_net_mod.forward_sparse_layer = additive_forward
    pong_net_mod.backout_sparse_layer = additive_backout_sparse_layer
    ac_mod.backout_sparse_layer = additive_backout_sparse_layer
    if model is not None and hasattr(model, "_effective_edge_sign"):
        model._effective_edge_sign = lambda layer_index, source=None: model._edge_sign(
            layer_index
        )
    try:
        yield
    finally:
        sc_mod.integrate_sparse_layer = orig_sc_int
        sc_mod.forward_sparse_layer = orig_sc_fwd
        md_deep_mod.integrate_sparse_layer = orig_md_int
        pong_net_mod.forward_sparse_layer = orig_pong_fwd
        pong_net_mod.backout_sparse_layer = orig_pong_backout
        ac_mod.backout_sparse_layer = orig_ac_backout
        if model is not None and orig_eff_sign is not None:
            model._effective_edge_sign = orig_eff_sign


@contextlib.contextmanager
def patch_unlocked_gaba_md(model: DeepMovingDotPredictor) -> Iterator[None]:
    """Allow GABA_A inhibitory synapses to train dendritic biases b_{ij} in DeepMovingDotPredictor."""
    orig_zero_inh = model._zero_inhibitory_biases
    orig_update_layer = model._update_layer

    model._zero_inhibitory_biases = lambda layer_index=None: None  # type: ignore[assignment]

    def unlocked_update_layer(
        layer_index: int,
        source: Tensor,
        target_correction: Tensor,
        recorded_active: Tensor,
    ) -> Tensor:
        model._ensure_ais_state()
        layer = model.layers[layer_index]
        dendritic_plasticity = getattr(model, "dendritic_plasticity", True)
        if dendritic_plasticity and layer_index != model.output_layer_index:
            model.corrected_edges[layer_index] |= recorded_active & (
                target_correction[layer.target_index].abs() > 1e-8
            )
        edge_sign = model._effective_edge_sign(layer_index, source)
        model._ensure_bcm_state()
        neuron_bias_gain = model.neuron_bias_proportional_gain[layer_index]
        neuron_weight = model.neuron_weight[layer_index]
        drive_correction = target_correction / neuron_weight.clamp_min(
            torch.finfo(neuron_weight.dtype).eps
        )
        if getattr(model, "ais_activity_homeostasis", False):
            integrated, _ = model._integrated_drive(layer_index, source)
            recorded_ais_activation = torch.relu(
                integrated - model.ais_threshold[layer_index]
            )
            neuron_active = recorded_ais_activation > 0
            threshold_correction = torch.where(
                neuron_active
                & ~((model.ais_threshold[layer_index] <= 0) & (drive_correction > 0)),
                drive_correction,
                torch.zeros_like(drive_correction),
            )
            threshold_update = neuron_bias_gain * threshold_correction
            model.ais_threshold[layer_index].sub_(threshold_update)
            model.ais_threshold[layer_index].clamp_min_(0.0)

        edge_correction = (
            edge_sign * drive_correction[layer.target_index] * recorded_active
        )
        model._update_correction_gains(layer_index, edge_correction)
        if dendritic_plasticity:
            dendritic_bias_gain = model.neuron_dendritic_bias_gain[layer_index]
            if model.bias_proportional_gain > 0:
                proportional_scale = (
                    dendritic_bias_gain[layer.target_index]
                    / model.bias_proportional_gain
                )
            else:
                proportional_scale = 1.0
            # ABLATION: genuinely unlock GABA_A bias updates on ALL active synapses
            ordinary_bias_update = model.bias_controllers[layer_index].update(
                edge_correction,
                proportional_scale=proportional_scale,
            )
            layer.bias.sub_(ordinary_bias_update)
            layer.bias.clamp_(min=0.0)

        final_active = (layer.edge_contribution(source) > 0) & recorded_active
        dendritic_weight_gain = model.neuron_dendritic_weight_gain[layer_index]
        requested_weight_update = (
            dendritic_weight_gain[layer.target_index]
            * edge_sign
            * drive_correction[layer.target_index]
            * source[layer.source_index]
            * final_active
        )
        if not dendritic_plasticity:
            return requested_weight_update
        maximum_weight = getattr(model, "maximum_weight", 1.0)
        bounded_weight_update = torch.where(
            (layer.weight >= maximum_weight) & (requested_weight_update > 0),
            torch.zeros_like(requested_weight_update),
            requested_weight_update,
        )
        previous_weight = layer.weight.clone()
        ac_mod.apply_soft_weight_update_(
            layer.weight,
            bounded_weight_update,
            minimum_weight=model.minimum_weight,
            maximum_weight=maximum_weight,
        )
        applied_weight_update = layer.weight - previous_weight
        if getattr(model, "plasticity_replay_signal", "requested") == "requested":
            return requested_weight_update
        return applied_weight_update

    model._update_layer = unlocked_update_layer  # type: ignore[assignment]
    try:
        yield
    finally:
        model._zero_inhibitory_biases = orig_zero_inh  # type: ignore[assignment]
        model._update_layer = orig_update_layer  # type: ignore[assignment]


@contextlib.contextmanager
def patch_unlocked_gaba_pong(model: DirectFeedbackV1CerebellarPong) -> Iterator[None]:
    """Allow GABA_A inhibitory synapses in Pong to update dendritic biases b_{ij}."""
    orig_zero = model._zero_inhibitory_biases
    orig_pong_backout = pong_net_mod.backout_sparse_layer
    model._zero_inhibitory_biases = lambda layer_index=None: None  # type: ignore[assignment]

    def unlocked_backout_sparse_layer(
        layer: sc_mod.SparseConnectionLayer,
        controller: ac_mod.PICorrection,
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
    ) -> Tensor:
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
        if (
            neuron_dendritic_weight_gain is not None
            and correction_gain_adaptation_rate > 0
        ):
            norm_assigned_full = source.new_zeros(layer.weight.numel())
            norm_assigned_full[active_idx] = norm_assigned_m
            ac_mod.update_correction_gains(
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

        # ABLATION: unlock GABA_A bias updates by updating ALL active edges regardless of sign_m
        if bias_proportional_gain > 0:
            prop_scale_all: Tensor | float = neuron_dendritic_bias_gain[
                tgt_idx_m
            ] / max(bias_proportional_gain, 1e-12)
        else:
            prop_scale_all = 1.0
        deltas_all = controller.update_indexed(
            active_idx,
            norm_assigned_m,
            proportional_scale=prop_scale_all,
        )
        layer.bias[active_idx] = (layer.bias[active_idx] - deltas_all).clamp_min(0.0)
        if advance_cycle:
            controller.advance_cycle()

        w_m = layer.weight[active_idx]
        if eligibility_mode == "source":
            final_pos = torch.arange(active_idx.numel(), device=source.device)
        else:
            b_m_new = layer.bias[active_idx]
            final_pos = torch.nonzero(
                (w_m * src_m - b_m_new) > 0, as_tuple=False
            ).squeeze(-1)

        if final_pos.numel() > 0:
            final_idx = active_idx[final_pos]
            if neuron_dendritic_weight_gain is not None:
                base_lr_f: Tensor | float = (
                    neuron_dendritic_weight_gain[tgt_idx_m[final_pos]]
                    * learning_rate_scale
                )
            else:
                base_lr_f = weight_learning_rate * learning_rate_scale
            norm_f = norm_m[final_pos] if isinstance(norm_m, Tensor) else norm_m
            req_upd = (
                (base_lr_f / norm_f)
                * sig_m[final_pos]
                * drive_m[final_pos]
                * src_m[final_pos]
            )
            w_f = w_m[final_pos].clone()
            bounded_upd = torch.where(
                (w_f >= maximum_weight) & (req_upd > 0),
                torch.zeros_like(req_upd),
                req_upd,
            )
            ac_mod.apply_soft_weight_update_(
                w_f,
                bounded_upd,
                minimum_weight=minimum_weight,
                maximum_weight=maximum_weight,
            )
            layer.weight[final_idx] = w_f

        if not compute_source_correction:
            return torch.zeros_like(source)

        w_updated_m = layer.weight[active_idx]
        source_correction_sum = torch.zeros_like(source)
        active_error_weight_sum = torch.zeros_like(source)
        has_error_m = (drive_m.abs() > 1e-6).to(source.dtype)
        source_correction_sum.index_add_(0, src_idx_m, assigned_m * w_updated_m)
        active_error_weight_sum.index_add_(0, src_idx_m, w_updated_m * has_error_m)
        mean_weight = layer.weight.mean().clamp_min(1e-4)
        source_correction = source_correction_sum / (
            active_error_weight_sum + mean_weight
        )
        return source_correction * (source > 0).to(source.dtype)

    pong_net_mod.backout_sparse_layer = unlocked_backout_sparse_layer
    try:
        yield
    finally:
        model._zero_inhibitory_biases = orig_zero  # type: ignore[assignment]
        pong_net_mod.backout_sparse_layer = orig_pong_backout


@contextlib.contextmanager
def patch_no_synaptic_bias(model: Any) -> Iterator[None]:
    """Force all synaptic biases b_{ij} == 0 throughout training."""
    for layer in model.layers:
        layer.bias.zero_()
    if hasattr(model, "_update_layer"):
        orig_update = model._update_layer

        def wrapped_update(layer_index: int, *args: Any, **kwargs: Any) -> Any:
            res = orig_update(layer_index, *args, **kwargs)
            model.layers[layer_index].bias.zero_()
            return res

        model._update_layer = wrapped_update
        try:
            yield
        finally:
            model._update_layer = orig_update
    else:
        orig_backout = model._backout_layer
        orig_homeo = model._update_ema_homeostasis

        def wrapped_backout(layer_index: int, *args: Any, **kwargs: Any) -> Any:
            res = orig_backout(layer_index, *args, **kwargs)
            model.layers[layer_index].bias.zero_()
            return res

        def wrapped_homeo(layer_index: int, *args: Any, **kwargs: Any) -> Any:
            res = orig_homeo(layer_index, *args, **kwargs)
            model.layers[layer_index].bias.zero_()
            return res

        model._backout_layer = wrapped_backout
        model._update_ema_homeostasis = wrapped_homeo
        try:
            yield
        finally:
            model._backout_layer = orig_backout
            model._update_ema_homeostasis = orig_homeo


@contextlib.contextmanager
def patch_inactive_edge_updates(model: DeepMovingDotPredictor) -> Iterator[None]:
    """Update ALL edges unconditionally, removing g_{ij} > 0 eligibility gating."""
    orig_update = model._update_layer

    def unfiltered_update(
        layer_index: int,
        source: Tensor,
        target_correction: Tensor,
        recorded_active: Tensor,
    ) -> Tensor:
        all_edges = torch.ones_like(recorded_active, dtype=torch.bool)
        model._ensure_ais_state()
        layer = model.layers[layer_index]
        edge_sign = model._effective_edge_sign(layer_index, source)
        model._ensure_bcm_state()
        neuron_bias_gain = model.neuron_bias_proportional_gain[layer_index]
        neuron_weight = model.neuron_weight[layer_index]
        drive_correction = target_correction / neuron_weight.clamp_min(
            torch.finfo(neuron_weight.dtype).eps
        )
        if getattr(model, "ais_activity_homeostasis", False):
            integrated, _ = model._integrated_drive(layer_index, source)
            recorded_ais_activation = torch.relu(
                integrated - model.ais_threshold[layer_index]
            )
            threshold_correction = torch.where(
                (recorded_ais_activation > 0)
                & ~((model.ais_threshold[layer_index] <= 0) & (drive_correction > 0)),
                drive_correction,
                torch.zeros_like(drive_correction),
            )
            model.ais_threshold[layer_index].sub_(
                neuron_bias_gain * threshold_correction
            ).clamp_min_(0.0)

        edge_correction = edge_sign * drive_correction[layer.target_index]
        model._update_correction_gains(layer_index, edge_correction)
        raw_edge_sign = model._edge_sign(layer_index)
        exc_mask = raw_edge_sign > 0
        dendritic_bias_gain = model.neuron_dendritic_bias_gain[layer_index]
        prop_scale = (
            dendritic_bias_gain[layer.target_index] / model.bias_proportional_gain
            if model.bias_proportional_gain > 0
            else 1.0
        )
        ord_upd = (
            model.bias_controllers[layer_index].update(
                edge_correction * exc_mask,
                proportional_scale=prop_scale,
            )
            * exc_mask
        )
        layer.bias.sub_(ord_upd).clamp_(min=0.0).masked_fill_(~exc_mask, 0.0)

        dendritic_weight_gain = model.neuron_dendritic_weight_gain[layer_index]
        req_upd = (
            dendritic_weight_gain[layer.target_index]
            * edge_sign
            * drive_correction[layer.target_index]
            * source[layer.source_index]
            * all_edges
        )
        max_w = getattr(model, "maximum_weight", 1.0)
        bounded_upd = torch.where(
            (layer.weight >= max_w) & (req_upd > 0),
            torch.zeros_like(req_upd),
            req_upd,
        )
        ac_mod.apply_soft_weight_update_(
            layer.weight,
            bounded_upd,
            minimum_weight=model.minimum_weight,
            maximum_weight=max_w,
        )
        return req_upd

    model._update_layer = unfiltered_update  # type: ignore[assignment]
    try:
        yield
    finally:
        model._update_layer = orig_update  # type: ignore[assignment]


@contextlib.contextmanager
def patch_naive_inverse_replay(model: DeepMovingDotPredictor) -> Iterator[None]:
    """Replace plasticity-replay credit assignment with naive 1/w unweighted inversion."""
    orig_correct = model.correct

    def naive_correct(record: Any, target_delta: Tensor) -> Tensor:
        model._ensure_integrals_advanced()
        model._update_bcm_activity(record)
        flat_target = target_delta.flatten()
        error = flat_target - record.predicted_delta.flatten()
        pred_pairs = record.output.view(-1, 2)
        output_correction = torch.stack(
            [
                torch.relu(flat_target) - pred_pairs[:, 0],
                torch.relu(-flat_target) - pred_pairs[:, 1],
            ],
            dim=1,
        ).flatten()
        output_index = model.output_layer_index
        last_source = record.layer_source[output_index]
        model._update_layer(
            output_index,
            last_source,
            output_correction,
            record.edge_active[output_index],
        )

        # Propagate naive target_correction * w / (w + eps) across all edges (ignoring q_{ij} > 0 and Δw)
        out_layer = model.layers[output_index]
        out_edge_corr = output_correction[
            out_layer.target_index
        ] * model._effective_edge_sign(output_index, last_source)
        hid_sum = last_source.new_zeros(out_layer.source_count)
        hid_sum.scatter_add_(
            0, out_layer.source_index, out_edge_corr / out_layer.weight.clamp_min(1e-2)
        )
        hid_cnt = last_source.new_zeros(out_layer.source_count)
        hid_cnt.scatter_add_(0, out_layer.source_index, torch.ones_like(out_edge_corr))
        hidden_correction = hid_sum / hid_cnt.clamp_min(1.0)

        propagated_corr: Tensor | None = hidden_correction
        for stage in reversed(range(model.hidden_layer_count)):
            layer_index = model.hidden_layer_indices[stage]
            recorded_hidden = record.hidden[stage]
            recorded_target = model._recorded_target(record, layer_index)
            target_corr = (
                propagated_corr
                if propagated_corr is not None
                else torch.zeros_like(recorded_hidden)
            )
            desired_hidden = recorded_hidden + target_corr
            model._update_layer(
                layer_index,
                model._recorded_source(record, layer_index),
                desired_hidden - recorded_target,
                record.edge_active[layer_index],
            )
            if stage > 0:
                layer = model.layers[layer_index]
                src = model._recorded_source(record, layer_index)
                e_corr = target_corr[layer.target_index] * model._effective_edge_sign(
                    layer_index, src
                )
                s_sum = src.new_zeros(layer.source_count)
                s_cnt = src.new_zeros(layer.source_count)
                # Naive 1/w inversion across ALL edges without eligibility or plasticity proxy
                s_sum.scatter_add_(
                    0, layer.source_index, e_corr / layer.weight.clamp_min(1e-2)
                )
                s_cnt.scatter_add_(0, layer.source_index, torch.ones_like(e_corr))
                propagated_corr = s_sum / s_cnt.clamp_min(1.0)
        return error.square().mean()

    model.correct = naive_correct  # type: ignore[assignment]
    try:
        yield
    finally:
        model.correct = orig_correct  # type: ignore[assignment]


@contextlib.contextmanager
def patch_net_diff_on_off(model: Any) -> Iterator[None]:
    """Replace rectified per-channel ON/OFF targets with legacy net-difference [e, -e]."""
    if isinstance(model, DeepMovingDotPredictor):
        orig_correct = model.correct

        def legacy_md_correct(record: Any, target_delta: Tensor) -> Tensor:
            model._ensure_integrals_advanced()
            model._update_bcm_activity(record)
            flat_target = target_delta.flatten()
            error = flat_target - record.predicted_delta.flatten()
            output_correction = torch.stack([error, -error], dim=1).flatten()
            output_index = model.output_layer_index
            last_source = record.layer_source[output_index]
            model._update_layer(
                output_index,
                last_source,
                output_correction,
                record.edge_active[output_index],
            )
            output_layer = model.layers[output_index]
            output_edge_correction = (
                output_correction[output_layer.target_index]
                * model._effective_edge_sign(output_index, last_source)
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

            propagated: Tensor | None = None
            for stage in reversed(range(model.hidden_layer_count)):
                layer_index = model.hidden_layer_indices[stage]
                recorded_hidden = record.hidden[stage]
                reqs = []
                if stage == model.hidden_layer_count - 1:
                    reqs.append(hidden_correction)
                if propagated is not None:
                    reqs.append(propagated - recorded_hidden)
                combined_corr = torch.stack(reqs).mean(dim=0)
                desired_hidden = recorded_hidden + combined_corr
                recorded_target = model._recorded_target(record, layer_index)
                requested_weight_update = None
                if model.update_hidden:
                    requested_weight_update = model._update_layer(
                        layer_index,
                        model._recorded_source(record, layer_index),
                        desired_hidden - recorded_target,
                        record.edge_active[layer_index],
                    )
                if stage > 0:
                    rec_src = model._recorded_source(record, layer_index)
                    if requested_weight_update is not None:
                        propagated = model._source_request_from_plasticity(
                            layer_index, rec_src, requested_weight_update
                        )
                    else:
                        propagated = rec_src
            return error.square().mean()

        model.correct = legacy_md_correct  # type: ignore[assignment]
        try:
            yield
        finally:
            model.correct = orig_correct  # type: ignore[assignment]
    else:
        # Pong: intercept v1_pred_err in correct() using net difference [e, -e]
        orig_backout = model._backout_layer

        def net_diff_backout(
            layer_index: int,
            source: Tensor,
            target: Tensor,
            target_error: Tensor,
            *,
            learning_rate_scale: float = 1.0,
        ) -> Tensor:
            if layer_index == 2:
                # Reconstruct signed net error (target_error was [relu(d)-p+, relu(-d)-p-])
                # Actually compute signed e = (relu(d)-relu(-d)) - (p+ - p-) = err_pos - err_neg!
                pairs = target_error.view(-1, 2)
                e_signed = pairs[:, 0] - pairs[:, 1]
                target_error = torch.stack([e_signed, -e_signed], dim=1).flatten()
            return orig_backout(
                layer_index,
                source,
                target,
                target_error,
                learning_rate_scale=learning_rate_scale,
            )

        model._backout_layer = net_diff_backout  # type: ignore[assignment]
        try:
            yield
        finally:
            model._backout_layer = orig_backout  # type: ignore[assignment]


@contextlib.contextmanager
def patch_wta_mode(mode: str) -> Iterator[None]:
    """Switch lateral competition between lateral_gaba, softmax, hard_argmax, and none."""
    if mode in ("lateral_gaba", "gaba_lat_1.0"):
        yield
        return
    orig_sc_fwd = sc_mod.forward_sparse_layer
    orig_pong_fwd = pong_net_mod.forward_sparse_layer
    orig_sc_wta = sc_mod.apply_wta

    def hard_argmax_wta(
        activations: Tensor,
        neighbor_mask: Tensor | None,
        *,
        column_size: int | None = None,
        beta: float = 4.0,
    ) -> Tensor:
        if column_size is not None and column_size > 1:
            col = activations.view(-1, column_size)
            tie = torch.arange(column_size, dtype=col.dtype, device=col.device) * 1e-9
            winners = (col - tie.unsqueeze(0)).argmax(dim=1)
            mask = torch.zeros_like(col, dtype=torch.bool)
            mask.scatter_(1, winners.unsqueeze(1), True)
            mask &= col > 0
            return torch.where(mask, col, torch.zeros_like(col)).reshape_as(activations)
        if neighbor_mask is None:
            return activations
        n = activations.numel()
        tie = torch.arange(n, dtype=activations.dtype, device=activations.device) * 1e-9
        score = activations - tie
        nbr_score = torch.where(
            neighbor_mask,
            score.unsqueeze(0),
            torch.full(
                (n, n), -1e9, dtype=activations.dtype, device=activations.device
            ),
        )
        max_nbr = nbr_score.max(dim=1).values
        return torch.where(
            (activations > 0) & (score > max_nbr),
            activations,
            torch.zeros_like(activations),
        )

    def no_wta(
        activations: Tensor,
        neighbor_mask: Tensor | None,
        *,
        column_size: int | None = None,
        beta: float = 4.0,
    ) -> Tensor:
        return activations

    wta_fn = (
        orig_sc_wta
        if mode == "softmax"
        else (hard_argmax_wta if mode == "hard_argmax" else no_wta)
    )

    def wta_fwd(
        layer: sc_mod.SparseConnectionLayer,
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
        integrated, contribution = sc_mod.integrate_sparse_layer(
            layer,
            source,
            edge_sign=edge_sign,
            source_sign=source_sign,
            leak_conductance=leak_conductance,
            resting_potential=resting_potential,
            excitatory_reversal=excitatory_reversal,
            inhibitory_reversal=inhibitory_reversal,
        )
        activated = (
            torch.relu(integrated - ais_threshold)
            if ais_threshold is not None
            else torch.relu(integrated)
        )
        target = activated if neuron_weight is None else neuron_weight * activated
        if wta_neighbor_mask is not None or (
            wta_column_size is not None and wta_column_size > 1
        ):
            target = wta_fn(
                target,
                wta_neighbor_mask,
                column_size=wta_column_size,
                beta=wta_beta,
            )
        return target, contribution > 0, contribution

    sc_mod.apply_wta = wta_fn
    sc_mod.forward_sparse_layer = wta_fwd
    pong_net_mod.forward_sparse_layer = wta_fwd
    try:
        yield
    finally:
        sc_mod.apply_wta = orig_sc_wta
        sc_mod.forward_sparse_layer = orig_sc_fwd
        pong_net_mod.forward_sparse_layer = orig_pong_fwd


@contextlib.contextmanager
def patch_lateral_gaba_wta(gamma: float) -> Iterator[None]:
    """Replace apply_wta softmax with Eq. 3.1 hyperpolarizing lateral GABA_A conductance."""
    orig_sc_fwd = sc_mod.forward_sparse_layer
    orig_pong_fwd = pong_net_mod.forward_sparse_layer

    def gaba_fwd(
        layer: sc_mod.SparseConnectionLayer,
        source: Tensor,
        *,
        ais_threshold: Tensor | None = None,
        neuron_weight: Tensor | None = None,
        edge_sign: Tensor | None = None,
        source_sign: Tensor | None = None,
        wta_neighbor_mask: Tensor | None = None,
        wta_column_size: int | None = None,
        wta_beta: float = 4.0,
        leak_conductance: float = 1.0,
        resting_potential: float | Tensor = 0.0,
        excitatory_reversal: float = 2.0,
        inhibitory_reversal: float = -2.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        integrated, contribution = sc_mod.integrate_sparse_layer(
            layer,
            source,
            edge_sign=edge_sign,
            source_sign=source_sign,
            leak_conductance=leak_conductance,
            resting_potential=resting_potential,
            excitatory_reversal=excitatory_reversal,
            inhibitory_reversal=inhibitory_reversal,
        )
        activated = (
            torch.relu(integrated - ais_threshold)
            if ais_threshold is not None
            else torch.relu(integrated)
        )
        y0 = activated if neuron_weight is None else neuron_weight * activated
        has_col = wta_column_size is not None and wta_column_size > 1
        if not has_col and wta_neighbor_mask is None:
            return y0, contribution > 0, contribution

        if has_col:
            col = y0.view(-1, wta_column_size)
            nbr_mean = (
                (col.sum(dim=1, keepdim=True) - col) / max(1, wta_column_size - 1)
            ).reshape_as(y0)
        else:
            mask_f = wta_neighbor_mask.to(dtype=y0.dtype)
            nbr_mean = (mask_f @ y0) / mask_f.sum(dim=1).clamp_min(1.0)

        g_lat = gamma * nbr_mean
        g_sum = layer.sum_by_target(contribution)
        denom0 = (leak_conductance + g_sum).clamp_min(1e-12)
        num0 = integrated * denom0
        u_lat = (num0 + inhibitory_reversal * g_lat) / (denom0 + g_lat).clamp_min(1e-12)
        act_lat = (
            torch.relu(u_lat - ais_threshold)
            if ais_threshold is not None
            else torch.relu(u_lat)
        )
        target = act_lat if neuron_weight is None else neuron_weight * act_lat
        return target, contribution > 0, contribution

    sc_mod.forward_sparse_layer = gaba_fwd
    pong_net_mod.forward_sparse_layer = gaba_fwd
    try:
        yield
    finally:
        sc_mod.forward_sparse_layer = orig_sc_fwd
        pong_net_mod.forward_sparse_layer = orig_pong_fwd


@contextlib.contextmanager
def patch_md_dopamine_kp(
    model: DeepMovingDotPredictor, *, rate: float = 0.02
) -> Iterator[None]:
    """Modulate per-neuron Kp in Moving Dot using scalar prediction surprise (dopamine)."""
    model.correction_gain_adaptation_rate = 0.0
    model._ensure_correction_gain_state()
    orig_correct = model.correct
    vis_ema = [-1.0]

    def da_correct(record: Any, target_delta: Tensor) -> Tensor:
        loss = orig_correct(record, target_delta)
        cur_err = float(loss.item())
        if vis_ema[0] < 0:
            vis_ema[0] = cur_err
            delta_da = 0.0
        else:
            delta_da = max(-1.0, min(1.0, (vis_ema[0] - cur_err) / (vis_ema[0] + 1e-4)))
            vis_ema[0] = 0.98 * vis_ema[0] + 0.02 * cur_err
        for layer_idx, act in enumerate(record.layer_target):
            a_max = float(act.max().item())
            if a_max <= 1e-8:
                continue
            gate = act / a_max
            kp_w0 = model.weight_learning_rate
            kp_b0 = model.bias_proportional_gain
            model.neuron_dendritic_weight_gain[layer_idx].add_(
                -rate * kp_w0 * delta_da * gate
            ).clamp_(
                min=model.minimum_dendritic_gain_ratio * kp_w0,
                max=model.maximum_dendritic_gain_ratio * kp_w0,
            )
            model.neuron_dendritic_bias_gain[layer_idx].add_(
                -rate * kp_b0 * delta_da * gate
            ).clamp_(
                min=model.minimum_dendritic_gain_ratio * kp_b0,
                max=model.maximum_dendritic_gain_ratio * kp_b0,
            )
        return loss

    model.correct = da_correct  # type: ignore[assignment]
    try:
        yield
    finally:
        model.correct = orig_correct  # type: ignore[assignment]


@contextlib.contextmanager
def patch_lmotor_softmax(model: DirectFeedbackV1CerebellarPong) -> Iterator[None]:
    """Apply smooth stellate masked-softmax WTA to L_motor [Left, Right] output."""
    orig_fwd = model._forward_sparse_layer

    def wrapped_fwd(layer_index: int, source: Tensor) -> Tensor:
        target = orig_fwd(layer_index, source)
        if layer_index == model.motor_idx:
            target = sc_mod.apply_wta(
                target,
                None,
                column_size=model.motor_size,
                beta=4.0,
            )
        return target

    model._forward_sparse_layer = wrapped_fwd  # type: ignore[assignment]
    try:
        yield
    finally:
        model._forward_sparse_layer = orig_fwd  # type: ignore[assignment]


@contextlib.contextmanager
def patch_pong_kp_mode(
    model: DirectFeedbackV1CerebellarPong, mode: str
) -> Iterator[None]:
    """Switch Pong Kp adaptation between outcome-dopamine, cosine persistence, and fixed."""
    if mode == "dopamine":
        yield
        return
    orig_mod = model._modulate_kp_from_dopamine
    orig_rate = model.correction_gain_adaptation_rate
    model._modulate_kp_from_dopamine = lambda *a, **kw: None  # type: ignore[assignment]
    model.correction_gain_adaptation_rate = 0.05 if mode == "cosine" else 0.0
    try:
        yield
    finally:
        model._modulate_kp_from_dopamine = orig_mod  # type: ignore[assignment]
        model.correction_gain_adaptation_rate = orig_rate


# -----------------------------------------------------------------------------
# Section A & B: Moving Dot runners
# -----------------------------------------------------------------------------


def _noisy_frame(
    frame: Tensor,
    noise_gen: torch.Generator,
    noise_std: float,
    bias_offset: float,
) -> Tensor:
    if noise_std <= 0.0 and bias_offset == 0.0:
        return frame
    noise = torch.randn(frame.shape, generator=noise_gen) * noise_std
    return (frame + bias_offset + noise).clamp(0.0, 1.0)


def _train_moving_dot_variant(
    variant_id: str,
    *,
    seed: int,
    observations: int,
    hidden_layer_count: int = 1,
    hidden_size: int = 256,
    hidden_spatial_sides: tuple[int, ...] | None = None,
    use_2d_retinotopic: bool = True,
    local_connectivity_fraction: float = 0.35,
    local_connectivity_sigma: float | None = 0.35,
    local_connectivity_scope: str = "all",
    inhibitory_fraction: float = 0.06,
    update_hidden: bool = True,
    ais_activity_homeostasis: bool = True,
    bias_proportional_gain: float = 1.5e-3,
    bias_integral_gain: float = 1.5e-4,
    correction_gain_adaptation_rate: float = 0.0,
    dopamine_kp: bool = True,
    additive: bool = False,
    unlocked_gaba: bool = False,
    no_synaptic_bias: bool = False,
    inactive_edges: bool = False,
    inverse_replay: bool = False,
    net_diff_on_off: bool = False,
    noise_std: float = 0.0,
    noise_bias_offset: float = 0.0,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    if (
        hidden_spatial_sides is None
        and use_2d_retinotopic
        and local_connectivity_scope == "all"
    ):
        spatial_sides: tuple[int, ...] | None = (16,) * hidden_layer_count
    else:
        spatial_sides = hidden_spatial_sides
    model = DeepMovingDotPredictor(
        grid_size=6,
        hidden_size=hidden_size,
        hidden_layer_count=hidden_layer_count,
        hidden_spatial_sides=spatial_sides,
        seed=seed,
        bias_proportional_gain=bias_proportional_gain,
        bias_integral_gain=bias_integral_gain,
        inhibitory_fraction=inhibitory_fraction,
        local_connectivity_fraction=local_connectivity_fraction,
        local_connectivity_sigma=local_connectivity_sigma,
        local_connectivity_scope=local_connectivity_scope,
        update_hidden=update_hidden,
        ais_activity_homeostasis=ais_activity_homeostasis,
        correction_gain_adaptation_rate=correction_gain_adaptation_rate,
    )

    calib_gen = torch.Generator().manual_seed(seed + 2)
    traj_len = 10
    scene_count = max(1, math.ceil(256 / (traj_len - 1)))
    calib_scenes = [
        torch.stack(sample_trajectory(calib_gen, model.grid_size, traj_len), dim=0)
        for _ in range(scene_count)
    ]

    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if unlocked_gaba:
            stack.enter_context(patch_unlocked_gaba_md(model))
        model.normalize_initial_active_fan_in(calib_scenes)
        if no_synaptic_bias:
            stack.enter_context(patch_no_synaptic_bias(model))
        if additive:
            stack.enter_context(patch_additive_integration(model))
        if inactive_edges:
            stack.enter_context(patch_inactive_edge_updates(model))
        if inverse_replay:
            stack.enter_context(patch_naive_inverse_replay(model))
        if net_diff_on_off:
            stack.enter_context(patch_net_diff_on_off(model))
        if dopamine_kp:
            stack.enter_context(patch_md_dopamine_kp(model))

        gen = torch.Generator().manual_seed(seed + 1)
        noise_gen = torch.Generator().manual_seed(seed + 5000)
        done = 0
        while done < observations:
            frames = sample_trajectory(gen, model.grid_size, traj_len)
            noisy_frames = [
                _noisy_frame(f, noise_gen, noise_std, noise_bias_offset) for f in frames
            ]
            model.prime_state(noisy_frames[0])
            for idx in range(1, len(frames) - 1):
                if done >= observations:
                    break
                cur_in = noisy_frames[idx]
                nxt_in = noisy_frames[idx + 1]
                record = model.forward(cur_in)
                # Predict next step change; noisy input frames also carry slight jitter
                target_delta = (
                    frames[idx + 1] - frames[idx]
                    if noise_std > 0.0
                    else (nxt_in - cur_in)
                )
                model.correct(record, target_delta)
                done += 1

        # Evaluate on clean (or matched-noise) held-out transitions
        eval_gen = torch.Generator().manual_seed(10_003)
        eval_noise_gen = torch.Generator().manual_seed(15_003)
        examples = 256
        sq_err = 0.0
        pers_err = 0.0
        correct_pos = 0
        hidden_active_pcts = [0.0 for _ in range(hidden_layer_count)]
        total_active_edges = 0
        total_possible_edges = 0
        for _ in range(examples):
            prev_f, cur_f, nxt_f = sample_transition(eval_gen, model.grid_size)
            prev_in = _noisy_frame(prev_f, eval_noise_gen, noise_std, noise_bias_offset)
            cur_in = _noisy_frame(cur_f, eval_noise_gen, noise_std, noise_bias_offset)
            rec = model.record_from_pair(prev_in, cur_in)
            target_delta = nxt_f - cur_f
            sq_err += float((target_delta - rec.predicted_delta).square().mean().item())
            pers_err += float(target_delta.square().mean().item())
            pred = cur_f + rec.predicted_delta
            correct_pos += int(pred.flatten().argmax() == nxt_f.flatten().argmax())
            for h_idx, h_act in enumerate(rec.hidden):
                hidden_active_pcts[h_idx] += float((h_act > 0).float().mean().item())
            for ea in rec.edge_active:
                total_active_edges += int(ea.sum().item())
                total_possible_edges += ea.numel()

    elapsed = time.perf_counter() - t0
    eval_mse = sq_err / examples
    persist_mse = pers_err / examples
    impr_pct = 100.0 * (1.0 - eval_mse / max(persist_mse, 1e-12))
    pos_acc = 100.0 * correct_pos / examples
    act_edge_pct = 100.0 * total_active_edges / max(total_possible_edges, 1)
    mean_hid_act = 100.0 * sum(hidden_active_pcts) / (examples * hidden_layer_count)
    dead_hid_pct = max(0.0, 100.0 - mean_hid_act)
    return {
        "variant": variant_id,
        "seed": float(seed),
        "eval_mse": eval_mse,
        "persist_mse": persist_mse,
        "mse_impr_pct": impr_pct,
        "pos_acc_pct": pos_acc,
        "active_edge_pct": act_edge_pct,
        "mean_hid_act_pct": mean_hid_act,
        "dead_hid_pct": dead_hid_pct,
        "runtime_s": elapsed,
    }


def run_section_moving_dot(out_dir: Path, *, seeds: int, observations: int) -> None:
    json_path = out_dir / "moving_dot.json"
    data = {"variants": {}}
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("A1_full_3fp", "Full BILP (2D 16x16, dopamine Kp, Ki>0, b_ij+AIS)", {}),
        (
            "A2_frozen_hidden",
            "Frozen hidden layers (output-only)",
            {"update_hidden": False},
        ),
        (
            "A3a_no_kp_b",
            "No bias plasticity (Kp_b=0, Ki=0)",
            {
                "bias_proportional_gain": 0.0,
                "bias_integral_gain": 0.0,
                "dopamine_kp": False,
            },
        ),
        (
            "A3b_fixed_kp",
            "Fixed Kp (no gain adaptation)",
            {"dopamine_kp": False},
        ),
        (
            "A3d_cosine_kp",
            "Cosine persistence Kp",
            {"dopamine_kp": False, "correction_gain_adaptation_rate": 0.05},
        ),
        (
            "A4a_noisy_with_ki",
            "Noisy/offset dot (sigma=0.08, +0.05), Ki>0",
            {"noise_std": 0.08, "noise_bias_offset": 0.05},
        ),
        (
            "A4b_noisy_no_ki",
            "Noisy/offset dot (sigma=0.08, +0.05), Ki=0",
            {"noise_std": 0.08, "noise_bias_offset": 0.05, "bias_integral_gain": 0.0},
        ),
        (
            "A5a_synaptic_only",
            "No somatic AIS (theta_j=0)",
            {"ais_activity_homeostasis": False},
        ),
        (
            "A5b_somatic_only",
            "No dendritic bias (b_ij=0)",
            {"no_synaptic_bias": True},
        ),
        (
            "A6_dense_narrow",
            "Dense narrower (64 units, 100% conn)",
            {
                "hidden_size": 64,
                "use_2d_retinotopic": False,
                "local_connectivity_fraction": 1.0,
                "local_connectivity_sigma": None,
                "local_connectivity_scope": "hidden",
            },
        ),
        (
            "A7_inactive_edges",
            "No eligibility gating (update all edges)",
            {"inactive_edges": True},
        ),
        (
            "A8_unlocked_gaba",
            "GABA_A inhibitory bias unlocked",
            {"unlocked_gaba": True},
        ),
    ]
    for vid, desc, kwargs in specs:
        print(f"\n[Section A] Running {vid}: {desc}", flush=True)
        runs = []
        for s_idx in range(seeds):
            seed = 42 + s_idx
            res = _train_moving_dot_variant(
                vid, seed=seed, observations=observations, **kwargs
            )
            runs.append(res)
            print(
                f"  seed={seed} | MSE={res['eval_mse']:.5f} ({res['mse_impr_pct']:+.1f}%) | "
                f"PosAcc={res['pos_acc_pct']:.1f}% | ActEdge={res['active_edge_pct']:.1f}% | "
                f"{res['runtime_s']:.1f}s",
                flush=True,
            )
        data["variants"][vid] = {"desc": desc, "runs": runs}
        _save_section_json(json_path, data)


def run_section_deep(out_dir: Path, *, seeds: int, observations: int) -> None:
    json_path = out_dir / "deep.json"
    data = {"variants": {}}
    specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "B1a_2L_conductance",
            "2L Full BILP (Eq. 3.1 conductance)",
            {"hidden_layer_count": 2},
        ),
        (
            "B1b_2L_additive",
            "2L Additive (current-based)",
            {"hidden_layer_count": 2, "additive": True},
        ),
        (
            "B2a_3L_plasticity_replay",
            "3L Full BILP (conductance + Δw credit)",
            {"hidden_layer_count": 3},
        ),
        (
            "B2b_3L_additive",
            "3L Additive (current-based)",
            {"hidden_layer_count": 3, "additive": True},
        ),
        (
            "B2c_3L_inverse_replay",
            "3L Naive 1/w inverse replay (no Δw proxy)",
            {"hidden_layer_count": 3, "inverse_replay": True},
        ),
        (
            "B2d_3L_frozen_hidden",
            "3L Frozen hidden layers",
            {"hidden_layer_count": 3, "update_hidden": False},
        ),
        (
            "B3_3L_net_diff_on_off",
            "3L Legacy net-diff [e, -e] ON/OFF",
            {"hidden_layer_count": 3, "net_diff_on_off": True},
        ),
    ]
    for vid, desc, kwargs in specs:
        print(f"\n[Section B] Running {vid}: {desc}", flush=True)
        runs = []
        for s_idx in range(seeds):
            seed = 42 + s_idx
            res = _train_moving_dot_variant(
                vid, seed=seed, observations=observations, **kwargs
            )
            runs.append(res)
            print(
                f"  seed={seed} | MSE={res['eval_mse']:.5f} ({res['mse_impr_pct']:+.1f}%) | "
                f"PosAcc={res['pos_acc_pct']:.1f}% | HidAct={res['mean_hid_act_pct']:.1f}% | "
                f"{res['runtime_s']:.1f}s",
                flush=True,
            )
        data["variants"][vid] = {"desc": desc, "runs": runs}
        _save_section_json(json_path, data)


# -----------------------------------------------------------------------------
# Section C & D: 16x16 Pong runners + Online-SGD/Adam CNN baseline
# -----------------------------------------------------------------------------


class _OnlineV1CNN(nn.Module):
    """Matched spatial-kernel CNN predicting 1-step Δframe from [frame_{t-1}, Δ_{t-1}]."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _run_online_cnn_pong(
    variant_id: str,
    *,
    seed: int,
    observations: int,
    optimizer_kind: str = "sgd",
    paddle_width: int = 3,
) -> dict[str, float]:
    """Train a 3-layer spatial CNN online (batch=1, 1 step/frame) on 16x16 Pong V1 prediction."""
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    playfield_mask = torch.zeros(16, 16, dtype=torch.bool)
    playfield_mask[1:15, 1:15] = True

    with torch.enable_grad():
        net = _OnlineV1CNN()
        opt: torch.optim.Optimizer
        if optimizer_kind == "adam":
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        else:
            opt = torch.optim.SGD(net.parameters(), lr=2e-2, momentum=0.9)

        train_env = Pong16x16(
            paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 1
        )
        info = train_env.reset(randomize=True)
        prev_f = info.frame.clone()
        prev_prev_f = info.frame.clone()

        for step in range(1, observations + 1):
            # Oracle-noisy behavioral trajectory matching Pong ball movement
            err = info.ball_x - info.paddle_center
            act = -1 if err < -0.5 else (1 if err > 0.5 else 0)
            if step <= 2000:
                act = int(
                    torch.randint(-1, 2, (1,), generator=train_env.generator).item()
                )
            next_info = train_env.step(act)

            diff = prev_f - prev_prev_f
            x_in = torch.stack(
                [prev_f, torch.relu(diff), torch.relu(-diff)], dim=0
            ).unsqueeze(0)
            target_delta = (next_info.frame - prev_f).unsqueeze(0).unsqueeze(0)

            opt.zero_grad()
            pred_delta = net(x_in)
            loss = (pred_delta - target_delta).square().mean()
            loss.backward()
            opt.step()

            prev_prev_f = prev_f
            prev_f = next_info.frame.clone()
            info = next_info
            if info.miss:
                prev_f = info.frame.clone()
                prev_prev_f = info.frame.clone()

    # Evaluate on 50 held-out episodes matching evaluate_pong
    eval_env = Pong16x16(
        paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 999
    )
    int_mses: list[float] = []
    int_pers: list[float] = []
    with torch.no_grad():
        for _ in range(50):
            e_info = eval_env.reset(randomize=True)
            pf = e_info.frame.clone()
            ppf = e_info.frame.clone()
            for t in range(80):
                err = e_info.ball_x - e_info.paddle_center
                act = -1 if err < -0.5 else (1 if err > 0.5 else 0)
                nxt = eval_env.step(act)
                if t >= 1:
                    diff = pf - ppf
                    x_in = torch.stack(
                        [pf, torch.relu(diff), torch.relu(-diff)], dim=0
                    ).unsqueeze(0)
                    pred_delta = net(x_in)[0, 0]
                    pred_frame = (pf + pred_delta).clamp(0.0, 1.0)
                    signed_err = nxt.frame - pred_frame
                    pers = nxt.frame - pf
                    int_mses.append(
                        float(signed_err[playfield_mask].square().mean().item())
                    )
                    int_pers.append(float(pers[playfield_mask].square().mean().item()))
                ppf = pf
                pf = nxt.frame.clone()
                e_info = nxt
                if e_info.miss:
                    pf = e_info.frame.clone()
                    ppf = e_info.frame.clone()

    int_mse = sum(int_mses) / max(len(int_mses), 1)
    int_per = sum(int_pers) / max(len(int_pers), 1)
    int_mse_gain = 100.0 * (1.0 - int_mse / max(int_per, 1e-8))
    int_rms_gain = 100.0 * (1.0 - math.sqrt(int_mse) / max(math.sqrt(int_per), 1e-8))
    elapsed = time.perf_counter() - t0
    return {
        "variant": variant_id,
        "seed": float(seed),
        "paddle_width": float(paddle_width),
        "int_mse_gain_pct": int_mse_gain,
        "int_rms_gain_pct": int_rms_gain,
        "train_hit_pct": float("nan"),
        "eval_hit_pct": float("nan"),
        "peak_eval_hit_pct": float("nan"),
        "abs_lat_err": float("nan"),
        "both_one_pct": float("nan"),
        "lmotor_bias_mean": float("nan"),
        "runtime_s": elapsed,
    }


def _apply_pong_sensor_noise(
    frame: Tensor,
    noise_gen: torch.Generator,
    *,
    bg_tone: float,
    noise_std: float,
    noise_clip: float,
    noise_prob: float = 1.0,
) -> Tensor:
    """Place frame on optional background tone and add (optionally sparse) clipped Gaussian noise."""
    toned = bg_tone + (1.0 - bg_tone) * frame if bg_tone > 0.0 else frame
    noise = (torch.randn(frame.shape, generator=noise_gen) * noise_std).clamp(
        -noise_clip, noise_clip
    )
    if noise_prob < 1.0:
        mask = (torch.rand(frame.shape, generator=noise_gen) < noise_prob).to(
            frame.dtype
        )
        noise = noise * mask
    return (toned + noise).clamp(0.0, 1.0)


@contextlib.contextmanager
def patch_noisy_pong_input(
    model: DirectFeedbackV1CerebellarPong,
    *,
    bg_tone: float = 0.0,
    noise_std: float = 0.08,
    noise_clip: float = 1.0,
    noise_prob: float = 0.06,
    seed: int,
) -> Iterator[None]:
    """Inject (optionally sparse) Gaussian pixel noise into Pong frames seen by `model.forward`."""
    orig_forward = model.forward
    noise_gen = torch.Generator().manual_seed(seed)

    def noisy_forward(frame: Tensor, *args: Any, **kwargs: Any) -> Any:
        noisy = _apply_pong_sensor_noise(
            frame,
            noise_gen,
            bg_tone=bg_tone,
            noise_std=noise_std,
            noise_clip=noise_clip,
            noise_prob=noise_prob,
        )
        return orig_forward(noisy, *args, **kwargs)

    model.forward = noisy_forward  # type: ignore[assignment]
    try:
        yield
    finally:
        model.forward = orig_forward  # type: ignore[assignment]


def _train_pong_variant(
    variant_id: str,
    *,
    seed: int,
    observations: int,
    paddle_width: int = 3,
    v1_2_channels: int = 8,
    sm_channels: int = 2,
    eval_episodes: int = 50,
    eval_seed_offset: int = 999,
    derivative_gain: float = 0.25,
    additive: bool = False,
    unlocked_gaba: bool = False,
    no_synaptic_bias: bool = False,
    net_diff_on_off: bool = False,
    wta_mode: str = "lateral_gaba",
    lmotor_softmax: bool = False,
    non_tonic_lmotor: bool = False,
    kp_mode: str = "dopamine",
    bias_integral_gain: float = 1.5e-4,
    frame_bg_tone: float = 0.0,
    frame_noise_std: float = 0.0,
    frame_noise_clip: float = 1.0,
    frame_noise_prob: float = 1.0,
    save_weights_path: Path | None = None,
    save_gif_path: Path | None = None,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)

    model = DirectFeedbackV1CerebellarPong(
        grid_size=16,
        v1_orientations=8,
        v1_2_channels=v1_2_channels,
        v1_2_mode="local",
        v1_mask_mode="lines",
        sm_side=16,
        sm_channels=sm_channels,
        sm_connectivity=0.08,
        sm_sigma=0.16,
        sm_layout="2d",
        use_cerebellum=False,
        bias_integral_gain=bias_integral_gain,
        seed=seed,
    )
    model.derivative_gain = derivative_gain

    if non_tonic_lmotor:
        # ABLATION: Remove resting depolarization u_rest=1.0 and convert L_sm -> L_motor to excitatory
        model._layer_resting_potential = lambda layer_index: 0.0  # type: ignore[assignment]
        model.sm_output_sign = torch.ones(model.sm_size, device=model.device)
        model.layer_source_signs[model.motor_idx] = model.sm_output_sign

    calib_env = Pong16x16(
        paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 10
    )
    calib_frames: list[Tensor] = []
    for i in range(120):
        step_act = (
            0
            if i % 2 == 0
            else int(torch.randint(-1, 2, (1,), generator=calib_env.generator).item())
        )
        calib_frames.append(calib_env.step(step_act).frame)

    if frame_noise_std > 0.0 or frame_bg_tone > 0.0:
        calib_noise_gen = torch.Generator().manual_seed(seed + 4999)
        calib_frames = [
            _apply_pong_sensor_noise(
                f,
                calib_noise_gen,
                bg_tone=frame_bg_tone,
                noise_std=frame_noise_std,
                noise_clip=frame_noise_clip,
                noise_prob=frame_noise_prob,
            )
            for f in calib_frames
        ]

    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if unlocked_gaba:
            stack.enter_context(patch_unlocked_gaba_pong(model))
            gen_b = torch.Generator().manual_seed(seed + 77)
            model.l_motor.bias.copy_(
                0.002 + 0.008 * torch.rand(model.l_motor.bias.shape, generator=gen_b)
            )
        if additive:
            stack.enter_context(patch_additive_integration())
        if lmotor_softmax:
            stack.enter_context(patch_lmotor_softmax(model))
        if wta_mode.startswith("gaba_lat_"):
            gamma = float(wta_mode.split("_")[-1])
            stack.enter_context(patch_lateral_gaba_wta(gamma))
        elif wta_mode != "lateral_gaba":
            stack.enter_context(patch_wta_mode(wta_mode))

        model.calibrate(calib_frames)
        if non_tonic_lmotor:
            gen_b = torch.Generator().manual_seed(seed + 88)
            model.l_motor.bias.copy_(
                0.002 + 0.008 * torch.rand(model.l_motor.bias.shape, generator=gen_b)
            )
        if no_synaptic_bias:
            stack.enter_context(patch_no_synaptic_bias(model))
        if net_diff_on_off:
            stack.enter_context(patch_net_diff_on_off(model))
        if kp_mode != "dopamine":
            stack.enter_context(patch_pong_kp_mode(model, kp_mode))
        if frame_noise_std > 0.0 or frame_bg_tone > 0.0:
            stack.enter_context(
                patch_noisy_pong_input(
                    model,
                    bg_tone=frame_bg_tone,
                    noise_std=frame_noise_std,
                    noise_clip=frame_noise_clip,
                    noise_prob=frame_noise_prob,
                    seed=seed + 5000,
                )
            )

        train_env = Pong16x16(
            paddle_width=paddle_width, max_speed=1, physics=False, seed=seed + 1
        )
        info = train_env.reset(randomize=True)
        model.reset_state()

        calib_steps = 2000
        in_calibration = True
        play_start_step = 0
        play_hits = 0
        play_misses = 0
        peak_eval_hit = 0.0
        eval_interval = 4000 if observations >= 30_000 else 3000

        for step in range(1, observations + 1):
            if in_calibration:
                action = int(
                    torch.randint(-1, 2, (1,), generator=train_env.generator).item()
                )
                rec = model.forward(info.frame)
                model.correct(rec)
                model.apply_motor_efference(action)
                info = train_env.step(action)
                if info.miss:
                    model.reset_state()
                if step % 500 == 0 or step >= calib_steps:
                    cal_m = evaluate_pong(
                        model,
                        episodes=24,
                        paddle_width=paddle_width,
                        max_speed=1,
                        physics=False,
                        seed=seed + eval_seed_offset,
                    )
                    cal_int, _ = _interior_mse_and_rms_gain(cal_m)
                    if cal_int >= 15.0 or step >= calib_steps:
                        in_calibration = False
                        play_start_step = step
                        model.reset_state()
                        info = train_env.reset(randomize=True)
            else:
                play_steps = max(0, step - play_start_step)
                progress = min(1.0, play_steps / 8000.0)
                motor_noise = 0.08 * (1.0 - progress) + 0.015 * progress
                rec = model.forward(
                    info.frame,
                    motor_noise_std=motor_noise,
                    generator=train_env.generator,
                )
                model.correct(rec)
                action = model.select_action(rec.motor_out)
                info = train_env.step(action)
                if info.hit or info.miss:
                    model.correct_impact(
                        rec,
                        hit=info.hit,
                        miss=info.miss,
                        impact_error=info.impact_error,
                    )
                    if info.hit:
                        play_hits += 1
                    else:
                        play_misses += 1
                        model.reset_state()

            if (step % eval_interval == 0) and (step < observations):
                mid_m = evaluate_pong(
                    model,
                    episodes=24,
                    paddle_width=paddle_width,
                    max_speed=1,
                    physics=False,
                    seed=seed + eval_seed_offset,
                )
                peak_eval_hit = max(peak_eval_hit, mid_m.hit_rate)

        final_m = evaluate_pong(
            model,
            episodes=eval_episodes,
            paddle_width=paddle_width,
            max_speed=1,
            physics=False,
            seed=seed + eval_seed_offset,
        )
        peak_eval_hit = max(peak_eval_hit, final_m.hit_rate)

    if save_weights_path is not None:
        save_weights_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_weights_path))
    if save_gif_path is not None:
        save_gif_path.parent.mkdir(parents=True, exist_ok=True)
        render_pong_gif(
            model,
            save_gif_path,
            steps=180,
            paddle_width=paddle_width,
            max_speed=1,
            physics=False,
            seed=seed + 2026,
        )

    elapsed = time.perf_counter() - t0
    int_mse_gain, int_rms_gain = _interior_mse_and_rms_gain(final_m)
    train_hit_pct = 100.0 * play_hits / max(play_hits + play_misses, 1)
    return {
        "variant": variant_id,
        "seed": float(seed),
        "paddle_width": float(paddle_width),
        "int_mse_gain_pct": int_mse_gain,
        "int_rms_gain_pct": int_rms_gain,
        "train_hit_pct": train_hit_pct,
        "eval_hit_pct": final_m.hit_rate,
        "peak_eval_hit_pct": peak_eval_hit,
        "abs_lat_err": final_m.mean_abs_lateral_err,
        "both_one_pct": final_m.both_one_pct,
        "lmotor_bias_mean": float(model.l_motor.bias.mean().item()),
        "play_hits": float(play_hits),
        "play_misses": float(play_misses),
        "runtime_s": elapsed,
    }


def run_section_pong(
    out_dir: Path,
    *,
    seeds: int,
    observations: int,
    paddle_width: int = 3,
    only: str | None = None,
    json_name: str = "pong.json",
) -> None:
    json_path = out_dir / json_name
    data = _load_section_json(json_path)

    # 1. Online-SGD and Online-Adam CNN V1 baselines
    if only is None or only in ("C2a_online_cnn_sgd", "C2b_online_cnn_adam"):
        for opt_kind, vid, desc in [
            ("sgd", "C2a_online_cnn_sgd", "Online Backprop CNN (SGD, 3-layer k=5/3/1)"),
            (
                "adam",
                "C2b_online_cnn_adam",
                "Online Backprop CNN (Adam, 3-layer k=5/3/1)",
            ),
        ]:
            if only is not None and vid != only:
                continue
            print(
                f"\n[Section C | PadW={paddle_width}] Running {vid}: {desc}", flush=True
            )
            runs = []
            for s_idx in range(seeds):
                seed = 42 + s_idx
                res = _run_online_cnn_pong(
                    vid,
                    seed=seed,
                    observations=observations,
                    optimizer_kind=opt_kind,
                    paddle_width=paddle_width,
                )
                runs.append(res)
                print(
                    f"  seed={seed} | IntMSE={res['int_mse_gain_pct']:+.1f}% | "
                    f"IntRMS={res['int_rms_gain_pct']:+.1f}% | {res['runtime_s']:.1f}s",
                    flush=True,
                )
            data["variants"][vid] = {"desc": desc, "runs": runs}
            _save_section_json(json_path, data)

    # 2. Final V59 Full BILP + all controlled Pong ablations (8ch V1_2 / 2ch L_sm, 15k)
    specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "C1_full_3fp",
            "Full BILP V59 (2ch L0 [ON, OFF], Eq. 3.1 conductance + lateral GABA_A gamma=1.0, GABA locked, ON/OFF, tonic, +Kd, DA Kp)",
            {"wta_mode": "lateral_gaba"},
        ),
        (
            "C3_additive",
            "Additive (current-based) integration",
            {"additive": True},
        ),
        (
            "C3b_additive_lmotor_softmax",
            "Additive integration + stellate softmax on L_motor",
            {"additive": True, "lmotor_softmax": True},
        ),
        (
            "C4_unlocked_gaba",
            "GABA_A inhibitory bias unlocked",
            {"unlocked_gaba": True},
        ),
        (
            "C5_no_synaptic_bias",
            "No synaptic bias (b_ij == 0)",
            {"no_synaptic_bias": True},
        ),
        (
            "C6_net_diff_on_off",
            "Legacy net-diff [e, -e] V1_pred",
            {"net_diff_on_off": True},
        ),
        (
            "C7a_stellate_softmax",
            "Legacy stellate masked-softmax WTA (vs lateral GABA_A)",
            {"wta_mode": "softmax"},
        ),
        (
            "C7b_hard_argmax_wta",
            "Legacy hard argmax WTA (vs lateral GABA_A)",
            {"wta_mode": "hard_argmax"},
        ),
        ("C7c_no_wta", "No lateral WTA", {"wta_mode": "none"}),
        (
            "C7d_lateral_gaba_05",
            "Weak lateral GABA_A conductance WTA (gamma=0.5)",
            {"wta_mode": "gaba_lat_0.5"},
        ),
        (
            "C8_non_tonic_lmotor",
            "Non-tonic excitatory L_motor (u_rest=0, s=+1)",
            {"non_tonic_lmotor": True},
        ),
        (
            "C9_no_kd",
            "No derivative damping (K_D=0)",
            {"derivative_gain": 0.0},
        ),
        (
            "C10a_cosine_kp",
            "Cosine persistence Kp (no dopamine)",
            {"kp_mode": "cosine"},
        ),
        (
            "C10b_fixed_kp",
            "Fixed Kp (no dopamine, no cosine)",
            {"kp_mode": "fixed"},
        ),
        (
            "C11_no_ki",
            "No integral bias term (K_I=0)",
            {"bias_integral_gain": 0.0},
        ),
        (
            "C11a_noisy_with_ki",
            "Noisy Pong (sparse p=0.06, sigma=0.08), K_I>0",
            {
                "frame_noise_std": 0.08,
                "frame_noise_prob": 0.06,
            },
        ),
        (
            "C11b_noisy_no_ki",
            "Noisy Pong (sparse p=0.06, sigma=0.08), K_I=0",
            {
                "frame_noise_std": 0.08,
                "frame_noise_prob": 0.06,
                "bias_integral_gain": 0.0,
            },
        ),
    ]
    for vid, desc, kwargs in specs:
        if only is not None and vid != only:
            continue
        print(f"\n[Section C | PadW={paddle_width}] Running {vid}: {desc}", flush=True)
        runs = []
        for s_idx in range(seeds):
            seed = 42 + s_idx
            try:
                res = _train_pong_variant(
                    vid,
                    seed=seed,
                    observations=observations,
                    paddle_width=paddle_width,
                    v1_2_channels=8,
                    sm_channels=2,
                    eval_episodes=50,
                    **kwargs,
                )
            except (
                Exception
            ) as exc:  # pragma: no cover - defensive logging for diverging ablations
                print(f"  seed={seed} FAILED: {exc}", flush=True)
                res = {
                    "variant": vid,
                    "seed": float(seed),
                    "int_mse_gain_pct": float("nan"),
                    "int_rms_gain_pct": float("nan"),
                    "train_hit_pct": float("nan"),
                    "eval_hit_pct": float("nan"),
                    "peak_eval_hit_pct": float("nan"),
                    "abs_lat_err": float("nan"),
                    "both_one_pct": float("nan"),
                    "lmotor_bias_mean": float("nan"),
                    "runtime_s": 0.0,
                }
            runs.append(res)
            print(
                f"  seed={seed} | IntMSE={res['int_mse_gain_pct']:+.1f}% | "
                f"TrainHit={res['train_hit_pct']:.1f}% | EvalHit={res['eval_hit_pct']:.1f}% | "
                f"both>0.95={res['both_one_pct']:.1f}% | {res['runtime_s']:.1f}s",
                flush=True,
            )
        data["variants"][vid] = {"desc": desc, "runs": runs}
        _save_section_json(json_path, data)


def run_section_final_pong(
    out_dir: Path,
    *,
    seeds: int,
    observations: int,
    paddle_width: int = 3,
    seed_start: int = 42,
    json_name: str = "final_v59.json",
    variant_id: str = "D2_v59_40k",
) -> None:
    json_path = out_dir / json_name
    data = _load_section_json(json_path)
    desc = f"V59 Final (2ch L0 [ON, OFF], Unified Eq. 3.1 Lateral GABA_A gamma=1.0, 16ch V1_2, 2ch L_sm, PadW={paddle_width}, 100-ep eval)"
    print(
        f"\n[Section D | PadW={paddle_width}] Running {variant_id} ({seeds} seeds starting at {seed_start} x {observations} steps): {desc}",
        flush=True,
    )
    runs = list(data.get("variants", {}).get(variant_id, {}).get("runs", []))
    for s_idx in range(seeds):
        seed = seed_start + s_idx
        w_path = out_dir / f"v59_40k_seed{seed}.pt"
        g_path = (out_dir / f"v59_40k_seed{seed}_180f.gif") if seed == 42 else None
        res = _train_pong_variant(
            variant_id,
            seed=seed,
            observations=observations,
            paddle_width=paddle_width,
            v1_2_channels=16,
            sm_channels=2,
            eval_episodes=100,
            eval_seed_offset=10_000,
            wta_mode="lateral_gaba",
            save_weights_path=w_path,
            save_gif_path=g_path,
        )
        runs.append(res)
        print(
            f"  seed={seed} | TrainHit={res['train_hit_pct']:.1f}% ({int(res['play_hits'])}/{int(res['play_misses'])}) | "
            f"PeakEval={res['peak_eval_hit_pct']:.1f}% | 100EpEval={res['eval_hit_pct']:.1f}% | "
            f"IntMSE={res['int_mse_gain_pct']:+.1f}% | IntRMS={res['int_rms_gain_pct']:+.1f}% | "
            f"|IntErr|={res['abs_lat_err']:.2f} | both>0.95={res['both_one_pct']:.1f}% | {res['runtime_s']:.1f}s",
            flush=True,
        )
        data["variants"][variant_id] = {"desc": desc, "runs": runs}
        _save_section_json(json_path, data)


# -----------------------------------------------------------------------------
# Report compilation -> PAPER1_ABLATIONS.md
# -----------------------------------------------------------------------------


def compile_markdown(
    out_dir: Path, report_path: Path, *, paddle_width: int = 3
) -> None:
    """Compile saved JSON ablation results into Markdown."""
    md_data = _load_section_json(out_dir / "moving_dot.json").get("variants", {})
    deep_data = _load_section_json(out_dir / "deep.json").get("variants", {})
    pong_data = dict(_load_section_json(out_dir / "pong.json").get("variants", {}))
    c_order = [
        "C2a_online_cnn_sgd",
        "C2b_online_cnn_adam",
        "C1_full_3fp",
        "C3_additive",
        "C3b_additive_lmotor_softmax",
        "C4_unlocked_gaba",
        "C5_no_synaptic_bias",
        "C6_net_diff_on_off",
        "C7a_stellate_softmax",
        "C7b_hard_argmax_wta",
        "C7c_no_wta",
        "C7d_lateral_gaba_05",
        "C8_non_tonic_lmotor",
        "C9_no_kd",
        "C10a_cosine_kp",
        "C10b_fixed_kp",
        "C11_no_ki",
        "C11a_noisy_with_ki",
        "C11b_noisy_no_ki",
    ]
    ordered_pong = {k: pong_data[k] for k in c_order if k in pong_data}
    for k, v in pong_data.items():
        if k not in ordered_pong:
            ordered_pong[k] = v
    pong_data = ordered_pong
    v59_data = _load_section_json(out_dir / "final_v59.json").get("variants", {})

    lines: list[str] = [
        "# Paper 1 Controlled Ablation Suite & Multi-Seed Benchmark",
        "",
        "Comprehensive multi-seed ablation study for Paper 1 (*Three-Factor Plasticity with Conductance Integration and Local Predictive Credit Assignment*), targeting *Nature Machine Intelligence*.",
        "",
        "All ablation hooks are strictly isolated inside [`experiments/paper1_ablations.py`](experiments/paper1_ablations.py) so core network implementations (`experiments/moving_dot/deep.py`, `experiments/pong/network.py`, `experiments/common/`) remain free of conditional switches.",
        "",
        "## Reproducible Commands",
        "",
        "```bash",
        "# Section A: Moving Dot 1L ablations (3 seeds x 10k steps)",
        "python -m experiments.paper1_ablations --section moving_dot --seeds 3 --md-obs 10000",
        "",
        "# Section B: Deep Moving Dot 2L & 3L ablations (3 seeds x 10k steps)",
        "python -m experiments.paper1_ablations --section deep --seeds 3 --md-obs 10000",
        "",
        f"# Section C: 16x16 Pong ablations + Online CNN V1 baseline (3 seeds x 15k steps, PadW={paddle_width})",
        f"python -m experiments.paper1_ablations --section pong --paddle-width {paddle_width} --seeds 3 --pong-obs 15000",
        "",
        f"# Section D: Final V59 40k multi-seed benchmark (5 seeds x 40k steps, 100-ep eval, PadW={paddle_width})",
        f"python -m experiments.paper1_ablations --section final_pong --paddle-width {paddle_width} --seeds 5 --final-obs 40000",
        "",
        "# Recompile Markdown tables from saved JSONs",
        "python -m experiments.paper1_ablations --section compile",
        "```",
        "",
        "## Metric Definitions",
        "",
        "- **`Eval MSE`**: Mean squared error between the true next-frame delta and the model prediction over 256 held-out transitions (lower is better; persistence baseline predicting no motion is `0.05556` on a `6×6` grid).",
        "- **`MSE Impr %`**: Persistence-relative MSE reduction, $100 \\times (1 - \\mathrm{Eval\\ MSE} / \\mathrm{Persist\\ MSE})$ (higher is better; `0%` = no better than predicting static frames).",
        "- **`Pos Acc %`**: Next-dot exact top-1 pixel accuracy (`argmax(current_frame + predicted_delta) == next_dot_pixel`) across 256 held-out transitions.",
        "- **`Active Edge %`**: Fraction of synapses with open dendritic ReLU gate ($q_{ij} = \\mathrm{ReLU}(w_{ij} x_i - b_{ij}) > 0$) per held-out step.",
        "- **`Dead Hidden %`**: Fraction of hidden neurons outputting `0` per held-out step (`100%` = total representation collapse).",
        "- **`IntMSE %` / `IntRMS %`**: Persistence-relative MSE / RMS improvement measured inside the dynamic `14×14` Pong playfield (excluding static walls and paddle row).",
        "- **`Train Hit %` / `Eval Hit %`**: Percentage of ball encounters hit by the paddle during online training vs. frozen held-out episodes.",
        "- **`AbsIntErr`** (`|projected_intercept_x - paddle_center|`): Mean absolute lateral distance between the projected ball intercept and paddle center during held-out Pong evaluation.",
        "- **`both>0.95`**: Fraction of Pong steps where both `Left` and `Right` motor outputs saturate above `0.95` simultaneously.",
        "- **`Δ vs Baseline (OFF − ON)`**: Difference in percentage points between the ablated variant (`OFF`) and its matched control (`ON`). Negative means removing/changing the mechanism hurt performance.",
        "",
    ]

    # Section A
    a_base = md_data.get("A1_full_3fp", {}).get("runs")
    a_noisy_base = md_data.get("A4a_noisy_with_ki", {}).get("runs")
    lines.extend(
        [
            "---",
            "",
            "## Section A — Moving Dot 1L Ablations (`6×6`, `256` hidden, `25%` sparse, `10k` steps, 3 seeds `42..44`)",
            "",
            "| ID | Variant | Eval MSE | MSE Impr % | Pos Acc % | `Δ vs Base` (MSE / Pos) | Active Edge % | Time (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for vid, entry in md_data.items():
        runs = entry["runs"]
        if vid == "A1_full_3fp":
            delta_str = "Baseline (ON)"
        elif vid == "A4a_noisy_with_ki":
            delta_str = "Noisy Base (Ki ON)"
        elif vid == "A4b_noisy_no_ki":
            delta_str = _fmt_delta_pair(
                runs, a_noisy_base, ("mse_impr_pct", "pos_acc_pct"), "+.1f", " pts"
            )
        else:
            delta_str = _fmt_delta_pair(
                runs, a_base, ("mse_impr_pct", "pos_acc_pct"), "+.1f", " pts"
            )
        lines.append(
            f"| `{vid}` | {entry['desc']} | "
            f"{fmt_ms([r['eval_mse'] for r in runs], '.5f')} | "
            f"{fmt_ms([r['mse_impr_pct'] for r in runs], '+.1f', '%')} | "
            f"{fmt_ms([r['pos_acc_pct'] for r in runs], '.1f', '%')} | "
            f"{delta_str} | "
            f"{fmt_ms([r['active_edge_pct'] for r in runs], '.1f', '%')} | "
            f"{fmt_ms([r['runtime_s'] for r in runs], '.1f')} |"
        )
    lines.append("")

    # Section B
    b2_base = deep_data.get("B1a_2L_conductance", {}).get("runs")
    b3_base = deep_data.get("B2a_3L_plasticity_replay", {}).get("runs")
    lines.extend(
        [
            "---",
            "",
            "## Section B — Deep Moving Dot (2L & 3L): Conductance, Credit Assignment & ON/OFF (`10k` steps, 3 seeds `42..44`)",
            "",
            "| ID | Variant | Eval MSE | MSE Impr % | `Δ MSE vs Base` | Pos Acc % | Dead Hidden % | Time (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for vid, entry in deep_data.items():
        runs = entry["runs"]
        if vid == "B1a_2L_conductance":
            delta_str = "2L Baseline (ON)"
        elif vid == "B1b_2L_additive":
            delta_str = _fmt_delta_pair(
                runs, b2_base, ("mse_impr_pct",), "+.1f", " pts"
            )
        elif vid == "B2a_3L_plasticity_replay":
            delta_str = "3L Baseline (ON)"
        else:
            delta_str = _fmt_delta_pair(
                runs, b3_base, ("mse_impr_pct",), "+.1f", " pts"
            )
        lines.append(
            f"| `{vid}` | {entry['desc']} | "
            f"{fmt_ms([r['eval_mse'] for r in runs], '.5f')} | "
            f"{fmt_ms([r['mse_impr_pct'] for r in runs], '+.1f', '%')} | "
            f"{delta_str} | "
            f"{fmt_ms([r['pos_acc_pct'] for r in runs], '.1f', '%')} | "
            f"{fmt_ms([r['dead_hid_pct'] for r in runs], '.1f', '%')} | "
            f"{fmt_ms([r['runtime_s'] for r in runs], '.1f')} |"
        )
    lines.append("")

    # Section C
    c_base = pong_data.get("C1_full_3fp", {}).get("runs")
    lines.extend(
        [
            "---",
            "",
            f"## Section C — `16×16` Pong Ablations & CNN V1 Comparison (`8ch V1_2 / 2ch L_sm`, `15k` steps, 3 seeds `42..44`, 50-ep eval, `PadW={paddle_width}`)",
            "",
            "| ID | Variant | Playfield `IntMSE %` | Playfield `IntRMS %` | Train Hit % | 50-Ep Eval Hit % | `Δ vs Base` (`IntMSE` / `Hit`) | `both>0.95` | Time (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for vid, entry in pong_data.items():
        runs = entry["runs"]
        has_motor = not math.isnan(runs[0].get("train_hit_pct", float("nan")))
        tr = (
            fmt_ms([r["train_hit_pct"] for r in runs], ".1f", "%")
            if has_motor
            else "--"
        )
        ev = (
            fmt_ms([r["eval_hit_pct"] for r in runs], ".1f", "%") if has_motor else "--"
        )
        bo = (
            fmt_ms([r["both_one_pct"] for r in runs], ".1f", "%") if has_motor else "--"
        )
        if vid == "C1_full_3fp":
            delta_str = "Baseline (ON)"
        elif has_motor:
            delta_str = _fmt_delta_pair(
                runs, c_base, ("int_mse_gain_pct", "eval_hit_pct"), "+.1f", " pts"
            )
        else:
            delta_str = (
                _fmt_delta_pair(runs, c_base, ("int_mse_gain_pct",), "+.1f", " pts")
                + " / --"
            )
        lines.append(
            f"| `{vid}` | {entry['desc']} | "
            f"{fmt_ms([r['int_mse_gain_pct'] for r in runs], '+.1f', '%')} | "
            f"{fmt_ms([r['int_rms_gain_pct'] for r in runs], '+.1f', '%')} | "
            f"{tr} | {ev} | {delta_str} | {bo} | "
            f"{fmt_ms([r['runtime_s'] for r in runs], '.1f')} |"
        )
    lines.extend(
        [
            "",
            "> [!NOTE]",
            "> **Interpreting positive `IntMSE` deltas in motor-impaired/undamped cells (`C3`, `C3b`, `C4`, `C8`, `C9`) against the `C1_full_3fp` baseline (`+68.1% IntMSE` / `72.0% Eval Hit`):**",
            "> - **`C3_additive` (`+1.8 pts IntMSE`, `-8.1 pts Hit`), `C3b_additive_lmotor_softmax` (`+2.0 pts IntMSE`, `-15.9 pts Hit`), `C4_unlocked_gaba` (`+2.9 pts IntMSE`, `-7.8 pts Hit`), & `C8_non_tonic_lmotor` (`+5.0 pts IntMSE`, `-47.7 pts Hit`):** Removing conductance shunting (`C3`/`C3b`), unlocking `GABA_A` biases (`C4`), or removing tonic `L_motor` baseline (`C8`) degrades or crashes closed-loop motor control (`63.9%` / `56.1%` / `64.1%` / `24.2%` vs `72.0%`, with `C3` co-saturating both motor outputs `10.6%` of steps), which eliminates paddle-induced ball bounces and leaves `V1` predicting simpler near-linear trajectories at `15k`. As Section B shows (`B1`, `B2`), conductance shunting is also mandatory for deep multi-layer credit assignment (`-52.2 pts` / `-35.3 pts`).",
            "> - **`C9_no_kd` (`+2.6 pts IntMSE`, `-6.7 pts Train Hit`, `+0.2 pts Eval Hit`):** At the short `15k` horizon, disabling derivative damping (`K_D=0`) lowers online training hit rate (`51.4% ± 1.8%` vs `58.1% ± 3.2%`) while matching held-out Eval Hit (`72.2%` vs `72.0%`) and nudging `IntMSE` `+2.6 pts` (`+70.8%` vs `+68.1%`); long-horizon `40k` `K_D` comparisons are logged in [`EXPERIMENT_PONG_V1_CEREBELLAR.md`](EXPERIMENT_PONG_V1_CEREBELLAR.md).",
            "",
        ]
    )

    # Section D
    lines.extend(
        [
            "---",
            "",
            f"## Section D — Final Long-Running Pong (`40,000` steps × 5 seeds, `16ch V1_2 / 2ch L_sm`, 100-ep top-spawn eval, `PadW={paddle_width}`)",
        ]
    )
    raw_v59_runs = v59_data.get("D2_v59_40k", {}).get("runs", [])
    v59_by_seed = {int(r["seed"]): r for r in raw_v59_runs}
    v59_runs = [v59_by_seed[s] for s in sorted(v59_by_seed)]
    if v59_runs:
        lines.extend(
            [
                "",
                f"### `D2`: `V59` Canonical 2-Channel `L_0` + Unified Eq. 3.1 Lateral `GABA_A` Conductance (`gamma=1.0`, zero `softmax`, `PadW={paddle_width}`, `seeds = 42..46`)",
                "",
                "| Seed | Train Hit % (`Hits/Misses`) | Peak Eval Hit % | 100-Ep Eval Hit % | `IntMSE %` | `IntRMS %` | `AbsIntErr` | `both>0.95` | Time (s) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in v59_runs:
            seed_i = int(r["seed"])
            hm = f"{int(r.get('play_hits', 0))}/{int(r.get('play_misses', 0))}"
            lines.append(
                f"| `{seed_i}` | {r['train_hit_pct']:.1f}% ({hm}) | "
                f"{r['peak_eval_hit_pct']:.1f}% | **{r['eval_hit_pct']:.1f}%** | "
                f"{r['int_mse_gain_pct']:+.1f}% | {r['int_rms_gain_pct']:+.1f}% | "
                f"{r['abs_lat_err']:.2f} | {r['both_one_pct']:.1f}% | {r['runtime_s']:.1f} |"
            )
        lines.append(
            f"| **Mean ± Std** | **{fmt_ms([r['train_hit_pct'] for r in v59_runs], '.1f', '%')}** | "
            f"**{fmt_ms([r['peak_eval_hit_pct'] for r in v59_runs], '.1f', '%')}** | "
            f"**{fmt_ms([r['eval_hit_pct'] for r in v59_runs], '.1f', '%')}** | "
            f"**{fmt_ms([r['int_mse_gain_pct'] for r in v59_runs], '+.1f', '%')}** | "
            f"**{fmt_ms([r['int_rms_gain_pct'] for r in v59_runs], '+.1f', '%')}** | "
            f"{fmt_ms([r['abs_lat_err'] for r in v59_runs], '.2f')} | "
            f"{fmt_ms([r['both_one_pct'] for r in v59_runs], '.1f', '%')} | "
            f"{fmt_ms([r['runtime_s'] for r in v59_runs], '.1f')} |"
        )

    lines.extend(
        [
            "",
            "### Reproduction CLI for Final 40k Model (`V59`, Canonical 2-Ch `L_0` + Unified Lateral `GABA_A`)",
            "",
            "```bash",
            "python -m experiments.pong.train_pong \\",
            "  --observations 40000 --eval-interval 2000 --eval-episodes 24 \\",
            f"  --v1-2-channels 16 --sm-channels 2 --paddle-width {paddle_width} --seed 42 \\",
            f"  --save-weights {out_dir}/v59_40k_seed42.pt",
            "```",
            "",
            "---",
            "",
            "## Key Paper 1 Takeaways",
            "",
            "1. **Sparse, Wide & Eligible Beats Dense & Unfiltered (`A2`, `A6`, `A7`):** Freezing hidden layers cuts Moving Dot `Pos Acc` by **-64.6 pts** (`91.7% -> 27.1%`). Matching total synapses in a dense narrow layer (`64 @ 100%` vs `256 @ 25%`) drops **-34.1 pts** (`57.6%`), and updating inactive edges without `q_ij > 0` gating drops **-15.1 pts** (`76.6%`) while halving active-edge sparsity (`7.4% -> 3.7%`).",
            "2. **Plasticity-Replay Unlocks Multi-Layer Credit Assignment (`B2a` vs `B2c`, `B2d`):** In 3-layer Moving Dot, using local synaptic plasticity requests (`Δw` proxy) maintains `53.1%` hidden activity and `+35.3%` MSE improvement, whereas naive `1/w` inverse replay kills **100.0%** of hidden neurons (`+0.0%` MSE) and frozen hidden layers stall at `+0.5%`.",
            "3. **Excitatory Synaptic Bias Is Essential Under Closed-Loop Pong (`A5b` vs `C5`):** On simple `6×6` Moving Dot, removing `b_ij` increases active edges and helps (`+9.1 pts`); on `16×16` Pong (`V59`), removing `b_ij` collapses Eval Hit Rate by **-43.9 pts** (`72.0% -> 28.0%`), cuts `IntMSE` by **-22.5 pts** (`+68.1% -> +45.6%`), nearly doubles motor co-saturation (`2.9% -> 5.7%`), and slows compute **1.26×** (`171.6s -> 215.5s`).",
            "4. **Conductance Integration, Locked `GABA_A`, & Tonic `L_motor` Protect Deep Stacks and Disinhibitory Control (`B1`, `B2`, `C3`, `C4`, `C8`):** Additive integration collapses 2L/3L Moving Dot (`-52.2 pts` / `-35.3 pts`) and degrades Pong Eval Hit by **-8.1 pts** (`72.0% -> 63.9%`, spiking `both>0.95` **3.7×** to `10.6%`; **-15.9 pts** to `56.1%` even with softmax on `L_motor` in `C3b`). Unlocking `GABA_A` biases (`C4`) drops Eval Hit **-7.8 pts** (`64.1% ± 7.8%`), and removing tonic pacemaker rest (`C8`) collapses Pong to random (**-47.7 pts**, `24.2%`).",
            "5. **Pure Eq. 3.1 Lateral `GABA_A` Conductance Beats Masked-Softmax, Hard `argmax`, and Weak `γ=0.5` WTA (`C7a–d`):** Removing lateral inhibition (`C7c`) drops `-41.3 pts` `IntMSE` / `-37.3 pts` Hit (`34.7%`), halving `γ=0.5` (`C7d`) drops `-23.2 pts` `IntMSE` / `-24.5 pts` Hit (`47.5%`), hard `argmax` (`C7b`) drops `-17.3 pts` `IntMSE` / `-10.6 pts` Hit (`61.4%`), and legacy masked-softmax (`C7a`) drops `-6.8 pts` `IntMSE` (`+61.3%`) / `-0.4 pts` Hit (`71.6%`, `189.2s`), whereas unified Eq. 3.1 `V59` (`C1`, `γ=1.0`, zero `softmax`) achieves **`+68.1% ± 1.9%`** `IntMSE` and **`72.0% ± 6.4%`** Eval Hit (`171.6 ± 8.7s`).",
            "6. **Rectified ON/OFF, Adaptive `K_P`, & Integral `K_I` Contributions (`B3`, `C6`, `C10`, `C11`):** Replacing per-channel rectified ON/OFF targets with net difference `[e, -e]` drops `-7.3 pts` MSE on 3L Moving Dot (`B3`) and **`-13.6 pts` `IntMSE` / `-6.5 pts` Hit** on Pong (`C6`: `+54.6% / 65.4%`). Switching to cosine `K_P` (`C10a`: `-2.2 pts` `IntMSE` / `-0.3 pts` Hit) or zeroing `K_I` (`C11`: `-1.3 pts` `IntMSE` / `-1.6 pts` Train Hit, `+3.2 pts` Eval Hit) trims `15k` visual prediction accuracy while `C10b_fixed_kp` remains within `-0.1 pts` `IntMSE` / `+0.4 pts` Hit at `15k`.",
            "7. **Unshared BILP `V59` vs. Weight-Shared Backprop CNN (`C2` & Section D):** Weight-shared online CNNs (`~196×` spatial reuse) reach `+89.5%` (SGD) / `+94.2%` (Adam) `IntMSE`; our unshared, sign-constrained, backprop-free `V59` (`PadW=3`, pure 2-channel `L_0` `[ON, OFF]`) reaches **`+79.3% ± 0.6%`** `IntMSE` (**`+54.5% ± 0.7%`** `IntRMS`) over `40k` steps while solving the closed-loop task at **`70.7% ± 0.8%`** Train Hit Rate and **`70.9% ± 7.6%`** 100-episode held-out Eval Hit Rate (**`83.2% ± 7.3%`** peak mean, up to **`94.6%`**).",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote Paper 1 ablation report to: {report_path}")


# -----------------------------------------------------------------------------
# CLI entrypoint
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 1 ablation & benchmark runner")
    parser.add_argument(
        "--section",
        choices=("all", "moving_dot", "deep", "pong", "final_pong", "compile"),
        default="all",
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--md-obs", type=int, default=10_000)
    parser.add_argument("--pong-obs", type=int, default=15_000)
    parser.add_argument("--final-obs", type=int, default=40_000)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("artifacts/paper1_ablations")
    )
    parser.add_argument("--report", type=Path, default=Path("PAPER1_ABLATIONS.md"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--pong-json", type=str, default="pong.json")
    parser.add_argument("--final-json", type=str, default="final_v59.json")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--paddle-width", type=int, default=3)
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    if args.section in ("all", "moving_dot"):
        run_section_moving_dot(args.out_dir, seeds=args.seeds, observations=args.md_obs)
    if args.section in ("all", "deep"):
        run_section_deep(args.out_dir, seeds=args.seeds, observations=args.md_obs)
    if args.section in ("all", "pong"):
        run_section_pong(
            args.out_dir,
            seeds=args.seeds,
            observations=args.pong_obs,
            paddle_width=args.paddle_width,
            only=args.only,
            json_name=args.pong_json,
        )
    if args.section in ("all", "final_pong"):
        run_section_final_pong(
            args.out_dir,
            seeds=args.seeds,
            observations=args.final_obs,
            paddle_width=args.paddle_width,
            seed_start=args.seed_start,
            json_name=args.final_json,
        )

    if not args.skip_compile:
        compile_markdown(args.out_dir, args.report, paddle_width=args.paddle_width)


if __name__ == "__main__":
    main()
