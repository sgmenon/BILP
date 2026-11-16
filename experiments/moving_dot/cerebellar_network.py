"""Cerebellar predictive network with multi-order dynamics and self-supervised feedback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import ceil, isqrt
from typing import Callable

import torch
from torch import Tensor

from experiments.common.adaptive_correction import PICorrection
from experiments.common.sparse_connections import (
    OpponentFeedbackLayer,
    SparseConnectionLayer,
)


@dataclass(frozen=True)
class CerebellarRecord:
    """Forward execution record of all layers for one time step."""

    frame: Tensor
    velocity_l0: Tensor
    acceleration_l1: Tensor
    embedding_l2: Tensor
    granule_lg: Tensor
    purkinje_lp: Tensor
    predicted_velocity_l0: Tensor
    predicted_embedding_l2: Tensor | None = None
    feedback_lp: Tensor | None = None
    baseline_velocity_l0: Tensor | None = None
    refinement_velocity_l0: Tensor | None = None

    @property
    def comparator_lfb(self) -> Tensor:
        """Backwards compatibility alias for the feedback prediction stream."""
        return self.feedback_lp if self.feedback_lp is not None else self.purkinje_lp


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
        # Pair weights and biases across ON/OFF targets
        weight_pairs = self.weight.view(stream_size, 2, source_count)
        bias_pairs = self.bias.view(stream_size, 2, source_count)
        weight_pairs[:, 1, :].copy_(weight_pairs[:, 0, :])
        bias_pairs[:, 1, :].copy_(bias_pairs[:, 0, :])

        # Filter edges to channel-local comparison: stream_a[k] and stream_b[k] to column k
        col_target = self.target_index // 2
        col_source_a = self.source_index
        col_source_b = self.source_index - stream_size
        keep_a = (self.source_index < stream_size) & (col_source_a == col_target)
        keep_b = (self.source_index >= stream_size) & (col_source_b == col_target)
        self.filter_edges(keep_a | keep_b)

    def edge_sign(self, source_sign: Tensor | None = None) -> Tensor:
        """Intrinsic opponent signs:

        Input A (source < stream_size):
            +1 for ON (target % 2 == 0)
            -1 for OFF (target % 2 == 1)
        Input B (source >= stream_size):
            -1 for ON (target % 2 == 0)
            +1 for OFF (target % 2 == 1)
        """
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


class CerebellarMovingDotPredictor:
    """Multi-block predictive network:

    L0 (Velocity) -> L1 (Acceleration) -> Lfb (Comparator) -> L2 (Embedding)
      -> Lg (Granule expansion) -> Lp (Purkinje prediction) -> Lout (Velocity prediction)
    """

    def __init__(
        self,
        grid_size: int,
        *,
        embedding_size: int | None = None,
        granule_size: int | None = None,
        purkinje_size: int | None = None,
        embedding_side: int | None = None,
        granule_side: int | None = None,
        purkinje_side: int | None = None,
        connectivity_ratio: float = 1.0,
        granule_connectivity: float | None = None,
        embedding_connectivity: float | None = None,
        locality_sigma: float = 0.40,
        inhibitory_fraction: float = 0.06,
        recent_activity_gain: float = 1e-3,
        sliding_threshold_gain: float = 2e-5,
        minimum_ais_gain_ratio: float = 0.25,
        maximum_ais_gain_ratio: float = 4.0,
        seed: int = 42,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 20.0,
    ) -> None:
        self.grid_size = grid_size
        self.pixel_count = grid_size * grid_size

        if embedding_side is not None:
            self.embedding_side = embedding_side
            self.embedding_size = embedding_side * embedding_side
        elif embedding_size is not None:
            self.embedding_size = embedding_size
            self.embedding_side = int(isqrt(embedding_size))
        else:
            self.embedding_side = 16
            self.embedding_size = 256

        if granule_side is not None:
            self.granule_side = granule_side
            self.granule_size = granule_side * granule_side
        elif granule_size is not None:
            self.granule_size = granule_size
            self.granule_side = int(isqrt(granule_size))
        else:
            self.granule_side = 40
            self.granule_size = 1600

        self.connectivity_ratio = connectivity_ratio
        self.seed = seed
        self.granule_connectivity = (
            granule_connectivity
            if granule_connectivity is not None
            else connectivity_ratio
        )
        self.embedding_connectivity = (
            embedding_connectivity
            if embedding_connectivity is not None
            else connectivity_ratio
        )
        self.locality_sigma = locality_sigma
        self.inhibitory_fraction = inhibitory_fraction
        self.recent_activity_gain = recent_activity_gain
        self.sliding_threshold_gain = sliding_threshold_gain
        self.minimum_ais_gain_ratio = minimum_ais_gain_ratio
        self.maximum_ais_gain_ratio = maximum_ais_gain_ratio
        self.weight_learning_rate = weight_learning_rate
        self.bias_proportional_gain = bias_proportional_gain
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.device = torch.device("cpu")

        generator = torch.Generator().manual_seed(seed)

        # L0: Velocity layer (raw frame -> ON/OFF velocity pairs, channel-local, unit gain)
        self.l0 = OpponentFeedbackLayer(
            sensory_source_count=self.pixel_count,
            column_count=self.pixel_count,
            generator=generator,
            channel_local=True,
        )
        self.l0.weight.fill_(1.0)
        self.l0.bias.zero_()
        self.l0.balance_feedback()
        self.l0_size = 2 * self.pixel_count

        # L1: Acceleration layer (velocity L0 -> ON/OFF acceleration pairs, channel-local, unit gain)
        self.l1 = OpponentFeedbackLayer(
            sensory_source_count=self.l0_size,
            column_count=self.l0_size,
            generator=generator,
            channel_local=True,
        )
        self.l1.weight.fill_(1.0)
        self.l1.bias.zero_()
        self.l1.balance_feedback()
        self.l1_size = 2 * self.l0_size

        # Purkinje representation dimension (2D sheet if purkinje_side/size given, else L0 size)
        if purkinje_side is not None:
            self.purkinje_side = purkinje_side
            self.purkinje_size = purkinje_side * purkinje_side
            lp_channels = 1
        elif purkinje_size is not None:
            self.purkinje_size = purkinje_size
            self.purkinje_side = int(isqrt(purkinje_size))
            lp_channels = (
                1
                if self.purkinje_side * self.purkinje_side == self.purkinje_size
                else 2
            )
        else:
            self.purkinje_size = self.l0_size
            self.purkinje_side = int(isqrt(self.purkinje_size))
            lp_channels = 2

        self.lfb = TwoInputComparatorLayer(
            stream_size=self.l0_size,
            generator=generator,
        )
        self.lfb_size = 2 * self.l0_size

        # 2D Cartesian coordinates for retinotopic wiring:
        l0_coords = count_coordinates(self.l0_size, 2)
        l1_coords = count_coordinates(self.l1_size, 4)
        lp_coords = count_coordinates(self.purkinje_size, lp_channels)

        # L2 integrates: [L0 velocity, L1 acceleration, Lp[t-1] recurrent expectation]
        l2_tgt_coords = count_coordinates(self.embedding_size, 1)
        gran_tgt_coords = count_coordinates(self.granule_size, 1)

        # L2: Motion-coincidence embedding with stream-balanced 2D Gaussian retinotopic locality
        l2_source_size = self.l0_size + self.l1_size + self.purkinje_size
        self.l2 = SparseConnectionLayer(
            source_count=l2_source_size,
            target_count=self.embedding_size,
            generator=generator,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=1.0,
        )
        if self.embedding_connectivity < 1.0:
            sensory_conn = max(
                self.embedding_connectivity, min(1.0, 9.0 / self.pixel_count)
            )
            m_l0 = build_spatial_mask(
                l0_coords, l2_tgt_coords, sensory_conn, self.locality_sigma, generator
            ).view(self.embedding_size, self.l0_size)
            m_l1 = build_spatial_mask(
                l1_coords,
                l2_tgt_coords,
                self.embedding_connectivity,
                self.locality_sigma,
                generator,
            ).view(self.embedding_size, self.l1_size)
            m_lp = build_spatial_mask(
                lp_coords,
                l2_tgt_coords,
                self.embedding_connectivity,
                self.locality_sigma,
                generator,
            ).view(self.embedding_size, self.purkinje_size)
            mask_l2 = torch.cat([m_l0, m_l1, m_lp], dim=1).flatten()
            self.l2.filter_edges(mask_l2)

        # Lg: Cerebellar Granule expansion with 2D Gaussian retinotopic locality
        self.lg = SparseConnectionLayer(
            source_count=self.embedding_size,
            target_count=self.granule_size,
            generator=generator,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=1.0,
        )
        if self.granule_connectivity < 1.0:
            mask_lg = build_spatial_mask(
                l2_tgt_coords,
                gran_tgt_coords,
                self.granule_connectivity,
                self.locality_sigma,
                generator,
            )
            self.lg.filter_edges(mask_lg)

        # Lg -> L2_pred: Next-frame embedding prediction from Granule
        self.lg_pred = SparseConnectionLayer(
            source_count=self.granule_size,
            target_count=self.embedding_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        if self.granule_connectivity < 1.0:
            mask_lg_pred = build_spatial_mask(
                gran_tgt_coords,
                l2_tgt_coords,
                self.granule_connectivity,
                self.locality_sigma,
                generator,
            )
            self.lg_pred.filter_edges(mask_lg_pred)

        # Lp: Purkinje readout with 2D Gaussian retinotopic locality
        self.lp = SparseConnectionLayer(
            source_count=self.granule_size,
            target_count=self.purkinje_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        if self.connectivity_ratio < 1.0:
            mask_lp = build_spatial_mask(
                gran_tgt_coords,
                lp_coords,
                self.connectivity_ratio,
                self.locality_sigma,
                generator,
            )
            self.lp.filter_edges(mask_lp)

        # Lout: Predictive residual translator driven by Purkinje Lp
        self.lout = SparseConnectionLayer(
            source_count=self.purkinje_size,
            target_count=self.l0_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        lout_conn = max(self.connectivity_ratio, 0.25)
        if lout_conn < 1.0:
            mask_lout = build_spatial_mask(
                lp_coords,
                l0_coords,
                lout_conn,
                self.locality_sigma,
                generator,
            )
            self.lout.filter_edges(mask_lout)

        # L2 -> L0[t+1]: Fast 1-hop velocity predictor from L2 refined by cerebellar Lg -> Lp -> Lout
        self.l2_vel_head = SparseConnectionLayer(
            source_count=self.embedding_size,
            target_count=self.l0_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=1.0,
        )
        if lout_conn < 1.0:
            mask_l2_vel = build_spatial_mask(
                l2_tgt_coords,
                l0_coords,
                lout_conn,
                self.locality_sigma,
                generator,
            )
            self.l2_vel_head.filter_edges(mask_l2_vel)

        self.layers = [
            self.l0,
            self.l1,
            self.l2,
            self.lg,
            self.lp,
            self.lout,
            self.lg_pred,
            self.l2_vel_head,
        ]

        # Fixed excitatory/inhibitory outgoing neuron signs for hidden sheets
        type_generator = torch.Generator().manual_seed(seed + 1_000_003)

        def _sample_neuron_signs(count: int) -> Tensor:
            inhibitory_count = round(self.inhibitory_fraction * count)
            signs = torch.ones(count)
            if inhibitory_count > 0:
                selected = torch.randperm(count, generator=type_generator)[
                    :inhibitory_count
                ]
                signs[selected] = -1.0
            return signs

        self.l2_output_sign = _sample_neuron_signs(self.embedding_size)
        self.lg_output_sign = _sample_neuron_signs(self.granule_size)
        self.lp_output_sign = _sample_neuron_signs(self.purkinje_size)
        l2_source_sign = torch.cat(
            [
                torch.ones(self.l0_size + self.l1_size),
                self.lp_output_sign,
            ]
        )
        self.layer_source_signs: list[Tensor | None] = [
            None,
            None,
            l2_source_sign,
            self.l2_output_sign,
            self.lg_output_sign,
            self.lp_output_sign,
            self.lg_output_sign,
            self.l2_output_sign,
        ]

        # Controllers for connection-bias PI updates
        self.controllers = [
            PICorrection(
                layer.edge_count,
                proportional_gain=bias_proportional_gain,
                integral_gain=bias_integral_gain,
                integral_decay=bias_integral_decay,
                integral_limit=bias_integral_limit,
            )
            for layer in self.layers
        ]

        # Fast/slow squared-activity EMA homeostasis and AIS thresholds (BCM-style)
        self.ais_threshold = [torch.zeros(layer.target_count) for layer in self.layers]
        self.recent_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.sliding_activity_threshold = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.baseline_squared_activity = [
            torch.zeros(layer.target_count) for layer in self.layers
        ]
        self.neuron_bias_proportional_gain = [
            torch.full((layer.target_count,), self.bias_proportional_gain)
            for layer in self.layers
        ]

        # Basket-cell lateral inhibition mask within Lp matched to connectivity_ratio radius
        if self.connectivity_ratio < 1.0 and self.purkinje_size >= 4:
            basket_radius = 0.5 * math.sqrt(self.connectivity_ratio)
            lp_dist = torch.cdist(lp_coords, lp_coords, p=2)
            self.purkinje_basket_neighbor_mask: Tensor | None = (lp_dist > 0) & (
                lp_dist <= basket_radius
            )
        else:
            self.purkinje_basket_neighbor_mask = None

        # Discrete-time state buffers
        self.previous_lp = torch.zeros(self.purkinje_size)
        self.previous_fb_error = torch.zeros(self.purkinje_size)
        self.purkinje_recent_activity_gain: float = max(recent_activity_gain, 0.01)
        self.purkinje_target_activity: float = 0.15

    def to(self, device: torch.device | str) -> CerebellarMovingDotPredictor:
        self.device = torch.device(device)
        for layer in self.layers:
            layer.to(self.device)
        for controller in self.controllers:
            controller.to(self.device)
        self.l2_output_sign = self.l2_output_sign.to(self.device)
        self.lg_output_sign = self.lg_output_sign.to(self.device)
        self.lp_output_sign = self.lp_output_sign.to(self.device)
        self.layer_source_signs = [
            None if s is None else s.to(self.device) for s in self.layer_source_signs
        ]
        self.ais_threshold = [t.to(self.device) for t in self.ais_threshold]
        self.recent_squared_activity = [
            a.to(self.device) for a in self.recent_squared_activity
        ]
        self.sliding_activity_threshold = [
            t.to(self.device) for t in self.sliding_activity_threshold
        ]
        self.baseline_squared_activity = [
            b.to(self.device) for b in self.baseline_squared_activity
        ]
        self.neuron_bias_proportional_gain = [
            g.to(self.device) for g in self.neuron_bias_proportional_gain
        ]
        self.previous_lp = self.previous_lp.to(self.device)
        self.previous_fb_error = self.previous_fb_error.to(self.device)
        if self.purkinje_basket_neighbor_mask is not None:
            self.purkinje_basket_neighbor_mask = self.purkinje_basket_neighbor_mask.to(
                self.device
            )
        return self

    def save(self, path: Path | str) -> Path:
        """Serialize configuration, trained synaptic weights, biases, and controller states."""
        from pathlib import Path

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "config": {
                "grid_size": self.grid_size,
                "embedding_size": self.embedding_size,
                "granule_size": self.granule_size,
                "purkinje_size": self.purkinje_size,
                "embedding_side": self.embedding_side,
                "granule_side": self.granule_side,
                "purkinje_side": (
                    self.purkinje_side
                    if self.purkinje_side * self.purkinje_side == self.purkinje_size
                    else None
                ),
                "connectivity_ratio": self.connectivity_ratio,
                "granule_connectivity": self.granule_connectivity,
                "embedding_connectivity": self.embedding_connectivity,
                "locality_sigma": self.locality_sigma,
                "inhibitory_fraction": self.inhibitory_fraction,
                "recent_activity_gain": self.recent_activity_gain,
                "sliding_threshold_gain": self.sliding_threshold_gain,
                "minimum_ais_gain_ratio": self.minimum_ais_gain_ratio,
                "maximum_ais_gain_ratio": self.maximum_ais_gain_ratio,
                "weight_learning_rate": self.weight_learning_rate,
                "minimum_weight": self.minimum_weight,
                "maximum_weight": self.maximum_weight,
                "bias_proportional_gain": self.controllers[0].proportional_gain,
                "bias_integral_gain": self.controllers[0].integral_gain,
                "bias_integral_decay": self.controllers[0].integral_decay,
                "bias_integral_limit": self.controllers[0].integral_limit,
                "seed": self.seed,
            },
            "layers": [
                {
                    "weight": layer.weight.detach().cpu(),
                    "bias": layer.bias.detach().cpu(),
                    "source_index": layer.source_index.detach().cpu(),
                    "target_index": layer.target_index.detach().cpu(),
                }
                for layer in self.layers
            ],
            "controllers": [
                {"integral": c.integral.detach().cpu()} for c in self.controllers
            ],
            "ais_threshold": [t.detach().cpu() for t in self.ais_threshold],
            "recent_squared_activity": [
                a.detach().cpu() for a in self.recent_squared_activity
            ],
            "sliding_activity_threshold": [
                t.detach().cpu() for t in self.sliding_activity_threshold
            ],
            "baseline_squared_activity": [
                b.detach().cpu() for b in self.baseline_squared_activity
            ],
            "neuron_bias_proportional_gain": [
                g.detach().cpu() for g in self.neuron_bias_proportional_gain
            ],
        }
        torch.save(data, save_path)
        return save_path

    @classmethod
    def load(
        cls, path: Path | str, device: torch.device | str = "cpu"
    ) -> CerebellarMovingDotPredictor:
        """Instantiate and load a trained predictor from disk."""
        data = torch.load(path, map_location=device, weights_only=False)
        model = cls(**data["config"]).to(device)
        for layer, saved in zip(model.layers, data["layers"]):
            layer.source_index = saved["source_index"].to(device)
            layer.target_index = saved["target_index"].to(device)
            layer.weight = saved["weight"].to(device)
            layer.bias = saved["bias"].to(device)
        for c, saved in zip(model.controllers, data["controllers"]):
            c.integral = saved["integral"].to(device)
        if "ais_threshold" in data:
            for idx, t in enumerate(data["ais_threshold"]):
                if idx < len(model.ais_threshold):
                    model.ais_threshold[idx] = t.to(device)
        if "recent_squared_activity" in data:
            for idx, a in enumerate(data["recent_squared_activity"]):
                if idx < len(model.recent_squared_activity):
                    model.recent_squared_activity[idx] = a.to(device)
        if "sliding_activity_threshold" in data:
            for idx, t in enumerate(data["sliding_activity_threshold"]):
                if idx < len(model.sliding_activity_threshold):
                    model.sliding_activity_threshold[idx] = t.to(device)
        if "baseline_squared_activity" in data:
            for idx, b in enumerate(data["baseline_squared_activity"]):
                if idx < len(model.baseline_squared_activity):
                    model.baseline_squared_activity[idx] = b.to(device)
        if "neuron_bias_proportional_gain" in data:
            for idx, g in enumerate(data["neuron_bias_proportional_gain"]):
                if idx < len(model.neuron_bias_proportional_gain):
                    model.neuron_bias_proportional_gain[idx] = g.to(device)
        return model

    def reset_state(self) -> None:
        """Reset temporal state across transitions or between scenes."""
        self.l0.reset_state()
        self.l1.reset_state()
        self.previous_lp.zero_()
        self.previous_fb_error.zero_()

    def prime_state(self, first_frame: Tensor) -> None:
        """Initialize velocity and acceleration state from the first frame."""
        self.reset_state()
        frame_flat = first_frame.flatten().to(self.device)

        # Prime L0
        source_0 = torch.cat([frame_flat, self.l0.previous_feedback])
        self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(source_0).clone()

        # Prime L1
        l0_out, _ = self.l0.forward(source_0)
        source_1 = torch.cat([l0_out, self.l1.previous_feedback])
        self.l1.previous_feedback = self.l1.uninhibited_sensory_drive(source_1).clone()

    def _integrate_sparse_layer(self, layer_index: int, source: Tensor) -> Tensor:
        """Integrate signed dendritic edge contributions into soma drive before AIS thresholding."""
        layer = self.layers[layer_index]
        contribution = layer.edge_contribution(source)
        edge_sign = layer.edge_sign(self.layer_source_signs[layer_index])
        integrated = torch.zeros(
            layer.target_count,
            dtype=source.dtype,
            device=source.device,
        )
        integrated.scatter_add_(0, layer.target_index, edge_sign * contribution)
        return integrated

    def _apply_purkinje_basket_wta(self, activations: Tensor) -> Tensor:
        """Apply basket-cell lateral inhibition within spatial radius 0.5 * sqrt(connectivity_ratio)."""
        if self.purkinje_basket_neighbor_mask is None or not torch.any(activations > 0):
            return activations
        n = activations.numel()
        nbr_vals = torch.where(
            self.purkinje_basket_neighbor_mask,
            activations.unsqueeze(0),
            torch.zeros_like(activations).unsqueeze(0),
        )
        nbr_max = nbr_vals.max(dim=1).values
        idx = torch.arange(n, device=activations.device)
        nbr_min_tie_idx = (
            torch.where(
                self.purkinje_basket_neighbor_mask
                & (activations.unsqueeze(0) == nbr_max.unsqueeze(1)),
                idx.unsqueeze(0),
                n,
            )
            .min(dim=1)
            .values
        )
        is_winner = (activations > 0) & (
            (activations > nbr_max)
            | ((activations == nbr_max) & (idx < nbr_min_tie_idx))
        )
        return torch.where(is_winner, activations, torch.zeros_like(activations))

    def _forward_sparse_layer(self, layer_index: int, source: Tensor) -> Tensor:
        """Forward pass through a signed sparse layer with AIS threshold."""
        integrated = self._integrate_sparse_layer(layer_index, source)
        out = torch.relu(integrated - self.ais_threshold[layer_index])
        if layer_index == 4:
            out = self._apply_purkinje_basket_wta(out)
        return out

    def forward(self, current_frame: Tensor) -> CerebellarRecord:
        """Execute one discrete-time forward pass across all blocks."""
        frame_flat = current_frame.flatten().to(self.device)

        # 1. L0: Velocity
        source_0 = torch.cat([frame_flat, self.l0.previous_feedback])
        l0_out, _ = self.l0.forward(source_0)
        self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(source_0).clone()

        # 2. L1: Acceleration
        source_1 = torch.cat([l0_out, self.l1.previous_feedback])
        l1_out, _ = self.l1.forward(source_1)
        self.l1.previous_feedback = self.l1.uninhibited_sensory_drive(source_1).clone()

        # 3. Previous Purkinje prediction as feedback stream (Lfb = previous_lp)
        feedback_lp = self.previous_lp.clone()

        # 4. L2: Coincidence-gated motion embedding [L0 velocity, L1 acceleration, Lp[t-1]]
        l2_source = torch.cat([l0_out, l1_out, feedback_lp.clamp(0.0, 1.0)])
        l2_out = self._forward_sparse_layer(2, l2_source)

        # 5. Lg: Cerebellar Granule expansion
        lg_out = self._forward_sparse_layer(3, l2_out)

        # 6. Lg_pred: Next-frame embedding prediction from Granule
        predicted_l2 = self._forward_sparse_layer(6, lg_out)

        # 7. Lp: Purkinje prediction from Granule
        lp_out = self._forward_sparse_layer(4, lg_out)
        self.previous_lp = lp_out.clone()

        # 8. Two-stage velocity prediction: fast L2->L0 baseline + Purkinje->Lout refinement
        baseline_velocity = self._forward_sparse_layer(7, l2_out)
        refinement_velocity = self._forward_sparse_layer(5, lp_out)
        predicted_velocity = baseline_velocity + refinement_velocity

        return CerebellarRecord(
            frame=frame_flat,
            velocity_l0=l0_out,
            acceleration_l1=l1_out,
            embedding_l2=l2_out,
            granule_lg=lg_out,
            purkinje_lp=lp_out,
            predicted_velocity_l0=predicted_velocity,
            predicted_embedding_l2=predicted_l2,
            feedback_lp=feedback_lp,
            baseline_velocity_l0=baseline_velocity,
            refinement_velocity_l0=refinement_velocity,
        )

    def predict_next_frame(
        self,
        current_frame: Tensor,
        predicted_velocity_l0: Tensor,
    ) -> Tensor:
        """Reconstruct the predicted next sensory image frame from velocity prediction.

        predicted_delta = ON - OFF (scaled back to sensory range)
        x̂[t+1] = clamp(x[t] + predicted_delta, 0, 1)
        """
        pairs = predicted_velocity_l0.reshape(self.pixel_count, 2)
        scale = max(float(self.l0.weight.mean().item()), 1e-6)
        predicted_delta = (pairs[:, 0] - pairs[:, 1]) / scale
        flat_curr = current_frame.flatten().to(predicted_velocity_l0.device)
        return (
            (flat_curr + predicted_delta)
            .clamp(0.0, 1.0)
            .view(self.grid_size, self.grid_size)
        )

    def _update_bcm_activity(
        self,
        layer_index: int,
        recorded_target: Tensor,
        regulate_ais_threshold: bool = True,
    ) -> None:
        """Update fast and slow squared-activity EMAs and modulate per-neuron homeostasis."""
        activity_ema = self.recent_squared_activity[layer_index]
        activity_threshold = self.sliding_activity_threshold[layer_index]
        baseline = self.baseline_squared_activity[layer_index]
        squared_output = recorded_target.square()
        ema_gain = (
            self.purkinje_recent_activity_gain
            if layer_index == 4
            else self.recent_activity_gain
        )
        activity_ema.lerp_(squared_output, ema_gain)
        activity_threshold.lerp_(squared_output, self.sliding_threshold_gain)
        if torch.any(baseline > 0):
            activity_threshold.clamp_(min=0.5 * baseline, max=2.0 * baseline)

        activity_floor = (0.01 * activity_threshold.mean()).clamp_min(1e-6)
        activity_ratio = torch.sqrt(
            (activity_ema + activity_floor) / (activity_threshold + activity_floor)
        )
        gain_correction = 1.0 - activity_ratio
        bias_gain = self.neuron_bias_proportional_gain[layer_index]
        bias_gain.add_(
            self.sliding_threshold_gain * self.bias_proportional_gain * gain_correction
        ).clamp_(
            min=self.minimum_ais_gain_ratio * self.bias_proportional_gain,
            max=self.maximum_ais_gain_ratio * self.bias_proportional_gain,
        )
        if regulate_ais_threshold:
            rms_fast = torch.sqrt(activity_ema + 1e-12)
            rms_slow = torch.sqrt(activity_threshold + 1e-12)
            layer = self.layers[layer_index]
            upper_rel = 1.0 if layer_index == 4 else 2.0
            rel_err = (rms_fast - rms_slow) / rms_slow.clamp_min(1e-3)
            bias_drift = (
                0.1 * self.bias_proportional_gain * rel_err.clamp(-1.0, upper_rel)
            )
            if layer_index == 2 and torch.any(self.ais_threshold[2] > 0):
                self.ais_threshold[2].add_(bias_drift).clamp_min_(0.0)
            else:
                layer.bias.add_(bias_drift[layer.target_index]).clamp_min_(0.0)

    def _backout_source_error(
        self,
        layer_index: int,
        source: Tensor,
        recorded_target: Tensor,
        target_correction: Tensor,
        min_weight: float | None = None,
        learning_rate_scale: float = 1.0,
    ) -> Tensor:
        """Update layer and compute requested source changes via plasticity replay."""
        layer = self.layers[layer_index]
        controller = self.controllers[layer_index]
        src_active = source[layer.source_index] > 0
        if not torch.any(src_active):
            return torch.zeros_like(source)

        conn_density = layer.edge_count / max(
            layer.source_count * layer.target_count, 1
        )
        src_energy = float(source.square().sum().item()) * conn_density
        norm_factor = max(1.0, src_energy)

        bias_gain = self.neuron_bias_proportional_gain[layer_index]
        edge_sign = layer.edge_sign(self.layer_source_signs[layer_index])
        assigned = edge_sign * target_correction[layer.target_index] * src_active
        if self.bias_proportional_gain > 0:
            proportional_scale = (
                bias_gain[layer.target_index] / self.bias_proportional_gain
            )
        else:
            proportional_scale = 1.0
        deltas = controller.update(
            assigned / norm_factor,
            proportional_scale=proportional_scale,
        )
        controller.advance_cycle()
        layer.bias.sub_(deltas).clamp_min_(0.0)

        effective_lr = (self.weight_learning_rate * learning_rate_scale) / norm_factor
        weight_update = effective_lr * assigned * source[layer.source_index]
        default_min_w = max(
            self.minimum_weight, 0.1 * float(layer.weight.mean().item())
        )
        apply_soft_weight_update_(
            layer.weight,
            weight_update,
            minimum_weight=default_min_w if min_weight is None else min_weight,
            maximum_weight=self.maximum_weight,
        )

        source_correction_sum = torch.zeros_like(source)
        active_error_weight_sum = torch.zeros_like(source)
        has_error = (target_correction[layer.target_index].abs() > 1e-6) & src_active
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

    @staticmethod
    def _opponent_velocity_error(target_v: Tensor, pred_v: Tensor) -> Tensor:
        """Compute signed ON/OFF opponent velocity error from target and predicted L0 pairs."""
        t_pairs = target_v.view(-1, 2)
        p_pairs = pred_v.view(-1, 2)
        err = (t_pairs[:, 0] - t_pairs[:, 1]) - (p_pairs[:, 0] - p_pairs[:, 1])
        return torch.stack([err, -err], dim=1).flatten()

    def correct(
        self,
        record: CerebellarRecord,
        observed_next_velocity_l0: Tensor,
        observed_next_embedding_l2: Tensor | None = None,
    ) -> float:
        """Apply self-supervised physical error correction through learned predictive blocks.

        `L2 -> L0[t+1]` (`l2_vel_head`) learns the direct motion baseline, while the
        cerebellar loop (`Lg -> Lp -> Lout`) learns the residual refinement on top
        of it so total prediction is `baseline_velocity + refinement_velocity`.

        1. Update fast/slow squared-activity EMA homeostasis per neuron.
        2. `l2_vel_head` updates from direct baseline velocity error and backouts to L2.
        3. `Lout` updates from total velocity prediction error and backouts delta_lp to Purkinje.
        4. `Lp` updates from `Lout` backout and backouts delta_lg_from_lp to Granule.
        5. `Lg_pred` updates from next-L2 prediction error and backouts delta_lg_from_l2_pred to Granule.
        6. `Lg` updates from combined Granule error and backouts delta_l2_from_lg to L2.
        7. `L2` updates from combined velocity-head and Granule backout (L0/L1 remain fixed).
        """
        # 1. Fast/slow squared-activity EMA homeostasis
        obs_v = observed_next_velocity_l0.to(self.device)
        self._update_bcm_activity(2, record.embedding_l2, regulate_ais_threshold=True)
        self._update_bcm_activity(3, record.granule_lg, regulate_ais_threshold=True)
        self._update_bcm_activity(4, record.purkinje_lp, regulate_ais_threshold=True)
        self._update_bcm_activity(
            5, record.predicted_velocity_l0, regulate_ais_threshold=False
        )
        if record.predicted_embedding_l2 is not None:
            self._update_bcm_activity(
                6, record.predicted_embedding_l2, regulate_ais_threshold=False
            )
        baseline_velocity = (
            record.baseline_velocity_l0
            if record.baseline_velocity_l0 is not None
            else torch.zeros_like(record.predicted_velocity_l0)
        )
        self._update_bcm_activity(7, baseline_velocity, regulate_ais_threshold=False)

        # 2. Direct L2 -> L0[t+1] baseline velocity head update
        baseline_error = self._opponent_velocity_error(obs_v, baseline_velocity)
        delta_l2_from_vel_head = self._backout_source_error(
            7, record.embedding_l2, baseline_velocity, baseline_error
        )

        # 3. Output prediction error (target: observed next velocity)
        target_error = self._opponent_velocity_error(
            obs_v, record.predicted_velocity_l0
        )
        delta_lp_from_out = self._backout_source_error(
            5,
            record.purkinje_lp,
            record.predicted_velocity_l0,
            target_error,
            learning_rate_scale=0.5,
        )

        # 4. Purkinje error (from Lout backout)
        delta_lg_from_lp = self._backout_source_error(
            4, record.granule_lg, record.purkinje_lp, delta_lp_from_out
        )

        # 5. Granule next-L2 prediction error (Lg -> L2_pred)
        combined_lg_error = delta_lg_from_lp
        if (
            observed_next_embedding_l2 is not None
            and record.predicted_embedding_l2 is not None
        ):
            l2_pred_error = (
                observed_next_embedding_l2.to(self.device)
                - record.predicted_embedding_l2
            )
            delta_lg_from_l2_pred = self._backout_source_error(
                6, record.granule_lg, record.predicted_embedding_l2, l2_pred_error
            )
            combined_lg_error = combined_lg_error + 0.2 * delta_lg_from_l2_pred

        # 6. Granule update and backout to L2
        delta_l2_from_lg = self._backout_source_error(
            3, record.embedding_l2, record.granule_lg, combined_lg_error
        )

        # 7. L2 update combining direct baseline head and Granule residual feedback
        delta_l2 = delta_l2_from_vel_head + 0.2 * delta_l2_from_lg
        feedback_stream = (
            record.feedback_lp if record.feedback_lp is not None else record.purkinje_lp
        )
        l2_source = torch.cat(
            [
                record.velocity_l0,
                record.acceleration_l1,
                feedback_stream.clamp(0.0, 1.0),
            ]
        )
        self._backout_source_error(2, l2_source, record.embedding_l2, delta_l2)

        return float((obs_v - record.predicted_velocity_l0).square().mean().item())

    def _calibrate_bcm_state(self, layer_index: int, outputs: Tensor) -> None:
        """Initialize fast and slow squared-activity EMAs equally from calibration outputs."""
        target_sq = outputs.square().mean(dim=0)
        mean_sq = target_sq.mean().clamp_min(1e-6)
        target_sq = target_sq.clamp_min(0.25 * mean_sq)
        self.recent_squared_activity[layer_index].copy_(target_sq)
        self.sliding_activity_threshold[layer_index].copy_(target_sq)
        self.baseline_squared_activity[layer_index].copy_(target_sq)
        self.neuron_bias_proportional_gain[layer_index].fill_(
            self.bias_proportional_gain
        )

    def _calibrate_layer_thresholds(
        self,
        layer_index: int,
        samples: Tensor,
        target_activity: float = 0.20,
        scale_fan_in: bool = True,
    ) -> Tensor:
        """Set sparse gate thresholds via bisection to match target neuron activity, then normalize fan-in."""
        layer = self.layers[layer_index]
        self.ais_threshold[layer_index].zero_()
        pos_vals = samples[samples > 0]
        if layer_index == 2:
            # L2 receives binary/unit-scale transitions [L0, L1, Lp_fb];
            # keep small dendritic threshold so active inputs integrate at the soma AIS.
            layer.bias.copy_(layer.weight * 0.05)
        elif pos_vals.numel() > 0:
            base = float(pos_vals.mean().item())
            batch = samples[: min(64, len(samples))]
            lo, hi = 0.0, 4.0
            best_scale = 0.0
            best_diff = float("inf")
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                layer.bias.copy_(layer.weight * (mid * base))
                outs = torch.stack(
                    [self._forward_sparse_layer(layer_index, s) for s in batch]
                )
                act = float((outs > 0).to(torch.float32).mean().item())
                diff = abs(act - target_activity)
                if act > 0.0 and diff < best_diff:
                    best_diff = diff
                    best_scale = mid
                if act > target_activity:
                    lo = mid
                else:
                    hi = mid
            layer.bias.copy_(layer.weight * (best_scale * base))
        layer.normalize_active_fan_in(samples, scale_fan_in=scale_fan_in)
        outs = torch.stack(
            [self._forward_sparse_layer(layer_index, s) for s in samples]
        )
        pos_outs = outs[outs > 0]
        if pos_outs.numel() > 0:
            out_scale = min(
                max(0.2 / max(float(pos_outs.mean().item()), 1e-4), 0.2), 50.0
            )
            layer.weight.mul_(out_scale)
            layer.bias.mul_(out_scale)
            outs = outs * out_scale
        self._calibrate_bcm_state(layer_index, outs)
        return outs

    def calibrate(
        self,
        scenes: list[Tensor],
        *,
        quantile: float = 0.70,
    ) -> None:
        """Sequentially calibrate gate thresholds and scales across all functional blocks."""
        if not scenes or len(scenes[0]) < 2:
            raise ValueError("Calibration requires at least one multi-frame scene")

        # 1. Reset and sample forward stream for L2, Lg, Lp, Lout (open-loop baseline)
        zero_feedback = torch.zeros(self.purkinje_size, device=self.device)
        l2_samples: list[Tensor] = []
        for scene in scenes:
            self.prime_state(scene[0])
            for t in range(1, len(scene)):
                s0 = torch.cat(
                    [scene[t].flatten().to(self.device), self.l0.previous_feedback]
                )
                l0_out, _ = self.l0.forward(s0)
                self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(
                    s0
                ).clone()

                s1 = torch.cat([l0_out, self.l1.previous_feedback])
                l1_out, _ = self.l1.forward(s1)
                self.l1.previous_feedback = self.l1.uninhibited_sensory_drive(
                    s1
                ).clone()

                l2_s = torch.cat([l0_out, l1_out, zero_feedback])
                l2_samples.append(l2_s)

        # 2. Normalize and calibrate L2 (sparse coincidence-gated embedding sheet)
        l2_tensor = torch.stack(l2_samples)
        target_act = max(0.05, min(0.50, 1.0 - quantile))
        self.l2.bias.copy_(self.l2.weight * 0.05)
        self.l2.normalize_active_fan_in(l2_tensor, scale_fan_in=True)
        fb_start = self.l0_size + self.l1_size
        fb_end = fb_start + self.purkinje_size
        is_fb_edge = (self.l2.source_index >= fb_start) & (
            self.l2.source_index < fb_end
        )
        self.l2.weight[is_fb_edge] *= 0.02
        self.l2.bias[is_fb_edge] *= 0.02

        self.ais_threshold[2].zero_()
        integs = torch.stack([self._integrate_sparse_layer(2, s) for s in l2_tensor])
        ais_q = torch.quantile(integs, 0.85, dim=0).clamp_min(0.0)
        self.ais_threshold[2].copy_(ais_q)
        l2_outs = torch.stack([self._forward_sparse_layer(2, s) for s in l2_tensor])
        if float((l2_outs > 0).to(torch.float32).mean().item()) < 0.01:
            relaxed = (integs.median(dim=0).values * 0.5).clamp_min(0.0)
            self.ais_threshold[2].copy_(relaxed)
            l2_outs = torch.stack([self._forward_sparse_layer(2, s) for s in l2_tensor])
            if float((l2_outs > 0).to(torch.float32).mean().item()) < 0.01:
                self.ais_threshold[2].zero_()
                l2_outs = torch.stack(
                    [self._forward_sparse_layer(2, s) for s in l2_tensor]
                )
        pos_l2 = l2_outs[l2_outs > 0]
        if pos_l2.numel() > 0:
            out_scale = min(
                max(0.2 / max(float(pos_l2.mean().item()), 1e-4), 0.2), 50.0
            )
            self.l2.weight.mul_(out_scale)
            self.l2.bias.mul_(out_scale)
            self.ais_threshold[2].mul_(out_scale)
            l2_outs = l2_outs * out_scale
        self._calibrate_bcm_state(2, l2_outs)

        # 2b. Calibrate L2 -> L0 baseline velocity head quietly
        self.l2_vel_head.normalize_active_fan_in(l2_outs, scale_fan_in=True)
        self.l2_vel_head.calibrate_biases(lambda: l2_outs, quantile=0.85)
        self.l2_vel_head.weight.mul_(0.25)
        self.l2_vel_head.bias.mul_(0.25)
        l2_vel_outs = torch.stack([self._forward_sparse_layer(7, s) for s in l2_outs])
        self._calibrate_bcm_state(7, l2_vel_outs)

        # 3. Normalize and calibrate Lg (sparse granule expansion)
        lg_outs = self._calibrate_layer_thresholds(
            3, l2_outs, target_activity=min(target_act, 0.20)
        )

        # 4. Calibrate Lg_pred (Granule -> next-L2 prediction, start quiet so background doesn't flood Lg)
        self.lg_pred.normalize_active_fan_in(lg_outs, scale_fan_in=True)
        self.lg_pred.calibrate_biases(lambda: lg_outs, quantile=0.80)
        self.lg_pred.weight.mul_(0.25)
        self.lg_pred.bias.mul_(0.25)
        lg_pred_outs = torch.stack([self._forward_sparse_layer(6, s) for s in lg_outs])
        self._calibrate_bcm_state(6, lg_pred_outs)

        # 5. Normalize and calibrate Lp (Purkinje: sparse microzone activity ~20%)
        lp_outs = self._calibrate_layer_thresholds(
            4,
            lg_outs,
            target_activity=self.purkinje_target_activity,
        )

        # 6. Calibrate Lout (Purkinje -> velocity translator, start quiet so background doesn't flood Lp)
        self.lout.normalize_active_fan_in(lp_outs, scale_fan_in=True)
        self.lout.calibrate_biases(lambda: lp_outs, quantile=0.85)
        self.lout.weight.mul_(0.25)
        self.lout.bias.mul_(0.25)
        lout_outs = torch.stack([self._forward_sparse_layer(5, s) for s in lp_outs])
        self._calibrate_bcm_state(5, lout_outs)

        self.reset_state()
