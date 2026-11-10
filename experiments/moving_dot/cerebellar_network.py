"""Cerebellar predictive network with multi-order dynamics and self-supervised feedback."""

from __future__ import annotations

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
    comparator_lfb: Tensor
    embedding_l2: Tensor
    granule_lg: Tensor
    purkinje_lp: Tensor
    predicted_velocity_l0: Tensor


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
        embedding_side: int | None = None,
        granule_side: int | None = None,
        connectivity_ratio: float = 1.0,
        granule_connectivity: float | None = None,
        embedding_connectivity: float | None = None,
        seed: int = 42,
        weight_learning_rate: float = 0.05,
        bias_proportional_gain: float = 1.5e-3,
        bias_integral_gain: float = 1.5e-4,
        bias_integral_decay: float = 0.99,
        bias_integral_limit: float = 20.0,
        minimum_weight: float = 1e-4,
        maximum_weight: float = 1.0,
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
            self.embedding_side = 6
            self.embedding_size = 36

        if granule_side is not None:
            self.granule_side = granule_side
            self.granule_size = granule_side * granule_side
        elif granule_size is not None:
            self.granule_size = granule_size
            self.granule_side = int(isqrt(granule_size))
        else:
            self.granule_side = 12
            self.granule_size = 144

        self.connectivity_ratio = connectivity_ratio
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
        self.weight_learning_rate = weight_learning_rate
        self.minimum_weight = minimum_weight
        self.maximum_weight = maximum_weight
        self.device = torch.device("cpu")

        generator = torch.Generator().manual_seed(seed)

        # L0: Velocity layer (raw frame -> ON/OFF velocity pairs, channel-local)
        self.l0 = OpponentFeedbackLayer(
            sensory_source_count=self.pixel_count,
            column_count=self.pixel_count,
            generator=generator,
            channel_local=True,
        )
        self.l0_size = 2 * self.pixel_count

        # L1: Acceleration layer (velocity L0 -> ON/OFF acceleration pairs, channel-local)
        self.l1 = OpponentFeedbackLayer(
            sensory_source_count=self.l0_size,
            column_count=self.l0_size,
            generator=generator,
            channel_local=True,
        )
        self.l1_size = 2 * self.l0_size

        # Lfb: Opponent comparator (contrasting velocity L0 with Purkinje prediction Lp)
        self.purkinje_size = self.l0_size
        self.lfb = TwoInputComparatorLayer(
            stream_size=self.l0_size,
            generator=generator,
        )
        self.lfb_size = 2 * self.l0_size

        # L2: Frame embedding (integrates L0, L1, Lfb, and raw frame)
        l2_source_size = self.l0_size + self.l1_size + self.lfb_size + self.pixel_count
        self.l2 = SparseConnectionLayer(
            source_count=l2_source_size,
            target_count=self.embedding_size,
            generator=generator,
            bias_low=0.005,
            bias_high=0.02,
            connectivity_ratio=self.embedding_connectivity,
        )

        # Lg: Cerebellar Granule expansion (sparse and wide)
        self.lg = SparseConnectionLayer(
            source_count=self.embedding_size,
            target_count=self.granule_size,
            generator=generator,
            bias_low=0.01,
            bias_high=0.04,
            connectivity_ratio=self.granule_connectivity,
        )

        # Lp: Purkinje readout predicting future velocity/embedding
        self.lp = SparseConnectionLayer(
            source_count=self.granule_size,
            target_count=self.purkinje_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=self.connectivity_ratio,
        )

        # Lout: Predictive output layer (combines Lp and L0 to predict next L0)
        lout_source_size = self.purkinje_size + self.l0_size
        self.lout = SparseConnectionLayer(
            source_count=lout_source_size,
            target_count=self.l0_size,
            generator=generator,
            bias_low=0.002,
            bias_high=0.01,
            connectivity_ratio=self.connectivity_ratio,
        )

        self.layers = [
            self.l0,
            self.l1,
            self.lfb,
            self.l2,
            self.lg,
            self.lp,
            self.lout,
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

        # Discrete-time state buffers
        self.previous_lp = torch.zeros(self.purkinje_size)
        self.previous_fb_error = torch.zeros(self.purkinje_size)

    def to(self, device: torch.device | str) -> CerebellarMovingDotPredictor:
        self.device = torch.device(device)
        for layer in self.layers:
            layer.to(self.device)
        for controller in self.controllers:
            controller.to(self.device)
        self.previous_lp = self.previous_lp.to(self.device)
        self.previous_fb_error = self.previous_fb_error.to(self.device)
        return self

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

        # 3. Lfb: Comparator (feedforward L0 vs previous Purkinje prediction Lp[t-1])
        lfb_out, _ = self.lfb.forward(l0_out, self.previous_lp)

        # 4. L2: Integrated frame embedding
        l2_source = torch.cat([l0_out, l1_out, lfb_out, frame_flat])
        l2_out, _ = self.l2.forward(l2_source)

        # 5. Lg: Cerebellar Granule expansion
        lg_out, _ = self.lg.forward(l2_out)

        # 6. Lp: Purkinje prediction
        lp_out, _ = self.lp.forward(lg_out)
        self.previous_lp = lp_out.clone()

        # 7. Lout: Velocity prediction
        lout_source = torch.cat([lp_out, l0_out])
        predicted_velocity, _ = self.lout.forward(lout_source)

        return CerebellarRecord(
            frame=frame_flat,
            velocity_l0=l0_out,
            acceleration_l1=l1_out,
            comparator_lfb=lfb_out,
            embedding_l2=l2_out,
            granule_lg=lg_out,
            purkinje_lp=lp_out,
            predicted_velocity_l0=predicted_velocity,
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

    def correct(
        self,
        record: CerebellarRecord,
        observed_next_velocity_l0: Tensor,
    ) -> float:
        """Apply self-supervised physical error correction from next velocity observation.

        e = L0[t+1] - L̂0[t+1]
        """
        target_error = (
            observed_next_velocity_l0.to(self.device) - record.predicted_velocity_l0
        )

        # 1. Update Lout
        lout_source = torch.cat([record.purkinje_lp, record.velocity_l0])
        delta_lp, _ = self._update_layer_and_backout(
            self.lout,
            self.controllers[6],
            lout_source,
            target_error,
            split_point=self.purkinje_size,
        )

        # 2. Multi-input error join condition for Lp:
        # lp receives error from Lout (delta_lp) and from Lfb (previous_fb_error)
        combined_lp_error = delta_lp + self.previous_fb_error

        # Update Lp from Granule cells
        self._update_layer(
            self.lp,
            self.controllers[5],
            record.granule_lg,
            combined_lp_error,
        )

        # Cerebellar isolation: Weight errors from granule cells do NOT propagate into L2.

        # 3. Update L2 from comparator and task errors
        # (L2 connects to Granule expansion forward, but Granule errors do not leak into L2)
        return float(target_error.square().mean().item())

    def _update_layer(
        self,
        layer: SparseConnectionLayer,
        controller: PICorrection,
        source: Tensor,
        target_correction: Tensor,
    ) -> None:
        """Update a single layer's weights and biases from target correction."""
        contribution = layer.edge_contribution(source)
        active = contribution > 0
        if not torch.any(active):
            return

        assigned_correction = target_correction[layer.target_index] * active
        controller_deltas = controller.update(assigned_correction)
        controller.advance_cycle()
        layer.bias.sub_(controller_deltas).clamp_min_(0.0)

        # Soft weight update for active eligible connections
        weight_update = (
            self.weight_learning_rate * assigned_correction * source[layer.source_index]
        )
        layer.weight.add_(weight_update).clamp_(
            self.minimum_weight, self.maximum_weight
        )

    def _update_layer_and_backout(
        self,
        layer: SparseConnectionLayer,
        controller: PICorrection,
        source: Tensor,
        target_correction: Tensor,
        split_point: int,
    ) -> tuple[Tensor, Tensor]:
        """Update layer and compute requested source changes via plasticity replay."""
        contribution = layer.edge_contribution(source)
        active = contribution > 0

        assigned_correction = target_correction[layer.target_index] * active
        controller_deltas = controller.update(assigned_correction)
        controller.advance_cycle()
        layer.bias.sub_(controller_deltas).clamp_min_(0.0)

        weight_update = (
            self.weight_learning_rate * assigned_correction * source[layer.source_index]
        )
        layer.weight.add_(weight_update).clamp_(
            self.minimum_weight, self.maximum_weight
        )

        # Plasticity replay: recover requested source adjustments
        requested_source = torch.zeros_like(source)
        source_count = torch.zeros_like(source)
        requested_source.scatter_add_(0, layer.source_index, assigned_correction)
        source_count.scatter_add_(0, layer.source_index, active.to(source.dtype))
        mean_requested = requested_source / source_count.clamp_min(1.0)

        return mean_requested[:split_point], mean_requested[split_point:]

    def calibrate(
        self,
        scenes: list[Tensor],
        *,
        quantile: float = 0.70,
    ) -> None:
        """Sequentially calibrate gate thresholds and scales across all functional blocks."""
        if not scenes or len(scenes[0]) < 2:
            raise ValueError("Calibration requires at least one multi-frame scene")

        # 1. Calibrate L0
        def sample_l0_sources() -> Tensor:
            samples: list[Tensor] = []
            for scene in scenes:
                self.prime_state(scene[0])
                for t in range(1, len(scene)):
                    samples.append(
                        torch.cat([scene[t].flatten(), self.l0.previous_feedback])
                    )
            return torch.stack(samples).to(self.device)

        self.l0.calibrate_biases(sample_l0_sources, quantile)

        # 2. Calibrate L1
        def sample_l1_sources() -> Tensor:
            samples: list[Tensor] = []
            for scene in scenes:
                self.prime_state(scene[0])
                for t in range(1, len(scene)):
                    s0 = torch.cat([scene[t].flatten(), self.l0.previous_feedback])
                    l0_out, _ = self.l0.forward(s0)
                    self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(
                        s0
                    ).clone()
                    samples.append(torch.cat([l0_out, self.l1.previous_feedback]))
            return torch.stack(samples).to(self.device)

        self.l1.calibrate_biases(sample_l1_sources, quantile)

        # 3. Calibrate L2 (with Lp = 0)
        l2_samples: list[Tensor] = []
        for scene in scenes:
            self.prime_state(scene[0])
            for t in range(1, len(scene)):
                s0 = torch.cat([scene[t].flatten(), self.l0.previous_feedback])
                l0_out, _ = self.l0.forward(s0)
                self.l0.previous_feedback = self.l0.uninhibited_sensory_drive(
                    s0
                ).clone()

                s1 = torch.cat([l0_out, self.l1.previous_feedback])
                l1_out, _ = self.l1.forward(s1)
                self.l1.previous_feedback = self.l1.uninhibited_sensory_drive(
                    s1
                ).clone()

                lfb_out, _ = self.lfb.forward(
                    l0_out, torch.zeros_like(self.previous_lp)
                )
                l2_samples.append(
                    torch.cat(
                        [
                            l0_out,
                            l1_out,
                            lfb_out,
                            scene[t].flatten(),
                        ]
                    )
                )
        l2_tensor = torch.stack(l2_samples).to(self.device)
        self.l2.calibrate_biases(lambda: l2_tensor, quantile)
        self.l2.normalize_active_fan_in(l2_tensor)

        # 4. Calibrate Lg (Granule expansion)
        lg_samples: list[Tensor] = []
        for s in l2_tensor:
            l2_out, _ = self.l2.forward(s)
            lg_samples.append(l2_out)
        lg_tensor = torch.stack(lg_samples)
        self.lg.calibrate_biases(lambda: lg_tensor, quantile)
        self.lg.normalize_active_fan_in(lg_tensor)

        # 5. Calibrate Lp
        lp_samples: list[Tensor] = []
        for s in lg_tensor:
            lg_out, _ = self.lg.forward(s)
            lp_samples.append(lg_out)
        lp_tensor = torch.stack(lp_samples)
        self.lp.calibrate_biases(lambda: lp_tensor, quantile)
        self.lp.normalize_active_fan_in(lp_tensor)

        # 6. Calibrate Lout
        lout_samples: list[Tensor] = []
        for s, l2_s in zip(lg_tensor, l2_samples):
            lg_out, _ = self.lg.forward(s)
            lp_out, _ = self.lp.forward(lg_out)
            l0_out = l2_s[: self.l0_size]
            lout_samples.append(torch.cat([lp_out, l0_out]))
        lout_tensor = torch.stack(lout_samples).to(self.device)
        self.lout.calibrate_biases(lambda: lout_tensor, quantile)
        self.lout.normalize_active_fan_in(lout_tensor)
        self.reset_state()
