"""Explicit-state temporal operators built from ordinary tensor operations."""

from __future__ import annotations

import torch
from torch import Tensor


class TemporalDifferenceLayer:
    """A one-cycle delay followed by interleaved opponent rectification."""

    @staticmethod
    def forward(
        current: Tensor,
        previous: Tensor,
        *,
        gain: float = 1.0,
    ) -> Tensor:
        if current.shape != previous.shape:
            raise ValueError("Current and previous temporal states must match")
        if gain <= 0:
            raise ValueError("Temporal gain must be positive")
        difference = gain * (current - previous)
        return torch.stack(
            [torch.relu(difference), torch.relu(-difference)],
            dim=-1,
        ).flatten()

    @staticmethod
    def inverse(
        desired: Tensor,
        previous: Tensor,
        *,
        gain: float = 1.0,
    ) -> Tensor:
        expected = 2 * previous.numel()
        if desired.numel() != expected:
            raise ValueError("Temporal target must contain positive/negative pairs")
        if gain <= 0:
            raise ValueError("Temporal gain must be positive")
        pairs = desired.reshape(previous.numel(), 2)
        return previous + (pairs[:, 0] - pairs[:, 1]) / gain
