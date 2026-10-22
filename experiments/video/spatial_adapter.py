"""Fixed spatial preprocessing for CPU video experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def spatially_pool_clip(clip: Tensor, pool_size: int = 4) -> Tensor:
    """Average local grayscale or RGB patches without learned parameters."""
    if clip.ndim not in (3, 4):
        raise ValueError("Expected a time-by-height-by-width clip")
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    grayscale = clip.ndim == 3
    if grayscale:
        clip = clip.unsqueeze(-1)
    _, height, width, _ = clip.shape
    if height % pool_size or width % pool_size:
        raise ValueError("Frame dimensions must be divisible by pool_size")
    if pool_size == 1:
        return clip
    channel_first = clip.permute(0, 3, 1, 2)
    pooled = functional.avg_pool2d(
        channel_first,
        kernel_size=pool_size,
        stride=pool_size,
    )
    adapted = pooled.permute(0, 2, 3, 1).contiguous()
    return adapted.squeeze(-1) if grayscale else adapted
