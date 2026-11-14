"""Small multi-object video generator with mixed boundary physics.

This module re-exports multi-dot simulation primitives and embedding specifications
from ``experiments.moving_dot.simulator`` for backwards compatibility.
"""

from __future__ import annotations

from experiments.moving_dot.simulator import (
    MultiDotClip,
    MultiDotEmbeddingSpec,
    MultiDotSceneOptions,
    MultiDotState,
    _reflect,
    advance_dot,
    frame_from_dots,
    random_scene,
    sample_multi_dot_clip,
)

__all__ = [
    "MultiDotClip",
    "MultiDotEmbeddingSpec",
    "MultiDotSceneOptions",
    "MultiDotState",
    "_reflect",
    "advance_dot",
    "frame_from_dots",
    "random_scene",
    "sample_multi_dot_clip",
]
