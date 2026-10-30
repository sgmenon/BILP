"""Atomic checkpoints for local-learning experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_experiment_checkpoint(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically save a trusted local experiment snapshot."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return str(output)


def load_experiment_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint created by this repository."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Experiment checkpoint must contain a dictionary")
    return payload
