"""Shared command-line arguments for Physion video experiments."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path


def add_common_physion_arguments(
    parser: ArgumentParser,
    *,
    max_train_clips: int | None,
    max_validation_clips: int | None,
    hidden_size: int,
    hidden_layers: int,
    local_connectivity: float,
    local_connectivity_sigma: float,
    inhibitory_fraction: float,
) -> None:
    """Add data, trunk, pruning, and runtime options shared by pilots."""
    parser.add_argument(
        "data_root",
        type=Path,
        nargs="?",
        default=Path("data/physion-drop/clips"),
    )
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--adapter-pool", type=int, default=4)
    parser.add_argument("--channels", type=int, choices=(1, 3), default=1)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--scenario", type=str, default=None)
    parser.add_argument("--max-train-clips", type=int, default=max_train_clips)
    parser.add_argument(
        "--max-validation-clips",
        type=int,
        default=max_validation_clips,
    )
    parser.add_argument("--observations", type=int, default=10000)
    parser.add_argument("--hidden-size", type=int, default=hidden_size)
    parser.add_argument("--hidden-layers", type=int, default=hidden_layers)
    parser.add_argument("--tap-size", type=int, default=10)
    parser.add_argument(
        "--local-connectivity",
        type=float,
        default=local_connectivity,
    )
    parser.add_argument(
        "--local-connectivity-sigma",
        type=float,
        default=local_connectivity_sigma,
    )
    parser.add_argument(
        "--inhibitory-fraction",
        type=float,
        default=inhibitory_fraction,
    )
    parser.add_argument("--pruning-interval", type=int, default=1000)
    parser.add_argument("--minimum-activity-rate", type=float, default=0.001)
    parser.add_argument("--minimum-weight", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--seed", type=int, default=3)
