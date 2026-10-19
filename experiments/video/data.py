"""Small, streaming-friendly frame-directory video loader."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def discover_clip_directories(
    root: Path,
    split: str,
) -> list[Path]:
    """Find directories containing ordered image frames."""
    split_root = root / split
    if not split_root.is_dir():
        raise FileNotFoundError(
            f"Expected video split directory: {split_root}"
        )
    clips: list[Path] = []
    for directory in [split_root, *sorted(split_root.rglob("*"))]:
        if not directory.is_dir():
            continue
        if any(
            child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
            for child in directory.iterdir()
        ):
            clips.append(directory)
    if not clips:
        raise ValueError(f"No frame directories found under {split_root}")
    return clips


def _load_thumbnail(path: Path, size: int, channels: int) -> Tensor:
    with Image.open(path) as image:
        converted = image.convert("L" if channels == 1 else "RGB")
        width, height = converted.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        thumbnail = converted.crop(
            (left, top, left + side, top + side)
        ).resize(
            (size, size),
            Image.Resampling.LANCZOS,
        )
        array = np.asarray(thumbnail, dtype=np.float32).copy()
    return torch.from_numpy(array).div_(255.0)


def load_clip(
    directory: Path,
    *,
    size: int = 32,
    channels: int = 1,
    frame_stride: int = 3,
    max_frames: int | None = None,
) -> Tensor:
    """Load `[time, height, width]` grayscale or HWC RGB float frames."""
    if size < 1:
        raise ValueError("Thumbnail size must be positive")
    if channels not in {1, 3}:
        raise ValueError("channels must be 1 or 3")
    if frame_stride < 1:
        raise ValueError("Frame stride must be positive")
    frame_paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )[::frame_stride]
    if max_frames is not None:
        frame_paths = frame_paths[:max_frames]
    if len(frame_paths) < 3:
        raise ValueError(
            f"Clip needs at least three sampled frames: {directory}"
        )
    return torch.stack(
        [_load_thumbnail(path, size, channels) for path in frame_paths]
    )


def iter_clips(
    root: Path,
    split: str,
    *,
    size: int = 32,
    channels: int = 1,
    frame_stride: int = 3,
    max_frames: int | None = None,
    max_clips: int | None = None,
) -> Iterator[tuple[Path, Tensor]]:
    directories = discover_clip_directories(root, split)
    if max_clips is not None:
        directories = directories[:max_clips]
    for directory in directories:
        yield directory, load_clip(
            directory,
            size=size,
            channels=channels,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )
