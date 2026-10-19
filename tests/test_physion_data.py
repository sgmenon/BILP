from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from experiments.video.physion_data import (
    extract_clip,
    extract_dataset,
    load_manifest,
)
from experiments.video.physion_download import read_contact_labels
from experiments.video.physion_contact import load_labeled_split


def _encoded_frame(value: int) -> np.ndarray:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), (value, 0, 255 - value)).save(
        buffer,
        format="PNG",
    )
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def _write_hdf5(path: Path, values: list[int]) -> None:
    with h5py.File(path, "w") as target:
        frames = target.create_group("frames")
        for index, value in enumerate(values):
            images = frames.create_group(f"{index:04}").create_group("images")
            images.create_dataset("_img", data=_encoded_frame(value))


def test_physion_clip_extraction_decodes_rgb_prefix(tmp_path: Path) -> None:
    source = tmp_path / "clip.hdf5"
    destination = tmp_path / "frames"
    _write_hdf5(source, [10, 20, 30, 40])

    count = extract_clip(source, destination, size=6, max_frames=3)

    assert count == 3
    paths = sorted(destination.glob("*.png"))
    assert len(paths) == 3
    with Image.open(paths[0]) as image:
        assert image.mode == "RGB"
        assert image.size == (6, 6)


def test_balanced_extraction_writes_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        ",ground truth outcome\n"
        "negative_a,False\nnegative_b,False\n"
        "positive_a,True\npositive_b,True\n"
    )
    for name in ("negative_a", "negative_b", "positive_a", "positive_b"):
        _write_hdf5(raw / f"{name}.hdf5", [10, 20, 30])

    clips = extract_dataset(
        raw,
        tmp_path / "clips",
        labels_path,
        size=4,
        max_frames=3,
        train_per_class=1,
        validation_per_class=1,
    )

    assert len(clips) == 4
    assert read_contact_labels(labels_path) == {
        "negative_a": False,
        "negative_b": False,
        "positive_a": True,
        "positive_b": True,
    }
    train = load_manifest(tmp_path / "clips", "train")
    validation = load_manifest(tmp_path / "clips", "validation")
    assert {clip.contact for clip in train} == {False, True}
    assert {clip.contact for clip in validation} == {False, True}
    limited = load_labeled_split(
        tmp_path / "clips",
        "validation",
        size=4,
        frame_stride=1,
        max_clips=2,
    )
    assert {contact for _, contact in limited} == {False, True}
