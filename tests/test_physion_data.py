from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from experiments.video.physion_contact import load_labeled_split
from experiments.video.physion_data import (
    PHYSICS_SIDECAR,
    LabeledClip,
    balanced_clip_subset,
    extract_clip,
    extract_dataset,
    load_manifest,
    load_physics_sequence,
)
from experiments.video.physion_download import read_contact_labels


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


def _write_physics_hdf5(path: Path) -> None:
    _write_hdf5(path, [10, 20, 30])
    with h5py.File(path, "a") as target:
        static = target.create_group("static")
        static.create_dataset("object_ids", data=np.array([10, 20]))
        static.create_dataset("target_id", data=20)
        static.create_dataset("zone_id", data=10)
        for frame_index, frame_name in enumerate(sorted(target["frames"])):
            frame = target["frames"][frame_name]
            objects = frame.create_group("objects")
            objects.create_dataset(
                "positions",
                data=np.array(
                    [[0.0, 0.0, 1.0], [float(frame_index), 1.0, 2.0]],
                    dtype=np.float32,
                ),
            )
            objects.create_dataset(
                "velocities",
                data=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            )
            objects.create_dataset(
                "forwards",
                data=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            )
            camera = frame.create_group("camera_matrices")
            camera.create_dataset(
                "camera_matrix",
                data=np.eye(4, dtype=np.float32).reshape(-1),
            )
            collisions = frame.create_group("collisions")
            collisions.create_dataset(
                "object_ids",
                data=(
                    np.array([[10, 20]], dtype=np.int32)
                    if frame_index == 2
                    else np.empty((0, 2), dtype=np.int32)
                ),
            )
            labels = frame.create_group("labels")
            labels.create_dataset(
                "target_contacting_zone",
                data=frame_index == 2,
            )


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


def test_physion_clip_extracts_target_ordered_physics_sidecar(
    tmp_path: Path,
) -> None:
    source = tmp_path / "clip.hdf5"
    destination = tmp_path / "frames"
    _write_physics_hdf5(source)

    extract_clip(source, destination, size=6)
    sequence = load_physics_sequence(destination)

    assert (destination / PHYSICS_SIDECAR).is_file()
    assert sequence.object_ids.tolist() == [20, 10]
    assert sequence.positions[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert sequence.touching[-1].tolist() == [True, True]
    assert sequence.target_contacting_zone.tolist() == [False, False, True]

    # Existing PNGs do not prevent a missing sidecar from being regenerated.
    (destination / PHYSICS_SIDECAR).unlink()
    extract_clip(source, destination, size=6)
    assert (destination / PHYSICS_SIDECAR).is_file()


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


def test_balanced_clip_subset_does_not_take_manifest_prefix() -> None:
    clips = [
        LabeledClip(str(index), "train", contact, Path(str(index)))
        for index, contact in enumerate((False, False, True, True))
    ]

    selected = balanced_clip_subset(clips, 2)

    assert {clip.contact for clip in selected} == {False, True}
