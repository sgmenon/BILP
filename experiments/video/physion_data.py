"""Extract compact RGB clips and labels from Physion Drop HDF5 files."""

from __future__ import annotations

import csv
from argparse import ArgumentParser
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from experiments.video.physion_download import read_contact_labels


@dataclass(frozen=True)
class LabeledClip:
    name: str
    split: str
    contact: bool
    directory: Path


PHYSICS_SIDECAR = "physics_targets.npz"


@dataclass(frozen=True)
class PhysicsSequence:
    """Per-frame object state extracted from privileged simulator metadata."""

    object_ids: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    depths: np.ndarray
    normals: np.ndarray
    touching: np.ndarray
    target_contacting_zone: np.ndarray


def load_manifest(root: Path, split: str) -> list[LabeledClip]:
    """Load one extracted split without consulting privileged HDF5 state."""
    clips: list[LabeledClip] = []
    with (root / "manifest.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] != split:
                continue
            clips.append(
                LabeledClip(
                    name=row["name"],
                    split=row["split"],
                    contact=row["contact"].lower() == "true",
                    directory=root / row["directory"],
                )
            )
    return clips


def balanced_clip_subset(
    clips: list[LabeledClip],
    maximum: int | None,
) -> list[LabeledClip]:
    """Select an interleaved contact/no-contact subset."""
    if maximum is None:
        return clips
    contact = [clip for clip in clips if clip.contact]
    no_contact = [clip for clip in clips if not clip.contact]
    selected: list[LabeledClip] = []
    for index in range(max(len(contact), len(no_contact))):
        if index < len(contact):
            selected.append(contact[index])
        if index < len(no_contact):
            selected.append(no_contact[index])
        if len(selected) >= maximum:
            break
    return selected[:maximum]


def _decode_frame(frame_group: h5py.Group, size: int) -> Image.Image:
    encoded = frame_group["images"]["_img"][()].tobytes()
    with Image.open(BytesIO(encoded)) as image:
        return image.convert("RGB").resize(
            (size, size),
            Image.Resampling.LANCZOS,
        )


def _ordered_object_indices(static: h5py.Group) -> np.ndarray:
    object_ids = np.asarray(static["object_ids"], dtype=np.int64)
    target_id = int(static["target_id"][()])
    zone_id = int(static["zone_id"][()])
    priority = [target_id, zone_id]
    ordered_ids = priority + [
        int(object_id) for object_id in object_ids if int(object_id) not in priority
    ]
    index_by_id = {int(object_id): index for index, object_id in enumerate(object_ids)}
    return np.asarray([index_by_id[object_id] for object_id in ordered_ids])


def _camera_depth(positions: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [positions, np.ones((positions.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    camera_positions = homogeneous @ camera_matrix.reshape(4, 4).T
    return -camera_positions[:, 2]


def _extract_physics_sequence(
    data: h5py.File,
    frame_names: list[str],
) -> PhysicsSequence | None:
    if "static" not in data or "object_ids" not in data["static"]:
        return None
    order = _ordered_object_indices(data["static"])
    object_ids = np.asarray(data["static"]["object_ids"], dtype=np.int64)[order]
    object_index = {int(object_id): index for index, object_id in enumerate(object_ids)}
    positions: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    touching: list[np.ndarray] = []
    target_contacting_zone: list[bool] = []
    for frame_name in frame_names:
        frame = data["frames"][frame_name]
        objects = frame["objects"]
        frame_positions = np.asarray(objects["positions"], dtype=np.float32)[order]
        positions.append(frame_positions)
        velocities.append(np.asarray(objects["velocities"], dtype=np.float32)[order])
        normals.append(np.asarray(objects["forwards"], dtype=np.float32)[order])
        depths.append(
            _camera_depth(
                frame_positions,
                np.asarray(
                    frame["camera_matrices"]["camera_matrix"],
                    dtype=np.float32,
                ),
            )
        )
        frame_touching = np.zeros(object_ids.shape[0], dtype=np.bool_)
        for pair in np.asarray(frame["collisions"]["object_ids"], dtype=np.int64):
            for object_id in pair.reshape(-1):
                index = object_index.get(int(object_id))
                if index is not None:
                    frame_touching[index] = True
        touching.append(frame_touching)
        target_contacting_zone.append(
            bool(frame["labels"]["target_contacting_zone"][()])
        )
    return PhysicsSequence(
        object_ids=object_ids,
        positions=np.stack(positions),
        velocities=np.stack(velocities),
        depths=np.stack(depths),
        normals=np.stack(normals),
        touching=np.stack(touching),
        target_contacting_zone=np.asarray(
            target_contacting_zone,
            dtype=np.bool_,
        ),
    )


def _save_physics_sequence(sequence: PhysicsSequence, destination: Path) -> None:
    np.savez_compressed(
        destination / PHYSICS_SIDECAR,
        object_ids=sequence.object_ids,
        positions=sequence.positions,
        velocities=sequence.velocities,
        depths=sequence.depths,
        normals=sequence.normals,
        touching=sequence.touching,
        target_contacting_zone=sequence.target_contacting_zone,
    )


def load_physics_sequence(clip_directory: Path) -> PhysicsSequence:
    """Load the compact object-state sidecar for an extracted clip."""
    path = clip_directory / PHYSICS_SIDECAR
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; rerun experiments.video.physion_data")
    with np.load(path) as values:
        return PhysicsSequence(
            object_ids=values["object_ids"],
            positions=values["positions"],
            velocities=values["velocities"],
            depths=values["depths"],
            normals=values["normals"],
            touching=values["touching"],
            target_contacting_zone=values["target_contacting_zone"],
        )


def stride_physics_sequence(
    sequence: PhysicsSequence,
    frame_stride: int,
) -> PhysicsSequence:
    """Align simulator targets with a strided extracted video."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    frame_slice = slice(None, None, frame_stride)
    return PhysicsSequence(
        object_ids=sequence.object_ids,
        positions=sequence.positions[frame_slice],
        velocities=sequence.velocities[frame_slice],
        depths=sequence.depths[frame_slice],
        normals=sequence.normals[frame_slice],
        touching=sequence.touching[frame_slice],
        target_contacting_zone=sequence.target_contacting_zone[frame_slice],
    )


def extract_clip(
    source: Path,
    destination: Path,
    *,
    size: int = 128,
    max_frames: int | None = None,
) -> int:
    """Extract one complete Physion stimulus, or a requested prefix."""
    if size < 1 or (max_frames is not None and max_frames < 3):
        raise ValueError("size must be positive and max_frames at least three")
    destination.mkdir(parents=True, exist_ok=True)

    with h5py.File(source, "r") as data:
        frame_names = sorted(data["frames"].keys())
        if max_frames is not None:
            frame_names = frame_names[:max_frames]
        physics_path = destination / PHYSICS_SIDECAR
        if not physics_path.is_file():
            sequence = _extract_physics_sequence(data, frame_names)
            if sequence is not None:
                _save_physics_sequence(sequence, destination)
        existing = sorted(destination.glob("*.png"))
        if len(existing) >= len(frame_names):
            return len(frame_names)
        for index, frame_name in enumerate(frame_names):
            frame = _decode_frame(data["frames"][frame_name], size)
            frame.save(destination / f"{index:04}.png")
    return len(frame_names)


def _balanced_selection(
    raw_clips: list[Path],
    labels: dict[str, bool],
    *,
    train_per_class: int,
    validation_per_class: int,
) -> list[tuple[Path, str, bool]]:
    selected: list[tuple[Path, str, bool]] = []
    by_outcome = {
        outcome: [path for path in raw_clips if labels.get(path.stem) is outcome]
        for outcome in (False, True)
    }
    required = train_per_class + validation_per_class
    for outcome, clips in by_outcome.items():
        if len(clips) < required:
            raise ValueError(
                f"Need {required} clips for contact={outcome}, found {len(clips)}"
            )
        selected.extend((path, "train", outcome) for path in clips[:train_per_class])
        selected.extend(
            (path, "validation", outcome) for path in clips[train_per_class:required]
        )
    return sorted(selected, key=lambda item: (item[1], item[0].name))


def extract_dataset(
    raw_root: Path,
    output_root: Path,
    labels_path: Path,
    *,
    size: int = 128,
    max_frames: int | None = None,
    train_per_class: int = 32,
    validation_per_class: int = 16,
) -> list[LabeledClip]:
    """Extract a deterministic balanced train/validation pilot dataset."""
    labels = read_contact_labels(labels_path)
    selection = _balanced_selection(
        sorted(raw_root.glob("*.hdf5")),
        labels,
        train_per_class=train_per_class,
        validation_per_class=validation_per_class,
    )
    clips: list[LabeledClip] = []
    for index, (source, split, contact) in enumerate(selection, start=1):
        destination = output_root / split / source.stem
        frame_count = extract_clip(
            source,
            destination,
            size=size,
            max_frames=max_frames,
        )
        print(
            f"Extracted {index}/{len(selection)}: {source.stem} "
            f"({split}, contact={contact}, frames={frame_count})"
        )
        clips.append(LabeledClip(source.stem, split, contact, destination))

    manifest = output_root / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["name", "split", "contact", "directory"])
        for clip in clips:
            writer.writerow(
                [
                    clip.name,
                    clip.split,
                    str(clip.contact),
                    clip.directory.relative_to(output_root),
                ]
            )
    return clips


def save_preview(
    clip_directory: Path,
    destination: Path,
    *,
    frame_stride: int = 3,
) -> None:
    """Save a browser/IDE-friendly animated preview of one extracted clip."""
    paths = sorted(clip_directory.glob("*.png"))[::frame_stride]
    if not paths:
        raise ValueError(f"No PNG frames in {clip_directory}")
    frames: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as frame:
            frames.append(frame.convert("RGB").copy())
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/physion-drop"),
    )
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional prefix limit; by default extract complete clips",
    )
    parser.add_argument("--train-per-class", type=int, default=32)
    parser.add_argument("--validation-per-class", type=int, default=16)
    parser.add_argument(
        "--preview",
        type=Path,
        default=Path("artifacts/physion_drop_preview.gif"),
    )
    args = parser.parse_args()

    clips = extract_dataset(
        args.data_root / "raw",
        args.data_root / "clips",
        args.data_root / "readout_labels.csv",
        size=args.size,
        max_frames=args.max_frames,
        train_per_class=args.train_per_class,
        validation_per_class=args.validation_per_class,
    )
    save_preview(clips[0].directory, args.preview)
    print(f"Manifest: {args.data_root / 'clips' / 'manifest.csv'}")
    print(f"Preview: {args.preview}")


if __name__ == "__main__":
    main()
