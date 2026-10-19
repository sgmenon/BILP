"""Download a bounded, resumable subset of Physion Drop HDF5 clips."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path
from shutil import copyfileobj
import tarfile
from urllib.request import Request, urlopen

DROP_READOUT_URL = (
    "https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/"
    "Drop_readout_training_HDF5s.tar.gz"
)
READOUT_LABELS_URL = (
    "https://raw.githubusercontent.com/"
    "cogtoolslab/physics-benchmarking-neurips2021/master/"
    "data/readout_labels.csv"
)
USER_AGENT = "backout-backprop-physion-pilot/1.0"


def _open_url(url: str):
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT}))


def download_labels(destination: Path) -> Path:
    """Download the official readout labels unless already present."""
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with _open_url(READOUT_LABELS_URL) as response, temporary.open("wb") as out:
        copyfileobj(response, out)
    temporary.replace(destination)
    return destination


def read_contact_labels(path: Path) -> dict[str, bool]:
    """Read the official stimulus-name to contact-outcome mapping."""
    labels: dict[str, bool] = {}
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) < 2 or not row[0].strip():
                continue
            value = row[1].strip().lower()
            if value not in {"true", "false"}:
                continue
            labels[row[0].strip()] = value == "true"
    return labels


def download_drop_subset(
    destination: Path,
    *,
    labels: dict[str, bool],
    clips_per_class: int,
    archive_url: str = DROP_READOUT_URL,
) -> list[Path]:
    """Stream members until a balanced per-class quota is available."""
    if clips_per_class < 1:
        raise ValueError("clips_per_class must be positive")
    destination.mkdir(parents=True, exist_ok=True)
    existing = sorted(destination.glob("*.hdf5"))
    downloaded = {path.name for path in existing}
    counts = {False: 0, True: 0}
    for path in existing:
        outcome = labels.get(path.stem)
        if outcome is not None and counts[outcome] < clips_per_class:
            counts[outcome] += 1
    if all(count >= clips_per_class for count in counts.values()):
        return existing

    print(
        "Streaming Physion archive; "
        f"contact={counts[True]}/{clips_per_class}, "
        f"no-contact={counts[False]}/{clips_per_class}"
    )
    with _open_url(archive_url) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".hdf5"):
                    continue
                name = Path(member.name).name
                if name in downloaded:
                    continue
                outcome = labels.get(Path(name).stem)
                if outcome is None or counts[outcome] >= clips_per_class:
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                target = destination / name
                temporary = target.with_suffix(".hdf5.part")
                with source, temporary.open("wb") as out:
                    copyfileobj(source, out)
                temporary.replace(target)
                downloaded.add(name)
                counts[outcome] += 1
                print(
                    f"Downloaded contact={counts[True]}/{clips_per_class}, "
                    f"no-contact={counts[False]}/{clips_per_class}: {name}"
                )
                if all(
                    count >= clips_per_class for count in counts.values()
                ):
                    break
    return sorted(destination.glob("*.hdf5"))


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/physion-drop"),
    )
    parser.add_argument("--clips-per-class", type=int, default=48)
    args = parser.parse_args()

    labels = download_labels(args.output_root / "readout_labels.csv")
    contact_labels = read_contact_labels(labels)
    clips = download_drop_subset(
        args.output_root / "raw",
        labels=contact_labels,
        clips_per_class=args.clips_per_class,
    )
    print(f"Labels: {labels}")
    print(f"HDF5 clips: {len(clips)} in {args.output_root / 'raw'}")


if __name__ == "__main__":
    main()
