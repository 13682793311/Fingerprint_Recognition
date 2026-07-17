"""CrossMatch sample database discovery and deterministic evaluation splits."""

from dataclasses import dataclass
from pathlib import Path
import re


_FILENAME = re.compile(r"^(\d+)_(\d+)_(\d+)\.tiff?$", re.IGNORECASE)


@dataclass(frozen=True)
class DatasetSample:
    person_id: str
    finger_id: str
    scan: int
    path: Path


@dataclass(frozen=True)
class DatasetSplit:
    enrollment: tuple[DatasetSample, ...]
    calibration: tuple[DatasetSample, ...]
    test: tuple[DatasetSample, ...]


def parse_crossmatch_filename(path: str | Path) -> DatasetSample:
    value = Path(path)
    match = _FILENAME.match(value.name)
    if not match:
        raise ValueError(f"Not a CrossMatch fingerprint filename: {value.name}")
    person_id, finger_id, scan = match.groups()
    return DatasetSample(person_id, finger_id, int(scan), value)


def discover_dataset(
    root: str | Path,
) -> dict[tuple[str, str], list[DatasetSample]]:
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")
    groups: dict[tuple[str, str], list[DatasetSample]] = {}
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        sample = parse_crossmatch_filename(path)
        groups.setdefault((sample.person_id, sample.finger_id), []).append(sample)
    for samples in groups.values():
        samples.sort(key=lambda item: (item.scan, item.path.name))
    return dict(sorted(groups.items()))


def split_samples(samples: list[DatasetSample]) -> DatasetSplit:
    ordered = sorted(samples, key=lambda item: item.scan)
    return DatasetSplit(
        enrollment=tuple(item for item in ordered if item.scan in {1, 2}),
        calibration=tuple(item for item in ordered if 3 <= item.scan <= 5),
        test=tuple(item for item in ordered if 6 <= item.scan <= 8),
    )
