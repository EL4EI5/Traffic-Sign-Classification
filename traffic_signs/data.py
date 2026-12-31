"""Loading of the pickled GTSRB dataset and the traffic sign label names."""

from __future__ import annotations

import csv
import logging
import pickle
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import (
    DATASET_URL,
    SIGN_NAMES_FILE,
    TEST_FILE,
    TRAIN_FILE,
    VALID_FILE,
)

logger = logging.getLogger(__name__)

DATASET_FILES = (TRAIN_FILE, VALID_FILE, TEST_FILE)


@dataclass(frozen=True)
class DatasetSplit:
    """A single dataset split: RGB images and integer class labels."""

    features: np.ndarray  # shape (N, 32, 32, 3), uint8
    labels: np.ndarray  # shape (N,), int64

    def __len__(self) -> int:
        return int(len(self.labels))


@dataclass(frozen=True)
class GTSRBData:
    """The three official splits of the pre-processed GTSRB dataset."""

    train: DatasetSplit
    valid: DatasetSplit
    test: DatasetSplit


def load_split(path: Path) -> DatasetSplit:
    """Load one pickled split (``train.p`` / ``valid.p`` / ``test.p``).

    The pickles are dictionaries with the keys ``features``, ``labels``,
    ``sizes`` and ``coords``. Only ``features`` and ``labels`` are needed.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. "
            "Run `python scripts/download_data.py` first."
        )

    with path.open("rb") as file_handle:
        payload = pickle.load(file_handle, encoding="latin1")

    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected pickle content in {path}: {type(payload)!r}")
    missing = {"features", "labels"} - set(payload)
    if missing:
        raise KeyError(f"{path} is missing required keys: {sorted(missing)}")

    features = np.asarray(payload["features"], dtype=np.uint8)
    labels = np.asarray(payload["labels"], dtype=np.int64).reshape(-1)
    if len(features) != len(labels):
        raise ValueError(
            f"{path}: {len(features)} images but {len(labels)} labels"
        )
    return DatasetSplit(features=features, labels=labels)


def load_dataset(data_dir: Path | str) -> GTSRBData:
    """Load the train / validation / test splits from ``data_dir``."""
    data_dir = Path(data_dir)
    return GTSRBData(
        train=load_split(data_dir / TRAIN_FILE),
        valid=load_split(data_dir / VALID_FILE),
        test=load_split(data_dir / TEST_FILE),
    )


def load_sign_names(path: Path | str | None = None) -> List[str]:
    """Read ``signnames.csv`` and return the 43 sign names ordered by ClassId."""
    path = Path(path) if path is not None else Path(SIGN_NAMES_FILE)
    if not path.is_file():
        raise FileNotFoundError(f"Sign names file not found: {path}")

    rows: List[Tuple[int, str]] = []
    with path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row in reader:
            rows.append((int(row["ClassId"]), row["SignName"].strip()))

    rows.sort(key=lambda item: item[0])
    expected_ids = list(range(len(rows)))
    if [row[0] for row in rows] != expected_ids:
        raise ValueError(
            f"{path}: ClassId values must be consecutive integers from 0"
        )
    return [name for _, name in rows]


def download_dataset(
    dest_dir: Path | str,
    url: str = DATASET_URL,
    force: bool = False,
) -> List[Path]:
    """Download and extract the pre-processed GTSRB archive into ``dest_dir``.

    Returns the paths of the extracted ``train.p``, ``valid.p`` and ``test.p``
    files. Existing files are kept unless ``force`` is true.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    targets = [dest_dir / name for name in DATASET_FILES]
    if not force and all(target.is_file() for target in targets):
        logger.info("Dataset already present in %s - skipping download", dest_dir)
        return targets

    archive_path = dest_dir / "traffic-signs-data.zip"
    logger.info("Downloading dataset from %s", url)
    urllib.request.urlretrieve(url, archive_path)  # noqa: S310 - fixed https URL
    logger.info("Downloaded %s (%.1f MB)", archive_path, archive_path.stat().st_size / 1e6)

    extracted: Dict[str, Path] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name not in DATASET_FILES:
                continue
            destination = dest_dir / name
            with archive.open(member) as source, destination.open("wb") as sink:
                sink.write(source.read())
            extracted[name] = destination

    missing = [name for name in DATASET_FILES if name not in extracted]
    if missing:
        raise RuntimeError(f"Archive did not contain the expected files: {missing}")

    return [extracted[name] for name in DATASET_FILES]
