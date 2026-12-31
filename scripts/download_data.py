"""Download and extract the pre-processed GTSRB dataset (pickled 32x32 images).

Usage:
    python scripts/download_data.py [--data-dir data] [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traffic_signs.config import DATASET_URL  # noqa: E402
from traffic_signs.data import download_dataset  # noqa: E402

logger = logging.getLogger("download_data")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"),
                        help="Destination directory for train.p, valid.p and test.p")
    parser.add_argument("--url", type=str, default=DATASET_URL,
                        help="URL of the traffic-signs-data.zip archive")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if the dataset files already exist")
    args = parser.parse_args()

    try:
        files = download_dataset(args.data_dir, url=args.url, force=args.force)
    except Exception as error:  # noqa: BLE001 - report a clean CLI error
        logger.error("Dataset download failed: %s", error)
        return 1

    for path in files:
        logger.info("Ready: %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
