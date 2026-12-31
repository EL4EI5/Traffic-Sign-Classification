"""End-to-end smoke tests for the traffic sign classification pipeline.

Synthetic 32x32 images are written in the same pickle format as the real
dataset, so the whole pipeline (loading -> preprocessing -> training ->
saving -> evaluation -> plots) can be verified without a ~300 MB download.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from traffic_signs.config import Config, PreprocessConfig  # noqa: E402
from traffic_signs.data import download_dataset, load_dataset, load_sign_names  # noqa: E402
from traffic_signs.model import build_vggnet  # noqa: E402
from traffic_signs.preprocess import preprocess, to_grayscale  # noqa: E402
from traffic_signs.visualize import (  # noqa: E402
    plot_class_distribution,
    plot_sample_grid,
)

import evaluate  # noqa: E402
import train  # noqa: E402

NUM_CLASSES = 43


def write_synthetic_dataset(
    root: Path,
    n_train: int = 16,
    n_valid: int = 8,
    n_test: int = 8,
    seed: int = 0,
) -> Path:
    """Write train.p / valid.p / test.p with random images in GTSRB format."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for name, count in (("train.p", n_train), ("valid.p", n_valid), ("test.p", n_test)):
        features = rng.integers(0, 256, size=(count, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, NUM_CLASSES, size=count, dtype=np.int64)
        payload = {
            "features": features,
            "labels": labels,
            "sizes": np.full((count, 2), 32, dtype=np.int64),
            "coords": np.zeros((count, 4), dtype=np.int64),
        }
        with (root / name).open("wb") as file_handle:
            pickle.dump(payload, file_handle)
    return root


class DataAndPreprocessTests(unittest.TestCase):
    """Fast unit tests for data loading and preprocessing."""

    def test_dataset_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = write_synthetic_dataset(Path(tmp) / "data")
            dataset = load_dataset(data_dir)

            self.assertEqual(len(dataset.train), 16)
            self.assertEqual(len(dataset.valid), 8)
            self.assertEqual(len(dataset.test), 8)
            self.assertEqual(dataset.train.features.shape, (16, 32, 32, 3))
            self.assertEqual(dataset.train.features.dtype, np.uint8)
            self.assertEqual(dataset.train.labels.dtype, np.int64)

    def test_missing_dataset_raises_helpful_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as context:
                load_dataset(Path(tmp) / "does_not_exist")
            self.assertIn("download_data.py", str(context.exception))

    def test_download_dataset_extracts_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = write_synthetic_dataset(tmp_path / "source")
            archive = tmp_path / "traffic-signs-data.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for name in ("train.p", "valid.p", "test.p"):
                    # Nested folder, like the real archive.
                    bundle.writestr(f"traffic-signs-data/{name}", (source / name).read_bytes())

            dest = tmp_path / "data"
            files = download_dataset(dest, url=archive.as_uri())

            self.assertEqual([path.name for path in files], ["train.p", "valid.p", "test.p"])
            self.assertTrue(all(path.is_file() for path in files))
            dataset = load_dataset(dest)
            self.assertEqual(len(dataset.train), 16)

    def test_sign_names(self) -> None:
        names = load_sign_names(PROJECT_ROOT / "signnames.csv")
        self.assertEqual(len(names), NUM_CLASSES)
        self.assertEqual(names[0], "Speed limit (20km/h)")

    def test_grayscale_shape(self) -> None:
        images = np.random.default_rng(0).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
        gray = to_grayscale(images)
        self.assertEqual(gray.shape, (4, 32, 32))
        self.assertEqual(gray.dtype, np.uint8)

    def test_preprocess_output(self) -> None:
        images = np.random.default_rng(1).integers(0, 256, (5, 32, 32, 3), dtype=np.uint8)
        processed = preprocess(images)

        self.assertEqual(processed.shape, (5, 32, 32, 1))
        self.assertEqual(processed.dtype, np.float32)
        self.assertGreaterEqual(float(processed.min()), 0.0)
        self.assertLessEqual(float(processed.max()), 1.0)

    def test_preprocess_without_clahe_and_color(self) -> None:
        images = np.random.default_rng(2).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)

        gray_only = preprocess(images, PreprocessConfig(clahe=False))
        self.assertEqual(gray_only.shape, (3, 32, 32, 1))

        color = preprocess(images, PreprocessConfig(grayscale=False, clahe=False))
        self.assertEqual(color.shape, (3, 32, 32, 3))
        self.assertEqual(color.dtype, np.float32)

    def test_preprocess_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            preprocess(np.zeros((32, 32, 3), dtype=np.uint8))


class ModelAndVisualizationTests(unittest.TestCase):
    """Tests for the network definition and plotting helpers."""

    def test_model_output_shape_and_param_count(self) -> None:
        cfg = Config(num_classes=NUM_CLASSES)
        model = build_vggnet(cfg)

        self.assertEqual(model.input_shape, (None, 32, 32, 1))
        self.assertEqual(model.output_shape, (None, NUM_CLASSES))
        self.assertEqual(model.count_params(), 570_763)

        batch = np.zeros((2, 32, 32, 1), dtype=np.float32)
        outputs = model(batch, training=False).numpy()
        self.assertEqual(outputs.shape, (2, NUM_CLASSES))

    def test_plot_helpers_write_files(self) -> None:
        rng = np.random.default_rng(3)
        images = rng.integers(0, 256, (10, 32, 32, 3), dtype=np.uint8)
        labels = rng.integers(0, NUM_CLASSES, size=10)
        names = load_sign_names(PROJECT_ROOT / "signnames.csv")

        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples.png"
            distribution = Path(tmp) / "distribution.png"

            plot_sample_grid(images, labels, names, "Synthetic samples", samples)
            plot_class_distribution({"Train": labels}, NUM_CLASSES, distribution)

            self.assertTrue(samples.is_file())
            self.assertGreater(samples.stat().st_size, 0)
            self.assertTrue(distribution.is_file())


class EndToEndSmokeTests(unittest.TestCase):
    """Runs the real train.py and evaluate.py entry points on tiny data."""

    def test_train_then_evaluate_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = write_synthetic_dataset(tmp_path / "data", seed=4)
            model_dir = tmp_path / "model"
            reports_dir = tmp_path / "reports"

            exit_code = train.main([
                "--data-dir", str(data_dir),
                "--model-dir", str(model_dir),
                "--reports-dir", str(reports_dir),
                "--epochs", "1",
                "--batch-size", "8",
                "--early-stopping-patience", "0",
                "--seed", "7",
            ])
            self.assertEqual(exit_code, 0)
            self.assertTrue((model_dir / "vggnet_gtsrb.keras").is_file())
            self.assertTrue((model_dir / "best_model.keras").is_file())
            for figure in ("samples_train.png", "class_distribution.png",
                           "preprocessing_stages.png", "training_history.png"):
                self.assertTrue((reports_dir / figure).is_file(), figure)

            exit_code = evaluate.main([
                "--model-path", str(model_dir / "vggnet_gtsrb.keras"),
                "--data-dir", str(data_dir),
                "--reports-dir", str(reports_dir),
                "--batch-size", "8",
            ])
            self.assertEqual(exit_code, 0)
            for artifact in ("metrics.json", "classification_report.txt",
                             "per_class_metrics.csv", "confusion_matrix.csv",
                             "confusion_matrix.png"):
                self.assertTrue((reports_dir / artifact).is_file(), artifact)

            metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["num_test_images"], 8)
            self.assertGreaterEqual(metrics["accuracy"], 0.0)
            self.assertLessEqual(metrics["accuracy"], 1.0)
            self.assertEqual(
                metrics["num_misclassified"],
                8 - round(metrics["accuracy"] * 8),
            )

    def test_evaluate_missing_model_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exit_code = evaluate.main([
                "--model-path", str(Path(tmp) / "missing.keras"),
                "--data-dir", tmp,
                "--reports-dir", str(Path(tmp) / "reports"),
            ])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
