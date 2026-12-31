"""Evaluate a trained model on the held-out GTSRB test split.

Writes to ``reports/``:
    * ``metrics.json``            - accuracy and macro-averaged precision/recall/F1
    * ``classification_report.txt`` - per-class precision, recall, F1 and support
    * ``per_class_metrics.csv``    - the same per-class metrics in CSV form
    * ``confusion_matrix.csv``     - raw confusion matrix counts (rows=true, cols=pred)
    * ``confusion_matrix.png``     - row-normalised confusion matrix
    * ``misclassified.png``        - sample of wrong predictions with true/pred labels

Example:
    python evaluate.py --model-path model/vggnet_gtsrb.keras
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved to disk

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix as sklearn_confusion_matrix,
)

from traffic_signs.config import PROJECT_ROOT, Config, PreprocessConfig  # noqa: E402
from traffic_signs.data import load_dataset, load_sign_names  # noqa: E402
from traffic_signs.preprocess import preprocess  # noqa: E402
from traffic_signs.visualize import plot_confusion_matrix, plot_misclassified  # noqa: E402

logger = logging.getLogger("evaluate")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to a saved .keras model (default: model/vggnet_gtsrb.keras)")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"),
                        help="Directory containing train.p, valid.p and test.p")
    parser.add_argument("--reports-dir", type=str, default=str(PROJECT_ROOT / "reports"),
                        help="Directory for metrics and figures")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling plots")
    parser.add_argument("--no-clahe", action="store_true",
                        help="Disable CLAHE (must match the training configuration)")
    return parser.parse_args(argv)


def _write_confusion_csv(path, confusion: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.writer(file_handle)
        num_classes = confusion.shape[0]
        writer.writerow(["true\\pred", *range(num_classes)])
        for true_id in range(num_classes):
            writer.writerow([true_id, *confusion[true_id].tolist()])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run evaluation and return a process exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    cfg = Config(
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        preprocess=PreprocessConfig(clahe=not args.no_clahe),
    )
    cfg.ensure_dirs()
    model_path = cfg.model_path if args.model_path is None else Path(args.model_path)

    if not model_path.is_file():
        logger.error("Model file not found: %s (train a model first)", model_path)
        return 1

    data = load_dataset(cfg.data_dir)
    sign_names = load_sign_names(cfg.sign_names_path)
    num_classes = len(sign_names)

    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(model_path)

    logger.info("Preprocessing and evaluating %d test images", len(data.test))
    X_test = preprocess(data.test.features, cfg.preprocess)
    logits = model.predict(X_test, batch_size=cfg.batch_size, verbose=0)
    if logits.ndim != 2 or logits.shape[1] != num_classes:
        logger.error("Model outputs %s values but %d classes are expected",
                     logits.shape[1] if logits.ndim == 2 else logits.shape, num_classes)
        return 1
    y_pred = np.argmax(logits, axis=1)
    y_true = data.test.labels

    accuracy = float(np.mean(y_pred == y_true))
    labels = list(range(num_classes))
    report_text = classification_report(
        y_true, y_pred, labels=labels, target_names=sign_names,
        digits=3, zero_division=0,
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=sign_names,
        output_dict=True, zero_division=0,
    )
    confusion = sklearn_confusion_matrix(y_true, y_pred, labels=labels)

    reports_dir = cfg.reports_dir
    (reports_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    with (reports_dir / "per_class_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(["class_id", "sign_name", "precision", "recall", "f1_score", "support"])
        for class_id, name in enumerate(sign_names):
            metrics = report_dict[name]
            writer.writerow([
                class_id, name,
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1-score']:.4f}",
                int(metrics["support"]),
            ])

    _write_confusion_csv(reports_dir / "confusion_matrix.csv", confusion)

    plot_confusion_matrix(
        confusion, labels, reports_dir / "confusion_matrix.png",
        title=f"Normalized confusion matrix (test accuracy {accuracy * 100:.2f}%)",
    )
    plot_misclassified(
        X_test, y_true, y_pred, sign_names,
        reports_dir / "misclassified.png", seed=cfg.seed,
    )

    macro_precision = report_dict["macro avg"]["precision"]
    macro_recall = report_dict["macro avg"]["recall"]
    macro_f1 = report_dict["macro avg"]["f1-score"]
    summary = {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "num_test_images": int(len(y_true)),
        "num_misclassified": int(np.sum(y_pred != y_true)),
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    logger.info("Test images: %d | Misclassified: %d", len(y_true), summary["num_misclassified"])
    logger.info("Test accuracy: %.2f%% | Macro precision: %.4f | Macro recall: %.4f | Macro F1: %.4f",
                100.0 * accuracy, macro_precision, macro_recall, macro_f1)
    logger.info("Reports written to %s", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
