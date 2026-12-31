"""Train the VGGNet traffic sign classifier on the pre-processed GTSRB dataset.

Example:
    python scripts/download_data.py
    python train.py --epochs 30 --batch-size 64
"""

from __future__ import annotations

import argparse
import logging
from typing import List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved to disk

import tensorflow as tf  # noqa: E402

from traffic_signs.config import PROJECT_ROOT, Config, PreprocessConfig  # noqa: E402
from traffic_signs.data import load_dataset, load_sign_names  # noqa: E402
from traffic_signs.model import build_vggnet  # noqa: E402
from traffic_signs.preprocess import preprocess  # noqa: E402
from traffic_signs.visualize import (  # noqa: E402
    plot_class_distribution,
    plot_preprocessing_stages,
    plot_sample_grid,
    plot_training_history,
)

logger = logging.getLogger("train")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"),
                        help="Directory containing train.p, valid.p and test.p")
    parser.add_argument("--model-dir", type=str, default=str(PROJECT_ROOT / "model"),
                        help="Directory where the trained model is saved")
    parser.add_argument("--reports-dir", type=str, default=str(PROJECT_ROOT / "reports"),
                        help="Directory for plots and figures")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--dropout-conv", type=float, default=0.3,
                        help="Dropout rate after each convolutional block")
    parser.add_argument("--dropout-fc", type=float, default=0.5,
                        help="Dropout rate after each fully connected layer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--early-stopping-patience", type=int, default=7,
                        help="Patience for early stopping on val_loss (0 disables it)")
    parser.add_argument("--no-clahe", action="store_true",
                        help="Disable CLAHE during preprocessing")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip exploratory plots")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    """Create a :class:`Config` from parsed command line arguments."""
    preprocess = PreprocessConfig(clahe=not args.no_clahe)
    return Config(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        reports_dir=args.reports_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_conv=args.dropout_conv,
        dropout_fc=args.dropout_fc,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
        preprocess=preprocess,
    )


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow random number generators."""
    tf.keras.utils.set_random_seed(seed)


def _log_summary(line: str, *_args: object, **_kwargs: object) -> None:
    logger.info("%s", line)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the training pipeline and return a process exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    cfg = build_config(args)
    cfg.ensure_dirs()
    set_seed(cfg.seed)

    logger.info("Loading dataset from %s", cfg.data_dir)
    data = load_dataset(cfg.data_dir)
    sign_names = load_sign_names(cfg.sign_names_path)
    logger.info(
        "Train: %d | Validation: %d | Test: %d | Classes: %d",
        len(data.train), len(data.valid), len(data.test), cfg.num_classes,
    )

    logger.info("Preprocessing images (grayscale=%s, clahe=%s)",
                cfg.preprocess.grayscale, cfg.preprocess.clahe)
    X_train = preprocess(data.train.features, cfg.preprocess)
    X_valid = preprocess(data.valid.features, cfg.preprocess)
    logger.info("Preprocessed shapes: train %s | validation %s",
                X_train.shape, X_valid.shape)

    if not args.no_plots:
        plot_sample_grid(data.train.features, data.train.labels, sign_names,
                         "Training examples", cfg.reports_dir / "samples_train.png",
                         seed=cfg.seed)
        plot_sample_grid(data.valid.features, data.valid.labels, sign_names,
                         "Validation examples", cfg.reports_dir / "samples_valid.png",
                         seed=cfg.seed)
        plot_sample_grid(data.test.features, data.test.labels, sign_names,
                         "Test examples", cfg.reports_dir / "samples_test.png",
                         seed=cfg.seed)
        plot_class_distribution(
            {"Training": data.train.labels, "Validation": data.valid.labels,
             "Test": data.test.labels},
            cfg.num_classes, cfg.reports_dir / "class_distribution.png",
        )
        plot_preprocessing_stages(data.train.features,
                                  cfg.reports_dir / "preprocessing_stages.png",
                                  config=cfg.preprocess, seed=cfg.seed)
        logger.info("Exploratory plots saved to %s", cfg.reports_dir)

    model = build_vggnet(cfg)
    model.summary(print_fn=_log_summary)

    callbacks: List[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(cfg.checkpoint_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        )
    ]
    if cfg.early_stopping_patience > 0:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
            )
        )

    logger.info("Training for up to %d epochs (batch size %d, lr %g)",
                cfg.epochs, cfg.batch_size, cfg.learning_rate)
    history = model.fit(
        X_train,
        data.train.labels,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        validation_data=(X_valid, data.valid.labels),
        callbacks=callbacks,
        verbose=2,
    )

    model.save(cfg.model_path)
    logger.info("Model saved to %s", cfg.model_path)

    val_loss, val_accuracy = model.evaluate(
        X_valid, data.valid.labels, batch_size=cfg.batch_size, verbose=0
    )
    logger.info("Best validation accuracy: %.2f%% (loss %.4f)",
                100.0 * val_accuracy, val_loss)

    if not args.no_plots:
        plot_training_history(history.history, cfg.reports_dir / "training_history.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
