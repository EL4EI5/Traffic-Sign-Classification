"""Plotting helpers.

Every function in this module only creates a figure and saves it to
``save_path`` (a PNG). Unlike the original ``plot.py``, nothing here mutates
or returns training data: preprocessing lives in :mod:`traffic_signs.preprocess`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .config import PreprocessConfig
from .preprocess import apply_clahe, to_grayscale


def _prepare_path(save_path: Optional[Path | str]) -> Optional[Path]:
    if save_path is None:
        return None
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save(fig: plt.Figure, save_path: Optional[Path | str]) -> Optional[Path]:
    path = _prepare_path(save_path)
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return path


def _sample_indices(length: int, count: int, rng: np.random.Generator) -> np.ndarray:
    count = min(count, length)
    return rng.choice(length, size=count, replace=False)


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    sign_names: Sequence[str],
    title: str,
    save_path: Optional[Path | str] = None,
    count: int = 6,
    seed: int = 0,
) -> Optional[Path]:
    """Plot a row of randomly sampled images with their class names."""
    images = np.asarray(images)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    indices = _sample_indices(len(images), count, rng)

    fig, axes = plt.subplots(1, len(indices), figsize=(2.3 * len(indices), 2.8))
    if len(indices) == 1:
        axes = [axes]

    for axis, index in zip(axes, indices):
        image = images[index]
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        is_color = image.ndim == 3 and image.shape[-1] == 3
        axis.imshow(image, cmap=None if is_color else "gray",
                    vmin=None if is_color else 0, vmax=None if is_color else 1)
        class_id = int(labels[index])
        axis.set_title(f"#{class_id}: {sign_names[class_id]}", fontsize=7)
        axis.axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_class_distribution(
    labels_by_split: Mapping[str, np.ndarray],
    num_classes: int,
    save_path: Optional[Path | str] = None,
) -> Optional[Path]:
    """Plot per-class image counts for each dataset split."""
    splits = list(labels_by_split.items())
    fig, axes = plt.subplots(len(splits), 1, figsize=(13, 2.8 * len(splits)), sharex=True)
    if len(splits) == 1:
        axes = [axes]

    for axis, (split_name, labels) in zip(axes, splits):
        counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
        axis.bar(np.arange(num_classes), counts, color="#3b6ea5")
        axis.set_ylabel("Image count")
        axis.set_title(f"{split_name} examples ({len(labels)} images)", fontsize=10)
        axis.set_xlim(-0.8, num_classes - 0.2)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))

    axes[-1].set_xlabel("Class ID")
    fig.tight_layout()
    return _save(fig, save_path)


def plot_preprocessing_stages(
    raw_images: np.ndarray,
    save_path: Optional[Path | str] = None,
    config: Optional[PreprocessConfig] = None,
    count: int = 5,
    seed: int = 0,
) -> Optional[Path]:
    """Visualise the preprocessing pipeline for a few sample images."""
    cfg = config or PreprocessConfig()
    raw = np.asarray(raw_images)
    rng = np.random.default_rng(seed)
    indices = _sample_indices(len(raw), count, rng)
    batch = raw[indices]

    gray = to_grayscale(batch) if batch.shape[-1] == 3 else batch[..., 0]
    equalized = (
        apply_clahe(gray, cfg.clip_limit, cfg.tile_grid_size) if cfg.clahe else gray
    )
    normalized = equalized.astype(np.float32) / 255.0

    stages = [
        ("Original (RGB)", batch, None),
        ("Grayscale", gray, "gray"),
        ("CLAHE", equalized, "gray"),
        ("Normalized [0, 1]", normalized, "gray"),
    ]

    fig, axes = plt.subplots(len(stages), len(indices), figsize=(2.2 * len(indices), 2.2 * len(stages)))
    axes = np.asarray(axes).reshape(len(stages), len(indices))
    for row, (stage_name, stage_images, cmap) in enumerate(stages):
        for column in range(len(indices)):
            image = stage_images[column]
            if image.ndim == 3 and image.shape[-1] == 1:
                image = image[..., 0]
            axes[row, column].imshow(image, cmap=cmap)
            axes[row, column].axis("off")
            if column == 0:
                axes[row, column].set_title(stage_name, fontsize=9, loc="left")

    fig.tight_layout()
    return _save(fig, save_path)


def plot_training_history(
    history: Mapping[str, Sequence[float]],
    save_path: Optional[Path | str] = None,
) -> Optional[Path]:
    """Plot training / validation accuracy and loss curves.

    Args:
        history: dict (or ``keras.callbacks.History.history``) containing
            ``accuracy``, ``val_accuracy``, ``loss`` and ``val_loss``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["loss"]) + 1)

    axes[0].plot(epochs, history["accuracy"], marker="o", label="Training")
    axes[0].plot(epochs, history.get("val_accuracy", []), marker="o", label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["loss"], marker="o", label="Training")
    axes[1].plot(epochs, history.get("val_loss", []), marker="o", label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    for axis in axes:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    return _save(fig, save_path)


def plot_confusion_matrix(
    confusion: np.ndarray,
    class_ids: Optional[Sequence[int]] = None,
    save_path: Optional[Path | str] = None,
    title: str = "Normalized confusion matrix",
) -> Optional[Path]:
    """Plot a row-normalised confusion matrix.

    Args:
        confusion: square count matrix ``(C, C)``, rows = true, columns = predicted.
        class_ids: tick labels (defaults to ``0..C-1``).
        save_path: PNG output path.
        title: figure title.
    """
    confusion = np.asarray(confusion, dtype=np.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError(f"Expected a square matrix, got {confusion.shape}")

    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion, row_sums, out=np.zeros_like(confusion), where=row_sums > 0
    )
    if class_ids is None:
        class_ids = list(range(confusion.shape[0]))

    fig, axis = plt.subplots(figsize=(10, 9))
    image = axis.imshow(normalized, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(np.arange(len(class_ids)))
    axis.set_yticks(np.arange(len(class_ids)))
    axis.set_xticklabels(class_ids, fontsize=6)
    axis.set_yticklabels(class_ids, fontsize=6)

    fig.tight_layout()
    return _save(fig, save_path)


def plot_misclassified(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sign_names: Sequence[str],
    save_path: Optional[Path | str] = None,
    count: int = 12,
    seed: int = 0,
) -> Optional[Path]:
    """Plot examples where the predicted class differs from the true class."""
    images = np.asarray(images)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong) == 0:
        return None

    rng = np.random.default_rng(seed)
    chosen = wrong[_sample_indices(len(wrong), count, rng)]
    columns = min(4, len(chosen))
    rows = int(np.ceil(len(chosen) / columns))

    fig, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.2 * rows))
    axes = np.atleast_1d(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")

    for axis, index in zip(axes, chosen):
        image = images[index]
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        axis.imshow(image, cmap="gray")
        true_id, pred_id = int(y_true[index]), int(y_pred[index])
        axis.set_title(
            f"True: {sign_names[true_id]}\nPred: {sign_names[pred_id]}",
            fontsize=7,
            color="#b22222",
        )
        axis.axis("on")
        axis.set_xticks([])
        axis.set_yticks([])

    fig.suptitle(f"Misclassified test examples ({len(wrong)} total)", fontsize=11)
    fig.tight_layout()
    return _save(fig, save_path)
