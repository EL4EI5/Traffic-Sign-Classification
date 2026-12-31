"""Image preprocessing pipeline for GTSRB images.

The stages mirror the original project, but implemented with OpenCV and
vectorised NumPy so that a full split is processed in about a second:

1. RGB -> grayscale (BT.601 luminance).
2. Contrast-limited adaptive histogram equalisation (CLAHE).
3. Normalisation of pixel values to the [0, 1] range and adding a channel axis.

The original code used ``skimage.filters.rank.equalize`` with a disk-shaped
neighbourhood larger than the image itself. CLAHE serves the same purpose
(local contrast enhancement) while being faster and actively maintained.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .config import PreprocessConfig


def to_grayscale(images: np.ndarray) -> np.ndarray:
    """Convert a batch of RGB images to grayscale.

    Args:
        images: array of shape ``(N, H, W, 3)`` or ``(N, H, W, 1)``.

    Returns:
        uint8 array of shape ``(N, H, W)``.
    """
    images = np.asarray(images)
    if images.ndim != 4:
        raise ValueError(f"Expected a 4-D batch (N, H, W, C), got {images.shape}")
    if images.shape[-1] == 1:
        return images[..., 0].astype(np.uint8)
    if images.shape[-1] != 3:
        raise ValueError(f"Expected 3 (RGB) or 1 channels, got {images.shape[-1]}")

    n, height, width, _ = images.shape
    # Treat the batch as one tall image so OpenCV converts it in one call.
    flat = np.ascontiguousarray(images.astype(np.uint8)).reshape(n * height, width, 3)
    gray = cv2.cvtColor(flat, cv2.COLOR_RGB2GRAY)
    return gray.reshape(n, height, width)


def apply_clahe(
    images: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply contrast-limited adaptive histogram equalisation to each image.

    Args:
        images: uint8 array of shape ``(N, H, W)``.
        clip_limit: threshold for contrast limiting.
        tile_grid_size: grid size for local histogram equalisation.

    Returns:
        uint8 array of shape ``(N, H, W)``.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(f"Expected (N, H, W) grayscale batch, got {images.shape}")
    if images.dtype != np.uint8:
        raise TypeError(f"CLAHE expects uint8 input, got {images.dtype}")

    equalizer = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    output = np.empty_like(images)
    for index in range(images.shape[0]):
        output[index] = equalizer.apply(images[index])
    return output


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0, 1] and add a single channel axis.

    Args:
        images: uint8 array of shape ``(N, H, W)``.

    Returns:
        float32 array of shape ``(N, H, W, 1)``.
    """
    array = np.asarray(images, dtype=np.float32) / 255.0
    if array.ndim == 3:
        array = array[..., np.newaxis]
    return array


def preprocess(
    images: np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Run the full preprocessing pipeline on a batch of images.

    Args:
        images: uint8 array of shape ``(N, H, W, 3)`` (or ``(N, H, W, 1)``).
        config: optional :class:`PreprocessConfig`; defaults are used if omitted.

    Returns:
        float32 array of shape ``(N, H, W, 1)`` with values in ``[0, 1]`` when
        ``config.grayscale`` is true, otherwise ``(N, H, W, 3)``.
    """
    cfg = config or PreprocessConfig()
    array = np.asarray(images)
    if array.ndim != 4:
        raise ValueError(f"Expected a 4-D batch (N, H, W, C), got {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    single_channel = array.shape[-1] == 1
    if single_channel:
        array = array[..., 0]

    if cfg.grayscale and array.shape[-1] == 3:
        array = to_grayscale(array)

    if array.ndim == 3 and array.shape[-1] == 3:
        # Colour mode: no CLAHE, only scale the values.
        return array.astype(np.float32) / 255.0

    if cfg.clahe:
        array = apply_clahe(array, cfg.clip_limit, cfg.tile_grid_size)

    return normalize(array)
