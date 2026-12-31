"""Traffic sign classification with a VGG-style convolutional network.

The package targets the German Traffic Sign Recognition Benchmark (GTSRB),
using the 32x32 pre-processed pickled splits. See ``train.py`` and
``evaluate.py`` at the repository root for command line entry points.
"""

from .config import (
    DATASET_URL,
    IMAGE_SHAPE,
    NUM_CLASSES,
    Config,
    PreprocessConfig,
)
from .data import DatasetSplit, GTSRBData, load_dataset, load_sign_names, load_split
from .model import build_vggnet
from .preprocess import apply_clahe, normalize, preprocess, to_grayscale

__version__ = "2.0.0"

__all__ = [
    "DATASET_URL",
    "IMAGE_SHAPE",
    "NUM_CLASSES",
    "Config",
    "DatasetSplit",
    "GTSRBData",
    "PreprocessConfig",
    "__version__",
    "apply_clahe",
    "build_vggnet",
    "load_dataset",
    "load_sign_names",
    "load_split",
    "normalize",
    "preprocess",
    "to_grayscale",
]
