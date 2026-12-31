"""Project-wide configuration: paths, dataset constants and hyper-parameters.

All tunable values live in dataclasses so that scripts, tests and library
users share a single source of truth instead of module-level globals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Dataset ---------------------------------------------------------------
DATASET_URL = (
    "https://d17h27t6h515a5.cloudfront.net/topher/2017/February/"
    "5898cd6f_traffic-signs-data/traffic-signs-data.zip"
)
TRAIN_FILE = "train.p"
VALID_FILE = "valid.p"
TEST_FILE = "test.p"
SIGN_NAMES_FILE = "signnames.csv"

IMAGE_SHAPE: Tuple[int, int, int] = (32, 32, 1)
NUM_CLASSES = 43

# --- Model output ----------------------------------------------------------
MODEL_FILENAME = "vggnet_gtsrb.keras"
CHECKPOINT_FILENAME = "best_model.keras"


@dataclass
class PreprocessConfig:
    """Settings for the image preprocessing pipeline."""

    grayscale: bool = True
    clahe: bool = True
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)


@dataclass
class Config:
    """Training / evaluation configuration.

    The defaults reproduce the original project's hyper-parameters
    (30 epochs, batch size 64, Adam at 1e-3, dropout 0.3 conv / 0.5 dense).
    """

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    model_dir: Path = PROJECT_ROOT / "model"
    reports_dir: Path = PROJECT_ROOT / "reports"
    sign_names_path: Path = PROJECT_ROOT / SIGN_NAMES_FILE

    # Training
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    dropout_conv: float = 0.3
    dropout_fc: float = 0.5
    seed: int = 42
    early_stopping_patience: int = 7  # set to 0 to disable early stopping

    # Model
    num_classes: int = NUM_CLASSES
    image_shape: Tuple[int, int, int] = IMAGE_SHAPE

    # Preprocessing
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    def __post_init__(self) -> None:
        """Coerce path-like inputs (e.g. from argparse) to ``Path`` objects."""
        self.data_dir = Path(self.data_dir)
        self.model_dir = Path(self.model_dir)
        self.reports_dir = Path(self.reports_dir)
        self.sign_names_path = Path(self.sign_names_path)

    @property
    def model_path(self) -> Path:
        """Path of the final trained model."""
        return Path(self.model_dir) / MODEL_FILENAME

    @property
    def checkpoint_path(self) -> Path:
        """Path of the best-validation checkpoint written during training."""
        return Path(self.model_dir) / CHECKPOINT_FILENAME

    def ensure_dirs(self) -> None:
        """Create output directories if they do not exist yet."""
        for directory in (self.data_dir, self.model_dir, self.reports_dir):
            Path(directory).mkdir(parents=True, exist_ok=True)
