# Traffic Sign Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A TensorFlow 2 / Keras implementation of a VGG-style convolutional neural network for classifying
43 classes of German traffic signs from the
[German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_news.html).

**Version 2.0** is a ground-up refactor of the original TensorFlow 1.x project: the same architecture
and preprocessing idea, rebuilt as a documented Python package with a reproducible command line
interface, proper evaluation reports, and a test suite.

---

## Features

- **VGG-style CNN** — 3 convolutional blocks (32 → 64 → 128 filters), 3 dense layers, ~0.57 M parameters.
- **Reproducible training CLI** — fixed seeds, best-checkpoint saving, early stopping, and a saved `.keras` model.
- **Complete evaluation** — test accuracy, per-class precision/recall/F1, confusion matrix (CSV + PNG),
  and a sample of misclassified images.
- **Automatic dataset downloader** — fetches and extracts the pickled 32×32 GTSRB splits.
- **Tested** — 12 synthetic-data tests covering loading, preprocessing, model shape, training,
  evaluation, and plotting without requiring the full dataset.
- **Clean repository** — `requirements.txt`, `.gitignore`, MIT `LICENSE`.

## Project Structure

```
Traffic_Sign_Project/
├── traffic_signs/              # Python package (importable when run from the repo root)
│   ├── __init__.py
│   ├── config.py               # Paths, hyper-parameters and PreprocessConfig dataclasses
│   ├── data.py                 # Pickle loading, sign names, dataset downloader
│   ├── preprocess.py           # Grayscale → CLAHE → normalization pipeline
│   ├── model.py                # build_vggnet(): Keras 3 functional model
│   └── visualize.py            # Plotting helpers (save-only, side-effect free)
├── scripts/
│   └── download_data.py        # Downloads + extracts train.p / valid.p / test.p into data/
├── tests/
│   └── test_pipeline.py        # Synthetic end-to-end smoke tests (unittest)
├── train.py                    # Training entry point
├── evaluate.py                 # Evaluation entry point
├── signnames.csv               # ClassId -> SignName mapping (43 classes)
├── requirements.txt
├── LICENSE                     # MIT
└── README.md
```

## Dataset

The project uses the **German Traffic Sign Recognition Benchmark (GTSRB)**:
more than 50,000 real traffic sign images across **43 classes**, pre-resized to **32×32 pixels**
and distributed as Python pickles (`train.p`, `valid.p`, `test.p`).

| Split | Images | Purpose |
|---|---|---|
| `train.p` | 34,799 | Model training |
| `valid.p` | 4,410 | Hyper-parameter tuning / early stopping |
| `test.p` | 12,630 | Final held-out evaluation |

Dataset page: [benchmark.ini.rub.de](https://benchmark.ini.rub.de/gtsrb_news.html).
The pickled archive is available from the
[original pre-processed download](https://d17h27t6h515a5.cloudfront.net/topher/2017/February/5898cd6f_traffic-signs-data/traffic-signs-data.zip).

> The dataset is **not** committed to this repository (`data/` is git-ignored). Download it with the helper script below.

## Installation

Requires **Python 3.9–3.12** and **TensorFlow 2.16+** (CPU or GPU).

```bash
git clone https://github.com/EL4EI5/Traffic-Sign-Classification.git
cd Traffic-Sign-Classification

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Download and extract the dataset (~300 MB archive) into `data/`:

```bash
python scripts/download_data.py
```

The script skips the download if `data/train.p`, `data/valid.p` and `data/test.p` already exist
(use `--force` to re-download, `--data-dir` to change the destination).

## Usage

### Train

```bash
python train.py
```

With custom settings:

```bash
python train.py --epochs 30 --batch-size 64 --learning-rate 0.001 --seed 42
```

Training writes:

- `model/best_model.keras` — checkpoint with the best validation accuracy
- `model/vggnet_gtsrb.keras` — final model (best restored weights)
- `reports/samples_{train,valid,test}.png`, `reports/class_distribution.png`, `reports/preprocessing_stages.png`
- `reports/training_history.png` — accuracy and loss curves

Run `python train.py --help` for all options:

| Option | Default | Description |
|---|---|---|
| `--data-dir` | `data` | Directory with `train.p`, `valid.p`, `test.p` |
| `--model-dir` | `model` | Where the trained model is written |
| `--reports-dir` | `reports` | Where figures and reports are written |
| `--epochs` | `30` | Maximum number of training epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--learning-rate` | `0.001` | Adam learning rate |
| `--dropout-conv` | `0.3` | Dropout after each convolutional block |
| `--dropout-fc` | `0.5` | Dropout after each dense layer |
| `--seed` | `42` | Random seed (Python, NumPy, TensorFlow) |
| `--early-stopping-patience` | `7` | Epochs without `val_loss` improvement before stopping (`0` disables) |
| `--no-clahe` | off | Disable CLAHE in preprocessing |
| `--no-plots` | off | Skip exploratory figures |

### Evaluate

```bash
python evaluate.py --model-path model/vggnet_gtsrb.keras
```

Evaluation writes to `reports/`:

| File | Content |
|---|---|
| `metrics.json` | Test accuracy, macro precision/recall/F1, counts |
| `classification_report.txt` | Per-class precision, recall, F1, support |
| `per_class_metrics.csv` | Same per-class metrics as CSV |
| `confusion_matrix.csv` | Raw confusion-matrix counts (rows = true, columns = predicted) |
| `confusion_matrix.png` | Row-normalised confusion matrix |
| `misclassified.png` | Grid of misclassified test images with true/predicted labels |

`--no-clahe` must match the setting used during training (CLAHE is enabled by default in both scripts).

### Tests

The test suite uses synthetic 32×32 images written in the exact GTSRB pickle format, so it runs
without downloading anything:

```bash
python -m unittest discover -s tests -v
```

It covers data loading, dataset extraction, preprocessing shapes/ranges, model output shape and
parameter count, plotting helpers, and a real one-epoch `train.py` → `evaluate.py` round trip.

## Preprocessing

Each RGB image goes through the following stages (see `reports/preprocessing_stages.png`):

1. **Grayscale** — BT.601 luminance (`cv2.COLOR_RGB2GRAY`), reducing the input to one channel.
2. **CLAHE** — contrast-limited adaptive histogram equalisation (`clipLimit=2.0`, `8×8` tiles)
   to normalise local contrast across lighting conditions.
3. **Normalization** — pixel values scaled from `[0, 255]` to `[0, 1]` (float32), channel axis added
   → input shape `(32, 32, 1)`.

> The original project used `skimage.filters.rank.equalize` with a disk radius of 30 pixels, which
> is larger than the 32×32 image itself. That API was removed in scikit-image 0.25; OpenCV's CLAHE
> serves the same purpose, is faster, and is actively maintained.

## Model Architecture

Defined in `traffic_signs/model.py`:

| Block | Layers | Output shape | Parameters |
|---|---|---|---|
| Input | — | (32, 32, 1) | 0 |
| Conv block 1 | Conv3×3(32) → Conv3×3(32) → MaxPool2×2 → Dropout(0.3) | (16, 16, 32) | 9,568 |
| Conv block 2 | Conv3×3(64) → Conv3×3(64) → MaxPool2×2 → Dropout(0.3) | (8, 8, 64) | 55,424 |
| Conv block 3 | Conv3×3(128) → Conv3×3(128) → MaxPool2×2 → Dropout(0.3) | (4, 4, 128) | 221,440 |
| Flatten | — | (2048,) | 0 |
| Fully connected 1 | Dense(128, ReLU) → Dropout(0.5) | (128,) | 262,272 |
| Fully connected 2 | Dense(128, ReLU) → Dropout(0.5) | (128,) | 16,512 |
| Output | Dense(43), raw logits | (43,) | 5,547 |
| **Total** | | | **570,763** |

- Convolution and dense kernels use `TruncatedNormal(mean=0, stddev=0.1)`; biases start at zero.
- The model outputs **logits** and is compiled with `SparseCategoricalCrossentropy(from_logits=True)`,
  which is numerically equivalent to the original softmax + one-hot cross-entropy.
- Optimizer: Adam, default learning rate `1e-3`.

## Training Setup

| Setting | Value |
|---|---|
| Epochs | up to 30 |
| Batch size | 64 |
| Optimizer | Adam (`lr=1e-3`) |
| Loss | Sparse categorical cross-entropy (from logits) |
| Checkpoint | `val_accuracy`, best only |
| Early stopping | `val_loss`, patience 7, restores best weights |
| Seed | 42 |

## Results

Measured results are produced by `evaluate.py` and written to `reports/metrics.json`; this README
does not fabricate numbers. To populate them on the real dataset:

```bash
python scripts/download_data.py
python train.py
python evaluate.py
```

The original v1 project reported that validation accuracy saturated after roughly 10 epochs on
this architecture, which is why early stopping (patience 7) and best-checkpoint saving are enabled
by default in v2.

The v2.0 code has been verified end-to-end with the synthetic test suite (shape/range checks,
one-epoch training, model save/load, and every evaluation artifact).

## What Changed in v2.0

| Area | v1 (original) | v2.0 |
|---|---|---|
| Framework | TensorFlow 1.x (`tf.placeholder`, `tf.Session`, `tf.contrib`) — no longer runnable | TensorFlow 2 / Keras 3 functional API |
| Project layout | Five flat scripts + global graph placeholders | `traffic_signs/` package, CLI entry points, tests |
| Preprocessing | Skimage local equalisation (removed API), Python loop | Vectorised OpenCV pipeline (grayscale + CLAHE) |
| Confusion matrix | Function shadowed the sklearn import and recursed infinitely; was passed `X_test` instead of true labels | Fixed: uses `y_true` vs `y_pred`, saves normalised PNG + raw CSV |
| Separation of concerns | `plot_figures()` returned the preprocessed training data | Plotting is save-only; preprocessing lives in `preprocess.py` |
| Training | `y_valid` read from global scope, hardcoded 43 classes, no seeds, no checkpoints | Explicit validation data, configurable classes, seeds, checkpoints, early stopping |
| Sampling bug | `random.randint(0, len(dataset))` could index out of bounds | Safe `rng.choice` without replacement |
| Observability | `print` statements | Structured `logging`, saved history curves, JSON/CSV/PNG reports |
| Evaluation | Accuracy printed only | Accuracy, per-class report, confusion matrix, misclassified examples |
| Repository hygiene | No requirements, ignore file, or license | `requirements.txt`, `.gitignore`, MIT `LICENSE`, rewritten README |

**Breaking changes:** the old top-level modules (`VGGnet.py`, `config.py`, `preprocess.py`,
`plot.py`, `main.py`) were removed; use `train.py` / `evaluate.py` and the `traffic_signs` package.
Synthetic checkpoints from v1 (`model/VGGNet`) are not compatible with v2; retrain the model.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- [German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_news.html) —
  J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel.
- The pre-processed 32×32 pickle archive distributed with the original project.
