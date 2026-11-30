"""Train a half-scale Cellpose model from ``training_image_masks``.

The existing experiment uses 2C and 4C for training and 1C for validation.
Images and masks are resized in memory to 1224 x 960; source files are not
modified. The model and its training report are saved under ``Cellpose/models``.

Run:
    python train_cellpose_halfscale.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from train_cellpose import main as train_main


TRAINING_DIR = Path(__file__).resolve().parent
CELLPOSE_ROOT = TRAINING_DIR.parent
DATA_DIR = TRAINING_DIR / "training_image_masks"
MODELS_DIR = CELLPOSE_ROOT / "models"

MODEL_NAME = "flax_cellpose_2C_4C_halfscale"
REPORT_DIR = MODELS_DIR / f"{MODEL_NAME}_training_report"
TARGET_WIDTH = 1224
TARGET_HEIGHT = 960


def main() -> None:
    """Pass this workflow's fixed paths and settings to the training code."""

    sys.argv = [
        sys.argv[0],
        "--data-dir",
        str(DATA_DIR),
        "--train-stems",
        "2C",
        "4C",
        "--test-dir",
        str(DATA_DIR),
        "--test-stems",
        "1C",
        "--train",
        "--resize-width",
        str(TARGET_WIDTH),
        "--resize-height",
        str(TARGET_HEIGHT),
        "--epochs",
        "100",
        "--samples-per-epoch",
        "32",
        "--batch-size",
        "1",
        "--learning-rate",
        "1e-5",
        "--weight-decay",
        "0.1",
        "--tile-size",
        "256",
        "--model-name",
        MODEL_NAME,
        "--model-root",
        str(CELLPOSE_ROOT),
        "--output-dir",
        str(REPORT_DIR),
        "--pretrained-model",
        "cpsam_v2",
        "--device",
        "auto",
        "--seed",
        "42",
    ]
    train_main()


if __name__ == "__main__":
    main()
