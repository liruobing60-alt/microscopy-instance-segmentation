"""Train the existing half-scale Cellpose experiment on Centaure.

This is a standalone HPC entry point. It intentionally preserves the local
experiment design while moving paths, CUDA checks, logs, models, and reports to
the persistent ``~/Ruobing`` hierarchy.

Expected source data (full resolution, 2448 x 1920)::

    ~/Ruobing/dataset/train_label/1C.png ... 10C.png
    ~/Ruobing/dataset/train_label/1C_masks.tif ... 10C_masks.tif

The ten whole-image pairs are randomly divided into 80% training and 20%
validation with the fixed experiment seed. The split is never performed at the
tile level, so one source image cannot leak into both subsets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from cellpose import io, metrics, models, train
from PIL import Image
from scipy import ndimage


EXPERIMENT_NAME = "flax_cellpose_10images_halfscale_80_20"
MODEL_NAME = "flax_cellpose_10images_halfscale_80_20"
PRETRAINED_MODEL = "cpsam_v2"
ALL_STEMS = tuple(f"{index}C" for index in range(1, 11))
TRAIN_FRACTION = 0.8
VALIDATION_FRACTION = 0.2

ORIGINAL_SIZE = (2448, 1920)  # width, height
HALFSCALE_SIZE = (1224, 960)  # width, height

# These values deliberately match train_cellpose_halfscale.py.
EPOCHS = 100
SAMPLES_PER_EPOCH = 32
BATCH_SIZE = 1
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.1
TILE_SIZE = 256
SEED = 42
USE_BFLOAT16 = False
MIN_TRAIN_MASKS = 5
# Exact 2x NEAREST downsampling can occasionally leave a one-pixel island from
# a thin protrusion. Remove only negligible secondary fragments; any larger
# disconnected component remains a hard error requiring annotation review.
MAX_HALFSCALE_FRAGMENT_AREA = 4

# These values deliberately match the existing full-image evaluation.
EVAL_DIAMETER = None
EVAL_FLOW_THRESHOLD = 0.4
EVAL_CELLPROB_THRESHOLD = 0.0
EVAL_MIN_SIZE = 15
IOU_THRESHOLDS = np.asarray([0.5, 0.75, 0.9], dtype=float)

DATASET_IMAGE_FIELDS = (
    "split",
    "image",
    "height",
    "width",
    "channels",
    "dtype",
    "mean_intensity",
    "std_intensity",
    "instance_count",
    "foreground_px",
    "foreground_fraction",
    "area_px_min",
    "area_px_median",
    "area_px_mean",
    "area_px_max",
    "sha256_image",
    "sha256_mask",
)
DATASET_INSTANCE_FIELDS = ("split", "image", "label_id", "area_px")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the fixed half-scale Cellpose experiment on one A100 GPU."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Ruobing",
        help="Persistent project root (default: ~/Ruobing).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Folder containing 1C.png...10C.png and matching *_masks.tif "
            "files (default: <root>/dataset/train_label)."
        ),
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=None,
        help=(
            "Generated half-scale dataset (default: "
            "<root>/dataset/halfscale_1224x960)."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional report run identifier; defaults to the SLURM job ID.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate packages and full-resolution source pairs without training.",
    )
    return parser.parse_args()


def resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(output_path: Path, payload: dict[str, Any]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(output_path)
    return output_path


def write_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    fieldnames: tuple[str, ...] | list[str],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Tee:
    """Mirror Python output to SLURM and the permanent training log."""

    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def split_stems() -> tuple[tuple[str, ...], tuple[str, ...]]:
    shuffled = list(ALL_STEMS)
    random.Random(SEED).shuffle(shuffled)
    train_count = int(len(shuffled) * TRAIN_FRACTION)
    if train_count != 8 or len(shuffled) - train_count != 2:
        raise RuntimeError("The fixed 10-image 80/20 split must produce 8 + 2 images.")

    def natural_key(stem: str) -> int:
        return int(stem.removesuffix("C"))

    train_stems = tuple(sorted(shuffled[:train_count], key=natural_key))
    validation_stems = tuple(sorted(shuffled[train_count:], key=natural_key))
    if set(train_stems) & set(validation_stems):
        raise RuntimeError("Train/validation split overlap detected.")
    if set(train_stems) | set(validation_stems) != set(ALL_STEMS):
        raise RuntimeError("Train/validation split does not cover all input images.")
    return train_stems, validation_stems


def fixed_parameters() -> dict[str, Any]:
    train_stems, validation_stems = split_stems()
    return {
        "all_stems": ALL_STEMS,
        "train_stems": train_stems,
        "validation_stems": validation_stems,
        "split_unit": "whole image",
        "split_method": "random.Random(seed).shuffle",
        "train_fraction": TRAIN_FRACTION,
        "validation_fraction": VALIDATION_FRACTION,
        "split_seed": SEED,
        "original_size_wh": ORIGINAL_SIZE,
        "halfscale_size_wh": HALFSCALE_SIZE,
        "image_resize": "Pillow BOX",
        "mask_resize": "Pillow NEAREST",
        "pretrained_model": PRETRAINED_MODEL,
        "epochs": EPOCHS,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "tile_size": TILE_SIZE,
        "seed": SEED,
        "use_bfloat16": USE_BFLOAT16,
        "min_train_masks": MIN_TRAIN_MASKS,
        "evaluation": {
            "diameter": EVAL_DIAMETER,
            "flow_threshold": EVAL_FLOW_THRESHOLD,
            "cellprob_threshold": EVAL_CELLPROB_THRESHOLD,
            "min_size": EVAL_MIN_SIZE,
            "iou_thresholds": IOU_THRESHOLDS,
        },
    }


def print_fixed_parameters() -> None:
    params = fixed_parameters()
    print("Fixed experiment design:")
    print(f"  all images: {', '.join(ALL_STEMS)}")
    print(f"  train (80%): {', '.join(params['train_stems'])}")
    print(f"  validation (20%): {', '.join(params['validation_stems'])}")
    print(f"  scale: {ORIGINAL_SIZE} -> {HALFSCALE_SIZE}")
    print(f"  pretrained model: {PRETRAINED_MODEL}")
    print(
        f"  epochs={params['epochs']}, samples/epoch={params['samples_per_epoch']}, "
        f"batch={params['batch_size']}, learning_rate={params['learning_rate']}, "
        f"weight_decay={params['weight_decay']}, tile={params['tile_size']}"
    )


def validate_python_packages() -> dict[str, Any]:
    versions = {
        "python": platform.python_version(),
        "cellpose": package_version("cellpose"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": package_version("scipy"),
        "tifffile": package_version("tifffile"),
        "pillow": package_version("pillow"),
        "matplotlib": package_version("matplotlib"),
    }
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(
            f"Expected Python 3.10.x, found {platform.python_version()} at {sys.executable}"
        )
    if versions["cellpose"] != "4.2.1.1":
        raise RuntimeError(
            f"Expected Cellpose 4.2.1.1, found {versions['cellpose']!r}."
        )
    if versions["matplotlib"] is None:
        raise RuntimeError(
            "matplotlib is missing; install it before training because the detailed "
            "report requires PNG plots."
        )
    if not str(torch.__version__).startswith("2.5.1+cu124"):
        print(
            "WARNING: expected PyTorch 2.5.1+cu124, "
            f"but found {torch.__version__}."
        )
    return versions


def validate_cuda_a100() -> tuple[torch.device, dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Confirm that the job was submitted to gpu-a100.q "
            "with --gres=gpu:a100:1 and that ~/Ruobing/cellpose_env is active."
        )

    visible_count = torch.cuda.device_count()
    if visible_count != 1:
        raise RuntimeError(
            f"Expected exactly one visible CUDA GPU, found {visible_count}. "
            "This experiment is single-GPU only."
        )

    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(device)
    if "A100" not in device_name.upper():
        raise RuntimeError(f"Expected an NVIDIA A100, found: {device_name}")

    properties = torch.cuda.get_device_properties(device)
    details = {
        "device": str(device),
        "name": device_name,
        "visible_device_count": visible_count,
        "total_memory_bytes": int(properties.total_memory),
        "compute_capability": [int(properties.major), int(properties.minor)],
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    return device, details


def nvidia_smi_output() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,pci.bus_id",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except Exception as exc:
        return {"command": command, "error": repr(exc)}


def slurm_environment() -> dict[str, str | None]:
    names = (
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_NODELIST",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_NODE",
        "SLURM_GPUS",
        "SLURM_GPUS_ON_NODE",
        "CUDA_VISIBLE_DEVICES",
    )
    return {name: os.environ.get(name) for name in names}


def source_pair_paths(
    images_dir: Path, labels_dir: Path, stem: str
) -> tuple[Path, Path]:
    return images_dir / f"{stem}.png", labels_dir / f"{stem}_masks.tif"


def validate_mask(mask: np.ndarray, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if mask.ndim != 2:
        raise ValueError(f"{mask_path}: mask must be 2-D, got {mask.shape}")
    if not np.issubdtype(mask.dtype, np.integer):
        raise TypeError(f"{mask_path}: mask must use an integer dtype")
    if int(mask.min()) < 0:
        raise ValueError(f"{mask_path}: negative labels are not allowed")
    if int(mask.max()) > np.iinfo(np.uint16).max:
        raise ValueError(f"{mask_path}: labels exceed uint16 range")

    ids, counts = np.unique(mask, return_counts=True)
    foreground_ids = ids[ids != 0]
    foreground_counts = counts[ids != 0]
    expected_ids = np.arange(1, len(foreground_ids) + 1)
    if not np.array_equal(foreground_ids, expected_ids):
        raise ValueError(f"{mask_path}: instance IDs must be consecutive from 1")
    if len(foreground_ids) < MIN_TRAIN_MASKS:
        raise ValueError(
            f"{mask_path}: only {len(foreground_ids)} instances; "
            f"minimum is {MIN_TRAIN_MASKS}"
        )

    disconnected: list[tuple[int, int]] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for label_id in foreground_ids:
        component_count = ndimage.label(mask == label_id, structure=structure)[1]
        if component_count != 1:
            disconnected.append((int(label_id), int(component_count)))
    if disconnected:
        raise ValueError(
            f"{mask_path}: labels with disconnected regions: {disconnected}"
        )
    return foreground_ids, foreground_counts


def remove_tiny_halfscale_fragments(
    mask: np.ndarray,
    mask_path: Path,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    cleaned = mask.copy()
    corrections: list[dict[str, Any]] = []
    structure = np.ones((3, 3), dtype=np.uint8)

    for label_id in np.unique(cleaned):
        if label_id == 0:
            continue
        components, component_count = ndimage.label(
            cleaned == label_id,
            structure=structure,
        )
        if component_count == 1:
            continue

        component_areas = np.bincount(components.ravel())[1:]
        largest_component = int(np.argmax(component_areas)) + 1
        for component_id, area_value in enumerate(component_areas, start=1):
            if component_id == largest_component:
                continue
            area = int(area_value)
            if area > MAX_HALFSCALE_FRAGMENT_AREA:
                raise ValueError(
                    f"{mask_path}: label {int(label_id)} became disconnected "
                    f"after half-scaling, with component areas "
                    f"{component_areas.astype(int).tolist()}. Only secondary "
                    f"fragments <= {MAX_HALFSCALE_FRAGMENT_AREA} pixels can be "
                    "removed automatically."
                )
            cleaned[components == component_id] = 0
            correction = {
                "mask": mask_path.name,
                "label_id": int(label_id),
                "removed_component_id": component_id,
                "removed_area_px": area,
                "retained_area_px": int(component_areas[largest_component - 1]),
                "reason": "tiny disconnected fragment created by NEAREST half-scaling",
            }
            corrections.append(correction)
            print(
                "WARNING: removed half-scale sampling fragment: "
                f"{correction}"
            )

    return cleaned, corrections


def inspect_source_pairs(
    images_dir: Path, labels_dir: Path
) -> dict[str, dict[str, Any]]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Training image folder does not exist: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"train_label folder does not exist: {labels_dir}")

    summary: dict[str, dict[str, Any]] = {}
    for stem in ALL_STEMS:
        image_path, mask_path = source_pair_paths(images_dir, labels_dir, stem)
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing source image: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing source mask: {mask_path}")

        with Image.open(image_path) as image_handle:
            image_size = image_handle.size
            image_mode = image_handle.mode
        if image_size != ORIGINAL_SIZE:
            raise ValueError(
                f"{image_path}: expected size {ORIGINAL_SIZE}, got {image_size}"
            )

        mask = tifffile.imread(mask_path)
        if mask.shape != (ORIGINAL_SIZE[1], ORIGINAL_SIZE[0]):
            raise ValueError(
                f"{mask_path}: expected shape "
                f"{(ORIGINAL_SIZE[1], ORIGINAL_SIZE[0])}, got {mask.shape}"
            )
        foreground_ids, foreground_counts = validate_mask(mask, mask_path)
        summary[stem] = {
            "image": image_path,
            "mask": mask_path,
            "image_size": image_size,
            "image_mode": image_mode,
            "mask_dtype": str(mask.dtype),
            "instance_count": int(len(foreground_ids)),
            "area_px_min": int(foreground_counts.min()),
            "area_px_median": float(np.median(foreground_counts)),
            "area_px_max": int(foreground_counts.max()),
            "image_sha256": sha256_file(image_path),
            "mask_sha256": sha256_file(mask_path),
        }
        print(
            f"Source {stem}: size={image_size}, instances={len(foreground_ids)}, "
            f"mask_dtype={mask.dtype}"
        )
    return summary


def prepare_halfscale_dataset(
    images_dir: Path,
    labels_dir: Path,
    prepared_dir: Path,
    train_stems: tuple[str, ...],
    validation_stems: tuple[str, ...],
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    prepared_dir.mkdir(parents=True, exist_ok=True)
    train_dir = prepared_dir / "train_80_percent"
    validation_dir = prepared_dir / "validation_20_percent"
    train_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)
    corrections: list[dict[str, Any]] = []

    for stem in ALL_STEMS:
        image_path, mask_path = source_pair_paths(images_dir, labels_dir, stem)
        output_image_path = prepared_dir / f"{stem}.png"
        output_mask_path = prepared_dir / f"{stem}_masks.tif"

        with Image.open(image_path) as image_handle:
            image = image_handle.convert("RGB")
            if image.size != ORIGINAL_SIZE:
                raise ValueError(
                    f"{image_path}: expected size {ORIGINAL_SIZE}, got {image.size}"
                )
            resized_image = image.resize(HALFSCALE_SIZE, Image.Resampling.BOX)
            resized_image.save(output_image_path)

        label_mask = tifffile.imread(mask_path)
        original_labels = np.unique(label_mask)
        resized_mask_image = Image.fromarray(label_mask.astype(np.uint16)).resize(
            HALFSCALE_SIZE,
            Image.Resampling.NEAREST,
        )
        resized_mask = np.asarray(resized_mask_image, dtype=np.uint16)
        resized_labels = np.unique(resized_mask)
        if not np.array_equal(original_labels, resized_labels):
            missing = np.setdiff1d(original_labels, resized_labels)
            raise ValueError(
                f"Instance labels changed after half-scaling {mask_path}; "
                f"missing labels: {missing.tolist()}"
            )
        resized_mask, image_corrections = remove_tiny_halfscale_fragments(
            resized_mask,
            output_mask_path,
        )
        corrections.extend(image_corrections)
        cleaned_labels = np.unique(resized_mask)
        if not np.array_equal(original_labels, cleaned_labels):
            raise ValueError(
                f"Instance labels changed while cleaning {mask_path}; "
                "a complete instance may have disappeared."
            )
        validate_mask(resized_mask, output_mask_path)
        tifffile.imwrite(output_mask_path, resized_mask)

        if stem in train_stems:
            split_dir = train_dir
        elif stem in validation_stems:
            split_dir = validation_dir
        else:
            raise RuntimeError(f"{stem} is missing from the generated split")
        shutil.copy2(output_image_path, split_dir / output_image_path.name)
        shutil.copy2(output_mask_path, split_dir / output_mask_path.name)
        print(
            f"Prepared {stem}: image={resized_image.size}, "
            f"mask={resized_mask.shape}, instances={int(resized_mask.max())}"
        )

    return (
        {"root": prepared_dir, "train": train_dir, "validation": validation_dir},
        corrections,
    )


def load_pair(data_dir: Path, stem: str) -> tuple[np.ndarray, np.ndarray, Path, Path]:
    image_path = data_dir / f"{stem}.png"
    mask_path = data_dir / f"{stem}_masks.tif"
    if not image_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(
            f"Incomplete prepared pair for {stem}: {image_path}, {mask_path}"
        )
    image = io.imread(str(image_path))
    mask = tifffile.imread(mask_path)
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Prepared pair {stem} is misaligned: image={image.shape[:2]}, "
            f"mask={mask.shape}"
        )
    if mask.shape != (HALFSCALE_SIZE[1], HALFSCALE_SIZE[0]):
        raise ValueError(f"Prepared {stem} has unexpected shape: {mask.shape}")
    validate_mask(mask, mask_path)
    return image, mask, image_path, mask_path


def save_overlay(image: np.ndarray, mask: np.ndarray, output_path: Path) -> None:
    if image.ndim == 2:
        rgb = np.repeat(image[..., None], 3, axis=-1)
    else:
        rgb = image[..., :3].copy()
    if rgb.dtype != np.uint8:
        rgb_float = rgb.astype(np.float32)
        low, high = np.percentile(rgb_float, (1, 99))
        rgb = np.clip((rgb_float - low) * 255 / max(high - low, 1e-6), 0, 255)
        rgb = rgb.astype(np.uint8)

    boundary = np.zeros(mask.shape, dtype=bool)
    vertical = mask[1:, :] != mask[:-1, :]
    horizontal = mask[:, 1:] != mask[:, :-1]
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary &= mask != 0
    overlay = rgb.copy()
    overlay[boundary] = (255, 0, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_path, quality=92)


def collect_dataset_information(
    prepared: dict[str, Path],
    report_dir: Path,
    train_stems: tuple[str, ...],
    validation_stems: tuple[str, ...],
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[str],
    list[np.ndarray],
    list[np.ndarray],
    list[str],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    train_images: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    train_files: list[str] = []
    validation_images: list[np.ndarray] = []
    validation_labels: list[np.ndarray] = []
    validation_files: list[str] = []
    image_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []

    for split, data_dir, stems in (
        ("train", prepared["train"], train_stems),
        ("validation", prepared["validation"], validation_stems),
    ):
        for stem in stems:
            image, label_image, image_path, mask_path = load_pair(data_dir, stem)
            ids, counts = np.unique(label_image, return_counts=True)
            foreground_ids = ids[ids != 0]
            foreground_counts = counts[ids != 0].astype(np.int64)
            foreground_px = int(foreground_counts.sum())
            image_float = image.astype(np.float32, copy=False)
            image_rows.append(
                {
                    "split": split,
                    "image": image_path.name,
                    "height": int(label_image.shape[0]),
                    "width": int(label_image.shape[1]),
                    "channels": 1 if image.ndim == 2 else int(image.shape[2]),
                    "dtype": str(image.dtype),
                    "mean_intensity": float(np.mean(image_float)),
                    "std_intensity": float(np.std(image_float)),
                    "instance_count": int(len(foreground_counts)),
                    "foreground_px": foreground_px,
                    "foreground_fraction": float(foreground_px / label_image.size),
                    "area_px_min": int(foreground_counts.min()),
                    "area_px_median": float(np.median(foreground_counts)),
                    "area_px_mean": float(np.mean(foreground_counts)),
                    "area_px_max": int(foreground_counts.max()),
                    "sha256_image": sha256_file(image_path),
                    "sha256_mask": sha256_file(mask_path),
                }
            )
            for label_id, area_px in zip(foreground_ids, foreground_counts):
                instance_rows.append(
                    {
                        "split": split,
                        "image": image_path.name,
                        "label_id": int(label_id),
                        "area_px": int(area_px),
                    }
                )

            save_overlay(
                image,
                label_image,
                report_dir / "ground_truth_overlays" / f"{stem}_mask_overlay.jpg",
            )
            if split == "train":
                train_images.append(image)
                train_labels.append(label_image)
                train_files.append(str(image_path))
            else:
                validation_images.append(image)
                validation_labels.append(label_image)
                validation_files.append(str(image_path))

    write_csv(report_dir / "dataset_images.csv", image_rows, DATASET_IMAGE_FIELDS)
    write_csv(
        report_dir / "dataset_instances.csv",
        instance_rows,
        DATASET_INSTANCE_FIELDS,
    )
    return (
        train_images,
        train_labels,
        train_files,
        validation_images,
        validation_labels,
        validation_files,
        image_rows,
        instance_rows,
    )


def save_losses(
    report_dir: Path,
    train_losses: np.ndarray,
    validation_losses: np.ndarray | None,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    train_values = np.asarray(train_losses).reshape(-1)
    validation_values = (
        None
        if validation_losses is None
        else np.asarray(validation_losses).reshape(-1)
    )
    row_count = max(
        len(train_values),
        len(validation_values) if validation_values is not None else 0,
    )
    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        train_value = float(train_values[index]) if index < len(train_values) else None
        validation_value = (
            float(validation_values[index])
            if validation_values is not None and index < len(validation_values)
            else None
        )
        rows.append(
            {
                "epoch": index + 1,
                "train_loss": train_value,
                "validation_loss": validation_value,
            }
        )

    csv_path = report_dir / "losses.csv"
    write_csv(csv_path, rows, ("epoch", "train_loss", "validation_loss"))
    history_path = save_json(
        report_dir / "training_history.json",
        {
            "raw_values_modified": False,
            "validation_zero_note": (
                "Cellpose may use zero placeholders on epochs without validation; "
                "raw zeros are retained here."
            ),
            "history": rows,
        },
    )
    return csv_path, history_path, rows


def summarize_dataset(
    image_rows: list[dict[str, Any]], instance_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        split_images = [row for row in image_rows if row["split"] == split]
        areas = np.asarray(
            [row["area_px"] for row in instance_rows if row["split"] == split],
            dtype=float,
        )
        summary[split] = {
            "image_count": len(split_images),
            "instance_count": int(sum(row["instance_count"] for row in split_images)),
            "foreground_fraction_mean": float(
                np.mean([row["foreground_fraction"] for row in split_images])
            ),
            "area_px_min": float(np.min(areas)),
            "area_px_median": float(np.median(areas)),
            "area_px_mean": float(np.mean(areas)),
            "area_px_max": float(np.max(areas)),
        }
    return summary


def finite_loss_summary(values: np.ndarray, ignore_zeros: bool) -> dict[str, Any] | None:
    values = np.asarray(values, dtype=float)
    visible = np.isfinite(values)
    if ignore_zeros:
        visible &= values != 0
    if not np.any(visible):
        return None
    epochs = np.arange(1, len(values) + 1)[visible]
    finite_values = values[visible]
    best_index = int(np.argmin(finite_values))
    first = float(finite_values[0])
    final = float(finite_values[-1])
    return {
        "value_count": int(len(finite_values)),
        "first": first,
        "final": final,
        "best": float(finite_values[best_index]),
        "best_epoch": int(epochs[best_index]),
        "change": final - first,
        "change_percent": ((final - first) / abs(first) * 100 if first else None),
    }


def summarize_losses(loss_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_values = np.asarray([row["train_loss"] for row in loss_rows], dtype=float)
    validation_values = np.asarray(
        [
            np.nan if row["validation_loss"] is None else row["validation_loss"]
            for row in loss_rows
        ],
        dtype=float,
    )
    return {
        "epoch_rows": len(loss_rows),
        "raw_value_counts": {
            "train_zero": int(np.count_nonzero(train_values == 0)),
            "train_nan": int(np.count_nonzero(np.isnan(train_values))),
            "validation_zero": int(np.count_nonzero(validation_values == 0)),
            "validation_nan": int(np.count_nonzero(np.isnan(validation_values))),
        },
        "train": finite_loss_summary(train_values, ignore_zeros=False),
        "validation": finite_loss_summary(validation_values, ignore_zeros=True),
    }


def evaluate_full_images(
    model_path: Path,
    device: torch.device,
    prepared: dict[str, Path],
    report_dir: Path,
    train_stems: tuple[str, ...],
    validation_stems: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    evaluation_dir = report_dir / "full_image_evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading trained model for full-image evaluation: {model_path}")
    evaluation_model = models.CellposeModel(
        gpu=True,
        device=device,
        pretrained_model=str(model_path),
        use_bfloat16=USE_BFLOAT16,
    )

    rows: list[dict[str, Any]] = []
    for split, data_dir, stems in (
        ("train", prepared["train"], train_stems),
        ("validation", prepared["validation"], validation_stems),
    ):
        for stem in stems:
            image, true_mask, image_path, _ = load_pair(data_dir, stem)
            print(f"Evaluating {split}/{image_path.name}")
            predicted_mask = evaluation_model.eval(
                image,
                batch_size=BATCH_SIZE,
                diameter=EVAL_DIAMETER,
                flow_threshold=EVAL_FLOW_THRESHOLD,
                cellprob_threshold=EVAL_CELLPROB_THRESHOLD,
                min_size=EVAL_MIN_SIZE,
            )[0]
            predicted_mask = np.asarray(predicted_mask)

            ap, tp, fp, fn = metrics.average_precision(
                true_mask,
                predicted_mask,
                threshold=IOU_THRESHOLDS,
            )
            ap = np.asarray(ap).reshape(-1)
            tp = np.asarray(tp).reshape(-1)
            fp = np.asarray(fp).reshape(-1)
            fn = np.asarray(fn).reshape(-1)
            true_foreground = true_mask > 0
            predicted_foreground = predicted_mask > 0
            intersection = np.logical_and(true_foreground, predicted_foreground).sum()
            union = np.logical_or(true_foreground, predicted_foreground).sum()

            row: dict[str, Any] = {
                "split": split,
                "image": image_path.name,
                "ground_truth_instances": int(true_mask.max()),
                "predicted_instances": int(predicted_mask.max()),
                "foreground_iou": float(intersection / max(union, 1)),
            }
            for index, threshold in enumerate(IOU_THRESHOLDS):
                suffix = str(threshold).replace(".", "_")
                row[f"ap_{suffix}"] = float(ap[index])
                row[f"tp_{suffix}"] = int(tp[index])
                row[f"fp_{suffix}"] = int(fp[index])
                row[f"fn_{suffix}"] = int(fn[index])
            rows.append(row)

            label_dtype = np.uint16 if int(predicted_mask.max()) <= 65535 else np.uint32
            tifffile.imwrite(
                evaluation_dir / f"{stem}_predicted_masks.tif",
                predicted_mask.astype(label_dtype),
            )
            save_overlay(
                image,
                predicted_mask,
                evaluation_dir / f"{stem}_prediction_overlay.jpg",
            )
            print(
                f"  GT={row['ground_truth_instances']}, "
                f"predicted={row['predicted_instances']}, "
                f"AP@0.50={row['ap_0_5']:.4f}"
            )

    fieldnames = list(rows[0].keys())
    metrics_csv = write_csv(
        evaluation_dir / "full_image_metrics.csv", rows, fieldnames
    )
    split_summary: dict[str, Any] = {}
    for split in ("train", "validation"):
        split_rows = [row for row in rows if row["split"] == split]
        split_summary[split] = {
            "image_count": len(split_rows),
            "foreground_iou_mean": float(
                np.mean([row["foreground_iou"] for row in split_rows])
            ),
            "ap_0_5_mean": float(np.mean([row["ap_0_5"] for row in split_rows])),
            "ap_0_75_mean": float(
                np.mean([row["ap_0_75"] for row in split_rows])
            ),
            "ap_0_9_mean": float(np.mean([row["ap_0_9"] for row in split_rows])),
        }
    payload = {
        "model_path": model_path,
        "evaluation_settings": fixed_parameters()["evaluation"],
        "split_summary": split_summary,
        "results": rows,
        "metrics_csv": metrics_csv,
    }
    save_json(evaluation_dir / "full_image_metrics.json", payload)
    return rows, payload


def create_plots(
    report_dir: Path,
    loss_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    instance_rows: list[dict[str, Any]],
    dataset_summary: dict[str, Any],
    loss_summary: dict[str, Any],
    evaluation_rows: list[dict[str, Any]],
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    plot_paths: list[Path] = []

    epochs = np.asarray([row["epoch"] for row in loss_rows], dtype=int)
    train_losses = np.asarray([row["train_loss"] for row in loss_rows], dtype=float)
    validation_losses = np.asarray(
        [
            np.nan if row["validation_loss"] is None else row["validation_loss"]
            for row in loss_rows
        ],
        dtype=float,
    )
    validation_visible = np.isfinite(validation_losses) & (validation_losses != 0)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(epochs, train_losses, color="#235789", linewidth=2, label="train loss")
    if np.any(validation_visible):
        ax.plot(
            epochs[validation_visible],
            validation_losses[validation_visible],
            color="#f18f01",
            marker="s",
            linewidth=2,
            label="validation loss",
        )
    ax.set(title="Training Loss Curve", xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_loss_curve.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)

    if len(train_losses) > 1:
        changes = np.diff(train_losses)
        colors = np.where(changes <= 0, "#2a9d8f", "#e76f51")
        fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
        ax.bar(epochs[1:], changes, color=colors)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set(title="Train Loss Change Per Epoch", xlabel="Epoch", ylabel="Loss change")
        fig.tight_layout()
        path = plot_dir / f"{MODEL_NAME}_loss_change.png"
        fig.savefig(path)
        plt.close(fig)
        plot_paths.append(path)

    names = [f"{row['split']}:{row['image']}" for row in image_rows]
    counts = [int(row["instance_count"]) for row in image_rows]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.bar(names, counts, color="#3d5a80")
    ax.set(title="Annotated Instance Count Per Image", xlabel="Image", ylabel="Instances")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_instance_counts.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)

    areas = np.asarray([row["area_px"] for row in instance_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    bins = min(30, max(5, int(np.sqrt(len(areas)))))
    ax.hist(areas, bins=bins, color="#588157", edgecolor="white")
    ax.axvline(np.median(areas), color="#bc4749", linewidth=2, label="median")
    ax.set(title="Instance Area Distribution", xlabel="Area in pixels", ylabel="Instances")
    ax.legend()
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_area_histogram.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)

    grouped_areas = [
        [
            float(instance["area_px"])
            for instance in instance_rows
            if instance["split"] == image["split"]
            and instance["image"] == image["image"]
        ]
        for image in image_rows
    ]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    box = ax.boxplot(grouped_areas, labels=names, patch_artist=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#98c1d9")
    ax.set(title="Instance Area By Image", xlabel="Image", ylabel="Area in pixels")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_area_boxplot.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)

    metric_names = [f"{row['split']}:{row['image']}" for row in evaluation_rows]
    x_positions = np.arange(len(metric_names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for offset, key, label, color in (
        (-width, "ap_0_5", "AP@0.50", "#2a9d8f"),
        (0.0, "ap_0_75", "AP@0.75", "#e9c46a"),
        (width, "ap_0_9", "AP@0.90", "#e76f51"),
    ):
        ax.bar(
            x_positions + offset,
            [row[key] for row in evaluation_rows],
            width,
            label=label,
            color=color,
        )
    ax.set_xticks(x_positions, metric_names, rotation=30)
    ax.set_ylim(0, 1.05)
    ax.set(title="Full-Image Average Precision", ylabel="Average precision")
    ax.legend()
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_full_image_ap.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)

    validation_rows = [
        row for row in evaluation_rows if row["split"] == "validation"
    ]
    validation_metrics = {
        "ap_0_5": float(np.mean([row["ap_0_5"] for row in validation_rows])),
        "ap_0_75": float(np.mean([row["ap_0_75"] for row in validation_rows])),
        "ap_0_9": float(np.mean([row["ap_0_9"] for row in validation_rows])),
        "foreground_iou": float(
            np.mean([row["foreground_iou"] for row in validation_rows])
        ),
    }
    train_names = [
        Path(row["image"]).stem for row in image_rows if row["split"] == "train"
    ]
    validation_names = [
        Path(row["image"]).stem
        for row in image_rows
        if row["split"] == "validation"
    ]
    train_loss = loss_summary.get("train") or {}
    validation_loss = loss_summary.get("validation") or {}
    summary_lines = [
        "Cellpose Half-Scale Training Report",
        f"Model: {MODEL_NAME}",
        f"Base model: {PRETRAINED_MODEL}",
        f"Train (80%): {', '.join(train_names)}",
        f"Validation (20%): {', '.join(validation_names)}",
        f"Image size: {HALFSCALE_SIZE[0]} x {HALFSCALE_SIZE[1]}",
        f"Epochs: {EPOCHS} | Samples/epoch: {SAMPLES_PER_EPOCH}",
        f"Batch: {BATCH_SIZE} | Tile: {TILE_SIZE} | LR: {LEARNING_RATE:g}",
        "",
        f"First train loss: {train_loss.get('first', float('nan')):.4f}",
        f"Final train loss: {train_loss.get('final', float('nan')):.4f}",
        f"Best train loss: {train_loss.get('best', float('nan')):.4f}",
        f"Best train epoch: {train_loss.get('best_epoch', 'n/a')}",
        f"Final validation loss: {validation_loss.get('final', float('nan')):.4f}",
        "",
        f"Train images/instances: {dataset_summary['train']['image_count']} / "
        f"{dataset_summary['train']['instance_count']}",
        f"Validation images/instances: {dataset_summary['validation']['image_count']} / "
        f"{dataset_summary['validation']['instance_count']}",
        f"Mean validation AP@0.50: {validation_metrics['ap_0_5']:.4f}",
        f"Mean validation AP@0.75: {validation_metrics['ap_0_75']:.4f}",
        f"Mean validation AP@0.90: {validation_metrics['ap_0_9']:.4f}",
        f"Mean validation foreground IoU: "
        f"{validation_metrics['foreground_iou']:.4f}",
    ]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.axis("off")
    ax.text(0.03, 0.97, "\n".join(summary_lines), va="top", family="monospace")
    fig.tight_layout()
    path = plot_dir / f"{MODEL_NAME}_summary.png"
    fig.savefig(path)
    plt.close(fig)
    plot_paths.append(path)
    return plot_paths


def build_manifest(report_dir: Path, model_path: Path) -> Path:
    entries: list[dict[str, Any]] = []
    for path in sorted(report_dir.rglob("*")):
        # training.log is still open and receives final status lines after the
        # manifest is written, so do not publish a checksum that would be stale.
        if path.is_file() and path.name not in {
            "artifact_manifest.json",
            "training.log",
        }:
            entries.append(
                {
                    "path": str(path.relative_to(report_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    entries.append(
        {
            "path": str(model_path),
            "bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        }
    )
    return save_json(
        report_dir / "artifact_manifest.json",
        {"generated_at": datetime.now().astimezone(), "artifacts": entries},
    )


def install_signal_handlers() -> None:
    def handler(signum: int, _frame: Any) -> None:
        signal_name = signal.Signals(signum).name
        raise RuntimeError(f"Process received {signal_name}; SLURM may be terminating the job.")

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def make_run_id(requested: str | None) -> str:
    raw_value = requested or os.environ.get("SLURM_JOB_ID")
    if not raw_value:
        raw_value = datetime.now().strftime("local_%Y%m%d_%H%M%S")
    safe_value = "".join(char if char.isalnum() or char in "-_" else "_" for char in raw_value)
    if not safe_value:
        raise ValueError("run-id must contain at least one letter or number")
    return safe_value


def main() -> None:
    args = parse_args()
    root = resolved(args.root)
    data_dir = resolved(args.data_dir or root / "dataset" / "train_label")
    images_dir = data_dir
    labels_dir = data_dir
    prepared_dir = resolved(
        args.prepared_dir or root / "dataset" / "halfscale_1224x960"
    )
    # These are deliberately not configurable independently: permanent results
    # must remain under the requested ~/Ruobing models/reports hierarchy.
    models_dir = resolved(root / "models")
    reports_dir = resolved(root / "reports")

    train_stems, validation_stems = split_stems()
    print_fixed_parameters()
    print(f"Python executable: {sys.executable}")
    print(f"Image/mask dataset: {data_dir}")

    versions = validate_python_packages()
    if args.check_only:
        source_summary = inspect_source_pairs(images_dir, labels_dir)
        print("\nCHECK PASSED: packages and source image/mask pairs are valid.")
        print(json.dumps(json_ready(source_summary), indent=2, ensure_ascii=False))
        return

    run_id = make_run_id(args.run_id)
    report_dir = reports_dir / f"{EXPERIMENT_NAME}_{run_id}"
    model_path_expected = models_dir / MODEL_NAME
    if report_dir.exists():
        raise FileExistsError(
            f"Report directory already exists and will not be overwritten: {report_dir}"
        )
    root.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=False, exist_ok=False)
    config_path = report_dir / "run_config.json"
    log_path = report_dir / "training.log"
    started_at = datetime.now().astimezone()
    start_seconds = time.perf_counter()
    current_stage = "initialization"
    config: dict[str, Any] = {
        "schema_version": 1,
        "status": "starting",
        "stage": current_stage,
        "experiment_name": EXPERIMENT_NAME,
        "model": {
            "name": MODEL_NAME,
            "pretrained_model": PRETRAINED_MODEL,
            "path": None,
        },
        "parameters": fixed_parameters(),
        "paths": {
            "root": root,
            "data_dir": data_dir,
            "prepared_dir": prepared_dir,
            "models_dir": models_dir,
            "reports_dir": reports_dir,
            "report_dir": report_dir,
        },
        "runtime": {
            "started_at": started_at,
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "package_versions": versions,
            "slurm": slurm_environment(),
        },
        "artifacts": {
            "config": config_path,
            "training_log": log_path,
            "model": None,
            "split_assignment_csv": report_dir / "split_assignment.csv",
            "split_assignment_json": report_dir / "split_assignment.json",
            "halfscale_corrections": report_dir / "halfscale_corrections.json",
            "dataset_images": report_dir / "dataset_images.csv",
            "dataset_instances": report_dir / "dataset_instances.csv",
            "losses": report_dir / "losses.csv",
            "training_history": report_dir / "training_history.json",
            "full_image_metrics": (
                report_dir / "full_image_evaluation" / "full_image_metrics.json"
            ),
            "final_report": report_dir / "final_report.json",
            "manifest": report_dir / "artifact_manifest.json",
        },
        "error": None,
    }
    save_json(config_path, config)

    with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        with redirect_stdout(Tee(sys.stdout, log_handle)), redirect_stderr(
            Tee(sys.stderr, log_handle)
        ):
            try:
                install_signal_handlers()
                print(f"Training started: {started_at.isoformat(timespec='seconds')}")
                print(f"SLURM job ID: {os.environ.get('SLURM_JOB_ID', 'not set')}")
                print(f"Permanent model path: {model_path_expected}")
                print(f"Permanent report path: {report_dir}")

                current_stage = "output_preflight"
                config["stage"] = current_stage
                save_json(config_path, config)
                if model_path_expected.exists():
                    raise FileExistsError(
                        "Model already exists and will not be overwritten: "
                        f"{model_path_expected}. Archive or rename it before "
                        "submitting a new training run."
                    )

                current_stage = "environment_validation"
                device, cuda_details = validate_cuda_a100()
                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                torch.cuda.manual_seed_all(SEED)
                environment = {
                    "hostname": socket.gethostname(),
                    "platform": platform.platform(),
                    "python_executable": sys.executable,
                    "command": sys.argv,
                    "package_versions": versions,
                    "cuda": cuda_details,
                    "slurm": slurm_environment(),
                    "nvidia_smi": nvidia_smi_output(),
                }
                config["runtime"].update(environment)
                config["stage"] = current_stage
                save_json(report_dir / "environment.json", environment)
                save_json(config_path, config)
                print(f"CUDA device: {cuda_details['name']}")
                print(f"CUDA runtime: {cuda_details['cuda_runtime']}")
                print(f"nvidia-smi: {environment['nvidia_smi']}")

                base_model_cache = Path.home() / ".cellpose" / "models" / PRETRAINED_MODEL
                if not base_model_cache.is_file():
                    print(
                        "WARNING: pretrained weights are not currently visible at "
                        f"{base_model_cache}; Cellpose will try to obtain them during "
                        "model initialization."
                    )

                current_stage = "source_validation"
                config["stage"] = current_stage
                save_json(config_path, config)
                source_summary = inspect_source_pairs(images_dir, labels_dir)
                save_json(report_dir / "source_dataset.json", source_summary)

                split_rows = [
                    {
                        "stem": stem,
                        "image": str(images_dir / f"{stem}.png"),
                        "mask": str(labels_dir / f"{stem}_masks.tif"),
                        "split": "train" if stem in train_stems else "validation",
                    }
                    for stem in ALL_STEMS
                ]
                write_csv(
                    report_dir / "split_assignment.csv",
                    split_rows,
                    ("stem", "image", "mask", "split"),
                )
                save_json(
                    report_dir / "split_assignment.json",
                    {
                        "unit": "whole image",
                        "method": "random.Random(seed).shuffle",
                        "seed": SEED,
                        "train_fraction": TRAIN_FRACTION,
                        "validation_fraction": VALIDATION_FRACTION,
                        "train_stems": train_stems,
                        "validation_stems": validation_stems,
                        "assignments": split_rows,
                    },
                )

                current_stage = "halfscale_preparation"
                config["stage"] = current_stage
                save_json(config_path, config)
                prepared, halfscale_corrections = prepare_halfscale_dataset(
                    images_dir,
                    labels_dir,
                    prepared_dir,
                    train_stems,
                    validation_stems,
                )
                save_json(
                    report_dir / "halfscale_corrections.json",
                    {
                        "policy": {
                            "connectivity": 8,
                            "maximum_automatically_removed_secondary_area_px": (
                                MAX_HALFSCALE_FRAGMENT_AREA
                            ),
                            "larger_disconnected_components": "hard error",
                        },
                        "correction_count": len(halfscale_corrections),
                        "corrections": halfscale_corrections,
                    },
                )
                config["paths"]["prepared_splits"] = prepared

                current_stage = "prepared_dataset_validation"
                config["stage"] = current_stage
                save_json(config_path, config)
                (
                    train_images,
                    train_labels,
                    train_files,
                    validation_images,
                    validation_labels,
                    validation_files,
                    image_rows,
                    instance_rows,
                ) = collect_dataset_information(
                    prepared,
                    report_dir,
                    train_stems,
                    validation_stems,
                )
                config["inputs"] = {
                    "train_files": train_files,
                    "validation_files": validation_files,
                }
                dataset_summary = summarize_dataset(image_rows, instance_rows)
                config["dataset_summary"] = dataset_summary
                save_json(config_path, config)

                current_stage = "training"
                config["status"] = "training"
                config["stage"] = current_stage
                config["training_started_at"] = datetime.now().astimezone()
                save_json(config_path, config)
                print("\nInitializing cpsam_v2 on CUDA...")
                io.logger_setup()
                try:
                    model = models.CellposeModel(
                        gpu=True,
                        device=device,
                        pretrained_model=PRETRAINED_MODEL,
                        use_bfloat16=USE_BFLOAT16,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "Failed to initialize cpsam_v2. If compute nodes cannot access "
                        "the internet, pre-cache ~/.cellpose/models/cpsam_v2 from the "
                        "login node before submitting."
                    ) from exc

                print(
                    f"Training with epochs={EPOCHS}, samples/epoch={SAMPLES_PER_EPOCH}, "
                    f"batch={BATCH_SIZE}, tile={TILE_SIZE}, lr={LEARNING_RATE}, "
                    f"weight_decay={WEIGHT_DECAY}"
                )
                model_path_raw, train_losses, validation_losses = train.train_seg(
                    model.net,
                    train_data=train_images,
                    train_labels=train_labels,
                    train_files=train_files,
                    test_data=validation_images,
                    test_labels=validation_labels,
                    test_files=validation_files,
                    batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE,
                    n_epochs=EPOCHS,
                    weight_decay=WEIGHT_DECAY,
                    save_path=str(root),
                    save_every=EPOCHS,
                    nimg_per_epoch=SAMPLES_PER_EPOCH,
                    bsize=TILE_SIZE,
                    min_train_masks=MIN_TRAIN_MASKS,
                    model_name=MODEL_NAME,
                )
                model_path = resolved(Path(model_path_raw))
                config["model"]["path"] = model_path
                config["artifacts"]["model"] = model_path
                config["training_finished_at"] = datetime.now().astimezone()
                save_json(config_path, config)
                if not model_path.is_file():
                    raise FileNotFoundError(
                        f"Cellpose returned a model path that does not exist: {model_path}"
                    )
                if model_path != model_path_expected:
                    raise RuntimeError(
                        f"Unexpected model destination: expected {model_path_expected}, "
                        f"got {model_path}"
                    )
                print(f"Model saved permanently to: {model_path}")

                current_stage = "history_and_validation"
                config["status"] = "reporting"
                config["stage"] = current_stage
                losses_path, history_path, loss_rows = save_losses(
                    report_dir,
                    np.asarray(train_losses),
                    None if validation_losses is None else np.asarray(validation_losses),
                )
                config["artifacts"]["losses"] = losses_path
                config["artifacts"]["training_history"] = history_path
                loss_summary = summarize_losses(loss_rows)
                config["loss_summary"] = loss_summary
                save_json(config_path, config)

                # Match the existing workflow: release the training model and reload
                # the saved artifact for full-image evaluation.
                del model
                torch.cuda.empty_cache()
                evaluation_rows, evaluation_payload = evaluate_full_images(
                    model_path,
                    device,
                    prepared,
                    report_dir,
                    train_stems,
                    validation_stems,
                )
                plot_paths = create_plots(
                    report_dir,
                    loss_rows,
                    image_rows,
                    instance_rows,
                    dataset_summary,
                    loss_summary,
                    evaluation_rows,
                )

                current_stage = "finalization"
                finished_at = datetime.now().astimezone()
                elapsed_seconds = time.perf_counter() - start_seconds
                final_report = {
                    "schema_version": 1,
                    "status": "completed",
                    "experiment_name": EXPERIMENT_NAME,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "elapsed_seconds": elapsed_seconds,
                    "model": config["model"],
                    "parameters": fixed_parameters(),
                    "dataset_summary": dataset_summary,
                    "loss_summary": loss_summary,
                    "full_image_evaluation": evaluation_payload,
                    "plot_paths": plot_paths,
                    "environment_file": report_dir / "environment.json",
                    "training_log": log_path,
                }
                final_report_path = save_json(
                    report_dir / "final_report.json", final_report
                )
                config["status"] = "completed"
                config["stage"] = current_stage
                config["finished_at"] = finished_at
                config["elapsed_seconds"] = elapsed_seconds
                config["plot_paths"] = plot_paths
                config["artifacts"]["final_report"] = final_report_path
                save_json(config_path, config)
                manifest_path = build_manifest(report_dir, model_path)
                save_json(
                    report_dir / "SUCCESS.json",
                    {
                        "status": "completed",
                        "finished_at": finished_at,
                        "model": model_path,
                        "report": final_report_path,
                        "manifest": manifest_path,
                    },
                )
                print("\nTRAINING AND REPORT GENERATION COMPLETED")
                print(f"Model: {model_path}")
                print(f"Report directory: {report_dir}")
                print(f"Final report: {final_report_path}")
                print(f"Artifact manifest: {manifest_path}")
            except BaseException as exc:
                finished_at = datetime.now().astimezone()
                error_payload = {
                    "status": "failed",
                    "stage": current_stage,
                    "finished_at": finished_at,
                    "elapsed_seconds": time.perf_counter() - start_seconds,
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "repr": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                traceback.print_exc()
                config["status"] = "failed"
                config["stage"] = current_stage
                config["finished_at"] = finished_at
                config["elapsed_seconds"] = error_payload["elapsed_seconds"]
                config["error"] = error_payload
                save_json(config_path, config)
                save_json(report_dir / "FAILURE.json", error_payload)
                print(f"\nFAILED during stage: {current_stage}", file=sys.stderr)
                print(f"Failure details: {report_dir / 'FAILURE.json'}", file=sys.stderr)
                print(f"Permanent combined log: {log_path}", file=sys.stderr)
                raise
            finally:
                print(f"Permanent combined log: {log_path}")


if __name__ == "__main__":
    main()
