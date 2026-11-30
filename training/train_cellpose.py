"""Validate an instance-mask dataset and fine-tune Cellpose-SAM.

The script saves the trained model, experiment settings, terminal log, dataset
statistics, and raw losses. It does not generate plots or a training report.

Expected file naming:
    1C.jpg
    1C_masks.tif

Validate data:
    python train_cellpose.py

Start training:
    python train_cellpose.py --train
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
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
from cellpose import io, models, train
from PIL import Image
from scipy import ndimage


IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
CELLPOSE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = CELLPOSE_ROOT / "training" / "training_image_masks"
DEFAULT_MODELS_DIR = CELLPOSE_ROOT / "models"
# NEAREST half-scaling can leave a tiny island from a one-pixel-wide edge.
# Only sampling fragments at or below this limit may be removed automatically.
MAX_HALFSCALE_FRAGMENT_AREA = 4

# Column names used in the two dataset information CSV files.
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
)
DATASET_INSTANCE_FIELDS = ("split", "image", "label_id", "area_px")


def parse_args() -> argparse.Namespace:
    """Read paths and training settings from the command line."""

    parser = argparse.ArgumentParser(
        description="Validate masks and create raw Cellpose training artifacts."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing images and matching *_masks.tif files.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=None,
        help="Optional independent validation dataset with the same naming scheme.",
    )
    parser.add_argument(
        "--train-stems",
        nargs="+",
        default=None,
        help="Optional image stems to use from data-dir, for example 2C 4C.",
    )
    parser.add_argument(
        "--test-stems",
        nargs="+",
        default=None,
        help="Optional image stems to use from test-dir, for example 1C.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Start training after validation. Without this flag, only check data.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--samples-per-epoch", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument(
        "--resize-width",
        type=int,
        default=None,
        help="Optional training width. Use together with --resize-height.",
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=None,
        help="Optional training height. Use together with --resize-width.",
    )
    parser.add_argument(
        "--crop-bottom",
        type=int,
        default=0,
        help="Optional number of pixels removed from the bottom during training.",
    )
    parser.add_argument("--model-name", default="flax_cellpose")
    parser.add_argument("--pretrained-model", default="cpsam_v2")
    parser.add_argument(
        "--model-root",
        type=Path,
        default=CELLPOSE_ROOT,
        help=(
            "Root passed to Cellpose for model saving. Cellpose creates its "
            "models subfolder here."
        ),
    )
    parser.add_argument(
        "--output-dir",
        "--report-dir",
        dest="output_dir",
        type=Path,
        default=None,
        help=(
            "Folder for raw experiment artifacts. --report-dir is retained as "
            "a compatibility alias."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "xpu"),
        default="auto",
        help="Training device. 'auto' prefers CUDA, then Intel XPU, then CPU.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def package_version(package_name: str) -> str | None:
    """Return an installed package version, or None when it is unavailable."""

    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def json_ready(value: Any) -> Any:
    """Convert paths, NumPy values, and dates into JSON-compatible values."""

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
    return value


def save_json(output_path: Path, payload: dict[str, Any]) -> Path:
    """Save a dictionary as a readable UTF-8 JSON file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return output_path


def write_csv_rows(
    output_path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]
) -> Path:
    """Write a list of dictionaries to a CSV file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output_path


def save_raw_losses(
    output_path: Path,
    train_losses: np.ndarray,
    test_losses: np.ndarray | None,
) -> Path:
    """Write every loss returned by Cellpose without replacing 0 or NaN."""

    train_values = np.asarray(train_losses).reshape(-1)
    test_values = (
        None if test_losses is None else np.asarray(test_losses).reshape(-1)
    )
    row_count = max(
        len(train_values),
        len(test_values) if test_values is not None else 0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("epoch", "train_loss", "test_loss"))
        for index in range(row_count):
            train_loss: float | str = ""
            test_loss: float | str = ""
            if index < len(train_values):
                train_loss = float(train_values[index])
            if test_values is not None and index < len(test_values):
                test_loss = float(test_values[index])
            writer.writerow((index + 1, train_loss, test_loss))
    return output_path


def matching_image(mask_path: Path) -> Path:
    """Find the one image that belongs to a *_masks.tif file."""

    stem = mask_path.name.removesuffix("_masks" + mask_path.suffix)
    matches = [
        mask_path.with_name(stem + extension)
        for extension in IMAGE_EXTENSIONS
        if mask_path.with_name(stem + extension).is_file()
    ]
    if len(matches) != 1:
        names = ", ".join(path.name for path in matches) or "none"
        raise ValueError(
            f"{mask_path.name}: expected exactly one matching image, found {names}"
        )
    return matches[0]


def disconnected_labels(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return instance IDs that occupy more than one 8-connected component."""

    disconnected: list[tuple[int, int]] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for label_id in np.unique(mask):
        if label_id == 0:
            continue
        component_count = ndimage.label(mask == label_id, structure=structure)[1]
        if component_count != 1:
            disconnected.append((int(label_id), int(component_count)))
    return disconnected


def remove_tiny_resize_fragments(mask: np.ndarray, mask_path: Path) -> np.ndarray:
    """Remove only negligible islands introduced by nearest-neighbor resizing."""

    cleaned = mask.copy()
    structure = np.ones((3, 3), dtype=np.uint8)
    for label_id in np.unique(cleaned):
        if label_id == 0:
            continue
        components, component_count = ndimage.label(
            cleaned == label_id, structure=structure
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
                    f"{mask_path.name}: label {int(label_id)} became disconnected "
                    f"after resizing, with component areas "
                    f"{component_areas.astype(int).tolist()}. Only secondary "
                    f"fragments <= {MAX_HALFSCALE_FRAGMENT_AREA} pixels can be "
                    "removed automatically."
                )
            cleaned[components == component_id] = 0
            print(
                "WARNING: removed resize sampling fragment: "
                f"mask={mask_path.name}, label={int(label_id)}, area={area} px"
            )
    return cleaned


def load_and_validate(
    data_dir: Path,
    make_preview: bool,
    crop_bottom: int,
    resize_to: tuple[int, int] | None = None,
    preview_dir: Path | None = None,
    include_stems: list[str] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Load a dataset and stop early when an image or mask is invalid."""

    data_dir = data_dir.resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {data_dir}")

    mask_paths = sorted(data_dir.glob("*_masks.tif"))
    if not mask_paths:
        raise FileNotFoundError(f"No *_masks.tif files found in {data_dir}")
    if include_stems is not None:
        requested = {stem.lower() for stem in include_stems}
        available = {
            path.name.removesuffix("_masks" + path.suffix).lower(): path
            for path in mask_paths
        }
        missing = sorted(requested - available.keys())
        if missing:
            raise FileNotFoundError(
                f"Requested mask stem(s) not found in {data_dir}: "
                f"{', '.join(missing)}"
            )
        mask_paths = [available[stem] for stem in sorted(requested)]

    images: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    image_paths: list[str] = []

    print(f"\nChecking dataset: {data_dir}")
    for mask_path in mask_paths:
        image_path = matching_image(mask_path)
        image = io.imread(str(image_path))
        mask = tifffile.imread(mask_path)

        # A mask is a 2-D integer image. Zero is the background and every
        # positive integer represents one object instance.
        if mask.ndim != 2:
            raise ValueError(f"{mask_path.name}: mask must be 2-D, got {mask.shape}")
        if not np.issubdtype(mask.dtype, np.integer):
            raise TypeError(f"{mask_path.name}: mask must use an integer dtype")
        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"{image_path.name} has shape {image.shape[:2]}, "
                f"but {mask_path.name} has shape {mask.shape}"
            )
        if int(mask.min()) < 0:
            raise ValueError(f"{mask_path.name}: negative labels are not allowed")

        if crop_bottom:
            if crop_bottom >= mask.shape[0]:
                raise ValueError("crop-bottom must be smaller than the image height")
            image = image[:-crop_bottom]
            mask = mask[:-crop_bottom]

        if resize_to is not None and (image.shape[1], image.shape[0]) != resize_to:
            source_disconnected = disconnected_labels(mask)
            if source_disconnected:
                raise ValueError(
                    f"{mask_path.name}: source labels have disconnected regions: "
                    f"{source_disconnected}"
                )
            image = np.asarray(
                Image.fromarray(image).resize(resize_to, Image.Resampling.BOX)
            )
            mask_dtype = mask.dtype
            mask = np.asarray(
                Image.fromarray(mask).resize(resize_to, Image.Resampling.NEAREST),
                dtype=mask_dtype,
            )
            mask = remove_tiny_resize_fragments(mask, mask_path)

        # Instance IDs must be 1, 2, 3, ... without missing numbers.
        ids, counts = np.unique(mask, return_counts=True)
        foreground_ids = ids[ids != 0]
        expected_ids = np.arange(1, len(foreground_ids) + 1)
        if not np.array_equal(foreground_ids, expected_ids):
            raise ValueError(
                f"{mask_path.name}: instance IDs must be consecutive from 1"
            )
        if len(foreground_ids) < 5:
            raise ValueError(
                f"{mask_path.name}: only {len(foreground_ids)} instances; "
                "Cellpose's default minimum is 5"
            )

        # One instance ID must not be split into separate regions.
        disconnected = disconnected_labels(mask)
        if disconnected:
            raise ValueError(
                f"{mask_path.name}: labels with disconnected regions: {disconnected}"
            )

        foreground_counts = counts[ids != 0]
        print(
            f"  {image_path.name} + {mask_path.name}: "
            f"shape={mask.shape}, instances={len(foreground_ids)}, "
            f"area px min/median/max="
            f"{foreground_counts.min()}/{np.median(foreground_counts):.0f}/"
            f"{foreground_counts.max()}"
        )

        # The red boundary preview makes label alignment easy to inspect.
        if make_preview:
            destination = preview_dir or data_dir
            destination.mkdir(parents=True, exist_ok=True)
            preview_path = destination / f"{image_path.stem}_mask_overlay.jpg"
            save_overlay(image, mask, preview_path)
            print(f"  Overlay: {preview_path}")

        images.append(image)
        labels.append(mask)
        image_paths.append(str(image_path))

    return images, labels, image_paths


def collect_dataset_rows(
    split: str,
    images: list[np.ndarray],
    labels: list[np.ndarray],
    image_files: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect one summary row per image and one row per object instance."""

    image_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []

    for image_file, image, label_image in zip(image_files, images, labels):
        image_float = image.astype(np.float32, copy=False)
        ids, counts = np.unique(label_image, return_counts=True)
        foreground_ids = ids[ids != 0]
        foreground_counts = counts[ids != 0].astype(np.int64)
        foreground_px = int(foreground_counts.sum())
        instance_count = int(len(foreground_counts))

        image_rows.append(
            {
                "split": split,
                "image": Path(image_file).name,
                "height": int(label_image.shape[0]),
                "width": int(label_image.shape[1]),
                "channels": 1 if image.ndim == 2 else int(image.shape[2]),
                "dtype": str(image.dtype),
                "mean_intensity": float(np.mean(image_float)),
                "std_intensity": float(np.std(image_float)),
                "instance_count": instance_count,
                "foreground_px": foreground_px,
                "foreground_fraction": float(foreground_px / label_image.size),
                "area_px_min": int(foreground_counts.min()),
                "area_px_median": float(np.median(foreground_counts)),
                "area_px_mean": float(np.mean(foreground_counts)),
                "area_px_max": int(foreground_counts.max()),
            }
        )
        for label_id, area_px in zip(foreground_ids, foreground_counts):
            instance_rows.append(
                {
                    "split": split,
                    "image": Path(image_file).name,
                    "label_id": int(label_id),
                    "area_px": int(area_px),
                }
            )

    return image_rows, instance_rows


def save_dataset_information(
    output_dir: Path,
    image_rows: list[dict[str, Any]],
    instance_rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Save image-level and instance-level dataset statistics."""

    images_path = write_csv_rows(
        output_dir / "dataset_images.csv", image_rows, DATASET_IMAGE_FIELDS
    )
    instances_path = write_csv_rows(
        output_dir / "dataset_instances.csv",
        instance_rows,
        DATASET_INSTANCE_FIELDS,
    )
    return images_path, instances_path


def save_overlay(image: np.ndarray, mask: np.ndarray, output_path: Path) -> None:
    """Draw mask boundaries in red and save a quick visual check."""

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
    Image.fromarray(overlay).save(output_path, quality=92)


def choose_device(requested: str) -> tuple[torch.device, str]:
    """Select CUDA, Intel XPU, or CPU according to the requested mode."""

    cuda_available = torch.cuda.is_available()
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if requested == "cuda" and not cuda_available:
        raise RuntimeError(
            "CUDA was requested, but this PyTorch environment cannot access CUDA."
        )
    if requested == "xpu" and not xpu_available:
        raise RuntimeError(
            "XPU was requested, but this PyTorch environment cannot access Intel XPU."
        )

    if requested == "cuda" or (requested == "auto" and cuda_available):
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if requested == "xpu" or (requested == "auto" and xpu_available):
        return torch.device("xpu"), torch.xpu.get_device_name(0)
    return torch.device("cpu"), "CPU"


class Tee:
    """Write the same training message to the terminal and a log file."""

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


def initial_config(
    args: argparse.Namespace,
    data_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Create the experiment record before validation or training starts."""

    config_path = output_dir / "config.json"
    return {
        "schema_version": 1,
        "status": "starting",
        "started_at": datetime.now().astimezone(),
        "arguments": {
            key: json_ready(value) for key, value in vars(args).items()
        },
        "model": {
            "name": args.model_name,
            "pretrained_model": args.pretrained_model,
            "path": None,
        },
        "inputs": {
            "data_dir": data_dir,
            "test_dir": args.test_dir.resolve() if args.test_dir else None,
            "train_files": [],
            "test_files": [],
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "device": None,
            "package_versions": {
                "cellpose": package_version("cellpose"),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "scipy": package_version("scipy"),
                "tifffile": package_version("tifffile"),
                "pillow": package_version("pillow"),
            },
        },
        "artifacts": {
            "config": config_path,
            "dataset_images": output_dir / "dataset_images.csv",
            "dataset_instances": output_dir / "dataset_instances.csv",
            "losses": output_dir / "losses.csv",
            "training_log": output_dir / "training.log",
            "model": None,
        },
        "error": None,
    }


def run_experiment(
    args: argparse.Namespace,
    config: dict[str, Any],
    config_path: Path,
    output_dir: Path,
    start_seconds: float,
) -> None:
    """Validate data, optionally train Cellpose, and save raw artifacts."""

    if args.epochs < 1 or args.samples_per_epoch < 1 or args.batch_size < 1:
        raise ValueError("epochs, samples-per-epoch and batch-size must be positive")

    resize_values = (args.resize_width, args.resize_height)
    if (args.resize_width is None) != (args.resize_height is None):
        raise ValueError("resize-width and resize-height must be provided together")
    if any(value is not None and value < 1 for value in resize_values):
        raise ValueError("resize-width and resize-height must be positive")
    resize_to = (
        (args.resize_width, args.resize_height)
        if args.resize_width is not None and args.resize_height is not None
        else None
    )

    # Use a fixed seed so repeated runs are easier to compare.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(args.seed)

    # Record the selected hardware before any expensive work starts.
    device, device_name = choose_device(args.device)
    config["runtime"]["device"] = {"type": device.type, "name": device_name}
    save_json(config_path, config)

    print(f"Experiment folder: {output_dir}")
    print(f"Selected device: {device_name} ({device.type})")

    # Load and validate the training set and the optional validation set.
    train_images, train_labels, train_files = load_and_validate(
        Path(config["inputs"]["data_dir"]),
        make_preview=True,
        crop_bottom=args.crop_bottom,
        resize_to=resize_to,
        preview_dir=output_dir / "ground_truth_overlays" / "train",
        include_stems=args.train_stems,
    )
    test_images = test_labels = None
    test_files: list[str] = []
    if args.test_dir is not None:
        test_images, test_labels, test_files = load_and_validate(
            args.test_dir,
            make_preview=True,
            crop_bottom=args.crop_bottom,
            resize_to=resize_to,
            preview_dir=output_dir / "ground_truth_overlays" / "validation",
            include_stems=args.test_stems,
        )

    # Save simple dataset statistics for later checks and comparisons.
    image_rows, instance_rows = collect_dataset_rows(
        "train", train_images, train_labels, train_files
    )
    if test_images is not None and test_labels is not None:
        test_image_rows, test_instance_rows = collect_dataset_rows(
            "test", test_images, test_labels, test_files
        )
        image_rows.extend(test_image_rows)
        instance_rows.extend(test_instance_rows)

    images_path, instances_path = save_dataset_information(
        output_dir, image_rows, instance_rows
    )
    config["inputs"]["train_files"] = train_files
    config["inputs"]["test_files"] = test_files
    config["artifacts"]["dataset_images"] = images_path
    config["artifacts"]["dataset_instances"] = instances_path
    config["status"] = "validated"
    save_json(config_path, config)
    print(f"Dataset images: {images_path}")
    print(f"Dataset instances: {instances_path}")

    # Without --train, this script works as a dataset checker only.
    if not args.train:
        config["finished_at"] = datetime.now().astimezone()
        config["elapsed_seconds"] = time.perf_counter() - start_seconds
        save_json(config_path, config)
        print("\nData check passed. Add --train to start fine-tuning.")
        return

    if device.type == "cpu":
        print("\nWARNING: no supported accelerator is available; CPU training is slow.")
    if len(train_images) == 1:
        print(
            "WARNING: only one annotated image is available. This can fine-tune "
            "the model, but cannot demonstrate generalization."
        )

    print(
        f"\nTraining: epochs={args.epochs}, samples/epoch={args.samples_per_epoch}, "
        f"batch={args.batch_size}, tile={args.tile_size}"
    )
    config["status"] = "training"
    config["training_started_at"] = datetime.now().astimezone()
    save_json(config_path, config)

    # Load the pretrained Cellpose-SAM network and fine-tune it.
    io.logger_setup()
    model = models.CellposeModel(
        gpu=device.type == "cuda",
        device=device,
        pretrained_model=args.pretrained_model,
        use_bfloat16=False,
    )
    model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=train_images,
        train_labels=train_labels,
        # Cellpose only needs file paths to cache derived *_flows.tif files.
        # Keep the paths out of the training call so flows are computed in
        # memory without adding generated files to the dataset directories.
        train_files=None,
        test_data=test_images,
        test_labels=test_labels,
        test_files=None,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        n_epochs=args.epochs,
        weight_decay=args.weight_decay,
        save_path=str(args.model_root.resolve()),
        save_every=max(1, args.epochs),
        nimg_per_epoch=args.samples_per_epoch,
        bsize=args.tile_size,
        min_train_masks=5,
        model_name=args.model_name,
    )

    # Keep the original loss values and final model path in the run record.
    losses_path = save_raw_losses(
        output_dir / "losses.csv", train_losses, test_losses
    )
    finished_at = datetime.now().astimezone()
    config["status"] = "completed"
    config["finished_at"] = finished_at
    config["elapsed_seconds"] = time.perf_counter() - start_seconds
    config["model"]["path"] = model_path
    config["artifacts"]["model"] = model_path
    config["artifacts"]["losses"] = losses_path
    config["loss_counts"] = {
        "train": int(len(train_losses)),
        "test": int(len(test_losses)) if test_losses is not None else 0,
    }
    save_json(config_path, config)

    print(f"\nModel saved to: {model_path}")
    print(f"Raw losses saved to: {losses_path}")
    print(f"Config saved to: {config_path}")


def main() -> None:
    """Create the run folder, capture logs, and report failures in config.json."""

    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else DEFAULT_MODELS_DIR / f"{args.model_name}_training_report"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config.json"
    log_path = output_dir / "training.log"
    config = initial_config(args, data_dir, output_dir)
    save_json(config_path, config)
    start_seconds = time.perf_counter()

    # Everything printed during the run is also written to training.log.
    with log_path.open("w", encoding="utf-8") as log_handle:
        with redirect_stdout(Tee(sys.stdout, log_handle)), redirect_stderr(
            Tee(sys.stderr, log_handle)
        ):
            try:
                run_experiment(
                    args, config, config_path, output_dir, start_seconds
                )
            except Exception as exc:
                # Store the full error so a failed run can be diagnosed later.
                traceback.print_exc()
                config["status"] = "failed"
                config["finished_at"] = datetime.now().astimezone()
                config["elapsed_seconds"] = time.perf_counter() - start_seconds
                config["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "repr": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                save_json(config_path, config)
                print(f"Failure details saved to: {config_path}")
                raise
            finally:
                print(f"Terminal log saved to: {log_path}")


if __name__ == "__main__":
    main()
