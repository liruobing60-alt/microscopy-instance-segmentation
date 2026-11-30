"""Run the half-scale Cellpose model and restore masks to the original size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cellpose import io, models
from PIL import Image

from predict_cellpose import (
    CELLPOSE_ROOT,
    PREDICT_DIR,
    choose_device,
    find_images,
    labels_to_coco_annotations,
    make_overlay,
)


DEFAULT_INPUT = PREDICT_DIR / "image_for_predict"
DEFAULT_MODEL = CELLPOSE_ROOT / "models" / "flax_cellpose_2C_4C_halfscale"
DEFAULT_OUTPUT_DIR = PREDICT_DIR / "model_predict_results"
TARGET_SIZE = (1224, 960)
ORIGINAL_SIZE = (2448, 1920)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resize images to half scale, predict instance masks, and restore "
            "the masks to the original size."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=DEFAULT_INPUT,
        help="An image or a directory of images.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "xpu"),
        default="auto",
        help="auto prefers CUDA, then Intel XPU, then CPU.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--min-size", type=int, default=15)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument(
        "--diameter",
        type=float,
        default=None,
        help="Optional object diameter in pixels. Default keeps the training scale.",
    )
    parser.add_argument(
        "--label-name",
        default="flax",
        help="Category name used in the CVAT-compatible COCO annotations.",
    )
    parser.add_argument(
        "--min-polygon-area",
        type=float,
        default=0.0,
        help=(
            "Ignore contour fragments smaller than this area in the COCO export. "
            "Default preserves every predicted instance."
        ),
    )
    return parser.parse_args()


def resize_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if (width, height) != ORIGINAL_SIZE:
        raise ValueError(
            f"Expected image size {ORIGINAL_SIZE}, got {(width, height)}"
        )
    resized = Image.fromarray(image).resize(TARGET_SIZE, Image.Resampling.BOX)
    return np.asarray(resized)


def restore_labels(labels: np.ndarray) -> np.ndarray:
    label_dtype = np.uint16 if int(labels.max()) <= 65535 else np.uint32
    label_image = Image.fromarray(labels.astype(label_dtype))
    restored = label_image.resize(ORIGINAL_SIZE, Image.Resampling.NEAREST)
    restored_labels = np.asarray(restored, dtype=label_dtype)

    if int(restored_labels.max()) != int(labels.max()):
        raise ValueError("Instance labels changed while restoring the mask size.")
    return restored_labels


def save_review_and_json(
    image_path: Path,
    image: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    label_name: str,
    min_polygon_area: float,
) -> tuple[Path, Path, int]:
    """Save one review overlay and one CVAT-compatible COCO JSON per image."""

    preview_dir = output_dir / "previews"
    annotation_dir = output_dir / "annotations"
    preview_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    preview_path = preview_dir / f"{stem}_overlay.png"
    Image.fromarray(make_overlay(image, labels)).save(preview_path)

    height, width = labels.shape
    annotations, _ = labels_to_coco_annotations(
        labels,
        image_id=1,
        first_annotation_id=1,
        min_polygon_area=min_polygon_area,
    )
    coco_data: dict[str, object] = {
        "info": {"description": "Half-scale Cellpose instance segmentation"},
        "licenses": [],
        "images": [
            {
                "id": 1,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        ],
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": label_name, "supercategory": label_name}
        ],
    }
    json_path = annotation_dir / f"{stem}.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(coco_data, file, ensure_ascii=False, indent=2)

    return preview_path, json_path, len(annotations)


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if args.batch_size < 1 or args.min_size < 0 or args.min_polygon_area < 0:
        raise ValueError(
            "batch-size must be positive; min-size and min-polygon-area "
            "cannot be negative"
        )

    image_paths = find_images(args.input)
    device, device_name = choose_device(args.device)
    print(f"Device: {device_name} ({device.type})")
    print(f"Model: {model_path}")
    print(f"Images: {len(image_paths)}")
    print(f"Prediction size: {TARGET_SIZE}")
    print(f"Restored mask size: {ORIGINAL_SIZE}")

    model = models.CellposeModel(
        gpu=device.type == "cuda",
        device=device,
        pretrained_model=str(model_path),
        use_bfloat16=False,
    )

    output_dir = args.output_dir.resolve()

    for index, image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{len(image_paths)}] {image_path.name}")
        image = io.imread(str(image_path))
        resized_image = resize_image(image)
        halfscale_labels, _, _ = model.eval(
            resized_image,
            batch_size=args.batch_size,
            diameter=args.diameter,
            min_size=args.min_size,
            flow_threshold=args.flow_threshold,
            cellprob_threshold=args.cellprob_threshold,
        )
        halfscale_labels = np.asarray(halfscale_labels)
        labels = restore_labels(halfscale_labels)
        preview_path, json_path, annotation_count = save_review_and_json(
            image_path,
            image,
            labels,
            output_dir,
            args.label_name,
            args.min_polygon_area,
        )
        print(f"  instances: {int(labels.max())}")
        print(f"  annotations: {annotation_count}")
        print(f"  preview: {preview_path}")
        print(f"  CVAT JSON: {json_path}")

    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
