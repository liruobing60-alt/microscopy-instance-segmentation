"""Run a fine-tuned Cellpose model on one image or a directory of images."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
from cellpose import io, models
from PIL import Image


IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
CELLPOSE_ROOT = Path(__file__).resolve().parent.parent
PREDICT_DIR = CELLPOSE_ROOT / "predict"
PROJECT_DIR = CELLPOSE_ROOT  # Backward-compatible name used by the half-scale script.
DEFAULT_INPUT = PREDICT_DIR / "image_for_predict"
DEFAULT_MODEL = CELLPOSE_ROOT / "models" / "flax_cellpose_2C_4C_halfscale"
DEFAULT_OUTPUT_DIR = PREDICT_DIR / "model_predict_results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict instance masks with the fine-tuned Cellpose model."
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


def choose_device(requested: str) -> tuple[torch.device, str]:
    cuda_available = torch.cuda.is_available()
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()

    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is unavailable.")
    if requested == "xpu" and not xpu_available:
        raise RuntimeError("Intel XPU was requested but is unavailable.")

    if requested == "cuda" or (requested == "auto" and cuda_available):
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if requested == "xpu" or (requested == "auto" and xpu_available):
        return torch.device("xpu"), torch.xpu.get_device_name(0)
    return torch.device("cpu"), "CPU"


def find_images(input_path: Path) -> list[Path]:
    input_path = input_path.resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image type: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    images = []
    for path in sorted(input_path.iterdir()):
        name = path.stem.lower()
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and not name.endswith(("_masks", "_flows", "_labels", "_overlay"))
        ):
            images.append(path)
    if not images:
        raise FileNotFoundError(f"No supported images found in {input_path}")
    return images


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        rgb = np.repeat(image[..., None], 3, axis=-1)
    else:
        rgb = image[..., :3]
    if rgb.dtype == np.uint8:
        return rgb.copy()

    rgb_float = rgb.astype(np.float32)
    low, high = np.percentile(rgb_float, (1, 99))
    scaled = (rgb_float - low) * 255 / max(high - low, 1e-6)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def make_boundary(labels: np.ndarray) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    vertical = labels[1:, :] != labels[:-1, :]
    horizontal = labels[:, 1:] != labels[:, :-1]
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    return boundary & (labels != 0)


def make_color_mask(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    colors = rng.integers(
        60, 255, size=(int(labels.max()) + 1, 3), dtype=np.uint8
    )
    colors[0] = 0
    return colors[labels]


def make_overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rgb = to_rgb_uint8(image)
    color_mask = make_color_mask(labels)
    overlay = cv2.addWeighted(rgb, 0.65, color_mask, 0.35, 0)

    for label_id in range(1, int(labels.max()) + 1):
        instance_mask = (labels == label_id).astype(np.uint8)
        contours, _ = cv2.findContours(
            instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)

    return overlay


def save_outputs(
    image_path: Path, image: np.ndarray, labels: np.ndarray, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem

    label_dir = output_dir / "labels"
    preview_dir = output_dir / "previews"
    label_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    label_dtype = np.uint16 if int(labels.max()) <= 65535 else np.uint32
    label_image = labels.astype(label_dtype)
    tifffile.imwrite(label_dir / f"{stem}.tif", label_image)

    if label_dtype != np.uint32:
        Image.fromarray(label_image).save(label_dir / f"{stem}.png")

    color_mask = make_color_mask(labels)
    Image.fromarray(color_mask).save(preview_dir / f"{stem}_instances.png")

    overlay = make_overlay(image, labels)
    Image.fromarray(overlay).save(preview_dir / f"{stem}_overlay.png")
    Image.fromarray(overlay).save(preview_dir / f"{stem}_overlay.jpg", quality=92)


def labels_to_coco_annotations(
    labels: np.ndarray,
    image_id: int,
    first_annotation_id: int,
    min_polygon_area: float,
) -> tuple[list[dict[str, object]], int]:
    annotations: list[dict[str, object]] = []
    annotation_id = first_annotation_id

    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue

        binary = (labels == instance_id).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        polygons: list[list[float]] = []
        kept_contours: list[np.ndarray] = []

        for contour in contours:
            if cv2.contourArea(contour) < min_polygon_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, 0.001 * perimeter, True)
            polygon = simplified.reshape(-1, 2)
            if len(polygon) < 3:
                continue
            polygons.append(polygon.astype(float).reshape(-1).tolist())
            kept_contours.append(contour)

        if not polygons:
            continue

        all_points = np.concatenate(kept_contours, axis=0)
        x, y, width, height = cv2.boundingRect(all_points)
        annotations.append(
            {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": polygons,
                "area": int(binary.sum()),
                "bbox": [float(x), float(y), float(width), float(height)],
                "iscrowd": 0,
            }
        )
        annotation_id += 1

    return annotations, annotation_id


def save_cvat_coco_package(
    coco_data: dict[str, object], image_paths: list[Path], output_dir: Path
) -> tuple[Path, Path]:
    cvat_dir = output_dir / "cvat"
    image_dir = cvat_dir / "images" / "default"
    annotation_dir = cvat_dir / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        shutil.copy2(image_path, image_dir / image_path.name)

    json_path = annotation_dir / "instances_default.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(coco_data, file, ensure_ascii=False, indent=2)

    zip_path = cvat_dir / "cvat_coco_instances.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, "annotations/instances_default.json")
        for image_path in image_paths:
            copied_image = image_dir / image_path.name
            archive.write(copied_image, f"images/default/{image_path.name}")

    return json_path, zip_path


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

    model = models.CellposeModel(
        gpu=device.type == "cuda",
        device=device,
        pretrained_model=str(model_path),
        use_bfloat16=False,
    )

    coco_data: dict[str, object] = {
        "info": {"description": "Cellpose instance segmentation for CVAT"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": args.label_name, "supercategory": args.label_name}
        ],
    }
    annotation_id = 1
    output_dir = args.output_dir.resolve()

    for index, image_path in enumerate(image_paths, start=1):
        print(f"[{index}/{len(image_paths)}] {image_path.name}")
        image = io.imread(str(image_path))
        labels, _, _ = model.eval(
            image,
            batch_size=args.batch_size,
            diameter=args.diameter,
            min_size=args.min_size,
            flow_threshold=args.flow_threshold,
            cellprob_threshold=args.cellprob_threshold,
        )
        labels = np.asarray(labels)
        save_outputs(image_path, image, labels, output_dir)

        height, width = labels.shape
        coco_data["images"].append(
            {
                "id": index,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )
        annotations, annotation_id = labels_to_coco_annotations(
            labels,
            image_id=index,
            first_annotation_id=annotation_id,
            min_polygon_area=args.min_polygon_area,
        )
        coco_data["annotations"].extend(annotations)
        print(f"  instances: {int(labels.max())}")

    json_path, zip_path = save_cvat_coco_package(
        coco_data, image_paths, output_dir
    )
    print(f"Outputs: {output_dir}")
    print(f"CVAT COCO JSON: {json_path}")
    print(f"CVAT package: {zip_path}")


if __name__ == "__main__":
    main()
