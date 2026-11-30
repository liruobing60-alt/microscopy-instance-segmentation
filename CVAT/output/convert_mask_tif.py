"""Convert CVAT SegmentationObject PNG files to Cellpose instance TIFF masks."""

from pathlib import Path

import numpy as np
import tifffile as tiff
from PIL import Image
from scipy import ndimage


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FOLDER = SCRIPT_DIR / "label"
OUTPUT_FOLDER = SCRIPT_DIR / "tif_for_training"


def find_instance_masks(input_folder: Path) -> list[Path]:
    """Find only CVAT instance-color masks, never SegmentationClass masks."""

    if not input_folder.is_dir():
        raise FileNotFoundError(f"CVAT label folder does not exist: {input_folder}")

    candidates = [
        path
        for path in input_folder.rglob("*.png")
        if path.parent == input_folder or path.parent.name == "SegmentationObject"
    ]
    if not candidates:
        raise FileNotFoundError(
            "No PNG instance masks found. Extract each CVAT 'Segmentation mask "
            f"1.1' export under: {input_folder}"
        )

    by_stem: dict[str, Path] = {}
    for path in sorted(candidates, key=lambda item: str(item).lower()):
        key = path.stem.lower()
        if key in by_stem:
            raise ValueError(
                f"More than one CVAT mask has the name {path.name}: "
                f"{by_stem[key]} and {path}"
            )
        by_stem[key] = path
    return sorted(by_stem.values(), key=lambda item: item.name.lower())


def convert_mask(rgb_mask_path: Path, output_folder: Path) -> Path:
    rgb = np.asarray(Image.open(rgb_mask_path).convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected an RGB mask, got {rgb.shape}: {rgb_mask_path}")

    height, width, channels = rgb.shape
    colors, inverse = np.unique(
        rgb.reshape(-1, channels), axis=0, return_inverse=True
    )
    inverse = inverse.reshape(height, width)
    label_mask = np.zeros((height, width), dtype=np.uint16)

    current_id = 1
    for color_index, color in enumerate(colors):
        # CVAT uses black for the background.
        if np.all(color == [0, 0, 0]):
            continue

        components, component_count = ndimage.label(
            inverse == color_index,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        for component_id in range(1, component_count + 1):
            component = components == component_id
            if component.sum() < 5:
                continue
            if current_id > np.iinfo(np.uint16).max:
                raise OverflowError(
                    f"Too many instances for uint16 output: {rgb_mask_path}"
                )
            label_mask[component] = current_id
            current_id += 1

    output_path = output_folder / f"{rgb_mask_path.stem}_masks.tif"
    tiff.imwrite(output_path, label_mask)
    print(
        f"Created {output_path} "
        f"(shape={label_mask.shape}, instances={current_id - 1})"
    )
    return output_path


def main() -> None:
    mask_paths = find_instance_masks(INPUT_FOLDER)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for mask_path in mask_paths:
        convert_mask(mask_path, OUTPUT_FOLDER)
    print(f"Finished converting {len(mask_paths)} mask(s) to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
