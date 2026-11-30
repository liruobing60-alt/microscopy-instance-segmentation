"""Fuse every ``name.tif``/``name-name.tif`` pair in this folder.

The result is written beside the inputs as ``nameC.tif``. All paths are
anchored to this script so the complete Cellpose folder can be moved without
editing the code.
"""

from pathlib import Path

import cv2
import numpy as np


BLUR_SCALE = 200
INPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = INPUT_DIR
TIFF_EXTENSIONS = {".tif", ".tiff"}


def natural_key(path: Path) -> tuple[object, ...]:
    """Sort numbered file names naturally while also supporting text names."""

    parts: list[object] = []
    current = ""
    is_digit: bool | None = None
    for character in path.stem.lower():
        character_is_digit = character.isdigit()
        if is_digit is not None and character_is_digit != is_digit:
            parts.append(int(current) if is_digit else current)
            current = ""
        current += character
        is_digit = character_is_digit
    if current:
        parts.append(int(current) if is_digit else current)
    return tuple(parts)


def find_image_pairs(input_dir: Path) -> list[tuple[Path, Path]]:
    """Find pairs such as ``1.tif`` and ``1-1.tif`` automatically."""

    pairs: list[tuple[Path, Path]] = []
    for second_image in input_dir.iterdir():
        if (
            not second_image.is_file()
            or second_image.suffix.lower() not in TIFF_EXTENSIONS
        ):
            continue

        name_parts = second_image.stem.rsplit("-", maxsplit=1)
        if len(name_parts) != 2 or name_parts[0] != name_parts[1]:
            continue

        first_image = input_dir / f"{name_parts[0]}{second_image.suffix}"
        if not first_image.is_file():
            raise FileNotFoundError(
                f"Found {second_image.name}, but its pair is missing: "
                f"{first_image.name}"
            )
        pairs.append((first_image, second_image))

    if not pairs:
        raise FileNotFoundError(
            f"No name.tif/name-name.tif image pairs were found in: {input_dir}"
        )
    return sorted(pairs, key=lambda pair: natural_key(pair[0]))


def fuse_pair(first_path: Path, second_path: Path, output_path: Path) -> None:
    first = cv2.imread(str(first_path), cv2.IMREAD_COLOR)
    second = cv2.imread(str(second_path), cv2.IMREAD_COLOR)
    if first is None or second is None:
        raise FileNotFoundError(
            f"Cannot read image pair: {first_path.name}, {second_path.name}"
        )
    if first.shape != second.shape:
        raise ValueError(
            f"Image sizes do not match: {first_path.name} {first.shape}, "
            f"{second_path.name} {second.shape}"
        )

    gray_first = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray_second = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)

    laplacian_first = cv2.Laplacian(gray_first, cv2.CV_64F)
    laplacian_second = cv2.Laplacian(gray_second, cv2.CV_64F)

    mean_square_first = np.square(
        cv2.blur(laplacian_first, (BLUR_SCALE, BLUR_SCALE))
    )
    square_mean_first = cv2.blur(
        np.square(laplacian_first), (BLUR_SCALE, BLUR_SCALE)
    )
    variance_first = np.maximum(square_mean_first - mean_square_first, 0)

    mean_square_second = np.square(
        cv2.blur(laplacian_second, (BLUR_SCALE, BLUR_SCALE))
    )
    square_mean_second = cv2.blur(
        np.square(laplacian_second), (BLUR_SCALE, BLUR_SCALE)
    )
    variance_second = np.maximum(square_mean_second - mean_square_second, 0)

    use_second = variance_first < variance_second
    fused = np.where(use_second[..., np.newaxis], second, first)

    if not cv2.imwrite(str(output_path), fused):
        raise OSError(f"Cannot write output: {output_path}")


def main() -> None:
    for first_path, second_path in find_image_pairs(INPUT_DIR):
        output_path = OUTPUT_DIR / f"{first_path.stem}C.tif"
        fuse_pair(first_path, second_path, output_path)
        print(f"Created {output_path}")


if __name__ == "__main__":
    main()
