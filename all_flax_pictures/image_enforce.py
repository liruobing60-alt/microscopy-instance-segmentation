"""Enhance fused flax images and distribute them to training and prediction."""

from pathlib import Path

import cv2
import numpy as np


CELLPOSE_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = CELLPOSE_ROOT / "all_flax_pictures"
OUTPUT_DIRS = (
    CELLPOSE_ROOT / "training" / "training_image_masks",
    CELLPOSE_ROOT / "predict" / "image_for_predict",
)
SUPPORTED_EXTENSIONS = {".tif", ".tiff"}


def read_image(path: Path) -> np.ndarray:
    """Read paths containing non-ASCII characters reliably on Windows."""

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def encode_png(image: np.ndarray) -> np.ndarray:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Cannot encode enhanced image as PNG")
    return encoded


def find_fused_images() -> list[Path]:
    """Use only fusion results such as 1C.tif, not either raw input image."""

    images = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and path.stem.lower().endswith("c")
    )
    if not images:
        raise FileNotFoundError(f"No fused *C.tif images found in: {INPUT_DIR}")
    return images


def enhance(image: np.ndarray) -> np.ndarray:
    """Equalize the luminance channel without changing image dimensions."""

    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def main() -> None:
    for output_dir in OUTPUT_DIRS:
        output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    failed = 0
    for source_path in find_fused_images():
        try:
            encoded = encode_png(enhance(read_image(source_path)))
            output_name = f"{source_path.stem}.png"
            for output_dir in OUTPUT_DIRS:
                output_path = output_dir / output_name
                encoded.tofile(str(output_path))
                print(f"Created {output_path}")
            processed += 1
        except Exception as error:
            failed += 1
            print(f"Failed {source_path}: {error}")

    print(f"Finished: {processed} image(s) processed, {failed} failed.")
    if failed:
        raise RuntimeError(f"Failed to enhance {failed} image(s).")


if __name__ == "__main__":
    main()
