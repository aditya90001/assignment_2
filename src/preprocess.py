from pathlib import Path

import cv2
import numpy as np


def load_and_preprocess(
    image_path: Path,
    max_width: int = 1200,
) -> tuple[np.ndarray, np.ndarray]:
    """Load an image, resize it if needed, denoise it, and return BGR and HSV."""
    if max_width < 1:
        raise ValueError("max_width must be a positive integer.")

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode input image: {image_path}")

    height, width = image.shape[:2]
    if width > max_width:
        resized_height = max(1, round(height * max_width / width))
        image = cv2.resize(
            image,
            (max_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )

    denoised = cv2.GaussianBlur(image, (5, 5), 0)
    hsv_image = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    return image, hsv_image
