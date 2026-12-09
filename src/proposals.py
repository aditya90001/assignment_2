import cv2
import numpy as np


def _clean_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def build_color_masks(
    hsv_image: np.ndarray,
    kernel_size: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Create cleaned red-fruit and orange-fruit masks from a uint8 HSV image."""
    if hsv_image.ndim != 3 or hsv_image.shape[2] != 3:
        raise ValueError("Expected an HSV image with three channels.")
    if hsv_image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit HSV image.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

    red_low_hue = cv2.inRange(hsv_image, (0, 55, 45), (10, 255, 255))
    red_high_hue = cv2.inRange(hsv_image, (170, 55, 45), (179, 255, 255))
    red_mask = cv2.bitwise_or(red_low_hue, red_high_hue)

    orange_mask = cv2.inRange(
        hsv_image,
        (10, 60, 45),
        (27, 255, 255),
    )

    return (
        _clean_mask(red_mask, kernel_size),
        _clean_mask(orange_mask, kernel_size),
    )
