import cv2
import numpy as np


def separate_touching_instances(
    image: np.ndarray,
    foreground_mask: np.ndarray,
    seed_threshold: float = 0.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Split foreground objects with distance-transform seeds and watershed."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit, three-channel BGR image.")
    if (
        foreground_mask.ndim != 2
        or foreground_mask.dtype != np.uint8
        or foreground_mask.shape != image.shape[:2]
    ):
        raise ValueError("Expected an 8-bit foreground mask matching the image.")
    if not 0.0 < seed_threshold < 1.0:
        raise ValueError("seed_threshold must be between 0 and 1.")

    foreground = cv2.threshold(
        foreground_mask,
        0,
        255,
        cv2.THRESH_BINARY,
    )[1]
    if cv2.countNonZero(foreground) == 0:
        return np.zeros(foreground.shape, dtype=np.int32), []

    distance = cv2.distanceTransform(foreground, cv2.DIST_L2, 5)
    max_distance = float(distance.max())
    if max_distance <= 0.0:
        return np.zeros(foreground.shape, dtype=np.int32), []

    sure_foreground = cv2.threshold(
        distance,
        seed_threshold * max_distance,
        255,
        cv2.THRESH_BINARY,
    )[1].astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    sure_background = cv2.dilate(foreground, kernel, iterations=3)
    unknown = cv2.subtract(sure_background, sure_foreground)

    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image.copy(), markers)

    instance_contours = []
    for marker_id in np.unique(markers):
        if marker_id <= 1:
            continue
        region = np.uint8(markers == marker_id) * 255
        contours, _ = cv2.findContours(
            region,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            instance_contours.append(max(contours, key=cv2.contourArea))

    return markers, instance_contours
