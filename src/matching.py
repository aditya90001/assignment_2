from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


HISTOGRAM_BINS = (18, 8)
MATCH_THRESHOLD = 0.60
CLASS_REFERENCE_FILES = {
    "Apple": "apple_reference.jpg",
    "Orange": "orange_reference.jpg",
}


@dataclass(frozen=True)
class VisualDescriptor:
    color_histogram: np.ndarray
    aspect_ratio: float
    circularity: float


def describe_region(
    hsv_image: np.ndarray,
    region_mask: np.ndarray,
    aspect_ratio: float,
    circularity: float,
) -> VisualDescriptor:
    """Describe a region with a normalized HSV histogram and geometry."""
    if hsv_image.ndim != 3 or hsv_image.shape[2] != 3:
        raise ValueError("Expected an HSV image with three channels.")
    if region_mask.shape != hsv_image.shape[:2]:
        raise ValueError("Region mask must match the HSV image dimensions.")

    saturated = cv2.inRange(hsv_image, (0, 55, 45), (179, 255, 255))
    valid_pixels = cv2.bitwise_and(region_mask, saturated)
    histogram = cv2.calcHist(
        [hsv_image],
        [0, 1],
        valid_pixels,
        list(HISTOGRAM_BINS),
        [0, 180, 0, 256],
    )
    histogram = cv2.normalize(histogram, None, norm_type=cv2.NORM_L1)
    return VisualDescriptor(
        color_histogram=histogram,
        aspect_ratio=aspect_ratio,
        circularity=circularity,
    )


def _describe_reference(path: Path) -> VisualDescriptor:
    if not path.is_file():
        raise FileNotFoundError(f"Reference image does not exist: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode reference image: {path}")

    hsv_image = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    foreground = cv2.inRange(hsv_image, (0, 55, 45), (179, 255, 255))
    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        raise ValueError(f"Reference image has no saturated foreground: {path}")

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0.0 or perimeter <= 0.0:
        raise ValueError(f"Reference image has no measurable object: {path}")

    x, y, width, height = cv2.boundingRect(contour)
    region_mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(region_mask, [contour], -1, 255, thickness=cv2.FILLED)
    return describe_region(
        hsv_image,
        region_mask,
        width / float(height),
        4.0 * np.pi * area / (perimeter * perimeter),
    )


def load_reference_descriptors(directory: Path) -> dict[str, VisualDescriptor]:
    """Load one manually selected run-time crop for each fruit class."""
    directory = Path(directory)
    return {
        label: _describe_reference(directory / filename)
        for label, filename in CLASS_REFERENCE_FILES.items()
    }


def compare_descriptors(
    candidate: VisualDescriptor,
    reference: VisualDescriptor,
) -> tuple[float, float, float]:
    """Return colour similarity, shape similarity, and weighted match score."""
    if (
        float(candidate.color_histogram.sum()) <= 0.0
        or float(reference.color_histogram.sum()) <= 0.0
    ):
        color_similarity = 0.0
    else:
        distance = cv2.compareHist(
            candidate.color_histogram,
            reference.color_histogram,
            cv2.HISTCMP_BHATTACHARYYA,
        )
        color_similarity = float(np.clip(1.0 - distance, 0.0, 1.0))

    aspect_similarity = float(
        np.exp(-abs(np.log(candidate.aspect_ratio / reference.aspect_ratio)))
    )
    circularity_similarity = float(
        np.exp(-2.0 * abs(candidate.circularity - reference.circularity))
    )
    shape_similarity = (aspect_similarity + circularity_similarity) / 2.0
    match_score = 0.65 * color_similarity + 0.35 * shape_similarity
    return color_similarity, shape_similarity, match_score


def classify_by_references(
    candidate: VisualDescriptor,
    references: dict[str, VisualDescriptor],
    threshold: float = MATCH_THRESHOLD,
) -> tuple[str, float]:
    """Choose the closest reference, returning Unknown for a weak match."""
    if set(references) != set(CLASS_REFERENCE_FILES):
        raise ValueError("Provide exactly one Apple and one Orange reference.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Match threshold must be between 0 and 1.")

    scores = {
        label: compare_descriptors(candidate, reference)[2]
        for label, reference in references.items()
    }
    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]
    if best_score < threshold:
        return "Unknown", best_score
    return best_label, best_score
