from dataclasses import dataclass

import cv2
import numpy as np

from src.matching import (
    VisualDescriptor,
    classify_by_references,
    describe_region,
)


@dataclass(frozen=True)
class Candidate:
    x: int
    y: int
    width: int
    height: int
    area: float
    perimeter: float
    aspect_ratio: float
    circularity: float
    descriptor: VisualDescriptor
    label: str
    ranking_score: float
    match_score: float | None = None


def _classify_by_hue(
    hsv_image: np.ndarray,
    contour: np.ndarray,
) -> tuple[str, float]:
    region_mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(region_mask, [contour], -1, 255, thickness=cv2.FILLED)
    pixels = hsv_image[region_mask == 255]
    if pixels.size == 0:
        return "Unknown", 0.0

    hue = pixels[:, 0]
    saturation = pixels[:, 1]
    hue = hue[(saturation >= 55) & (pixels[:, 2] >= 45)]
    if hue.size == 0:
        return "Unknown", 0.0

    red_ratio = float(np.mean((hue <= 10) | (hue >= 170)))
    orange_ratio = float(np.mean((hue >= 10) & (hue <= 27)))
    ranking_score = max(red_ratio, orange_ratio)
    if red_ratio >= 0.40 and red_ratio > orange_ratio:
        return "Apple", ranking_score
    if orange_ratio >= 0.40 and orange_ratio > red_ratio:
        return "Orange", ranking_score
    return "Unknown", ranking_score


def find_candidates(
    hsv_image: np.ndarray,
    apple_mask: np.ndarray,
    orange_mask: np.ndarray,
    references: dict[str, VisualDescriptor] | None = None,
) -> list[Candidate]:
    """Build the combined proposal mask and find its external contours."""
    expected_shape = hsv_image.shape[:2]
    if (
        hsv_image.ndim != 3
        or hsv_image.shape[2] != 3
        or hsv_image.dtype != np.uint8
    ):
        raise ValueError("Expected an 8-bit, three-channel HSV image.")
    if apple_mask.shape != expected_shape or orange_mask.shape != expected_shape:
        raise ValueError("Colour masks must match the HSV image dimensions.")

    combined_mask = cv2.bitwise_or(apple_mask, orange_mask)
    contours, _ = cv2.findContours(
        combined_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    return candidates_from_contours(hsv_image, contours, references)


def candidates_from_contours(
    hsv_image: np.ndarray,
    contours: list[np.ndarray],
    references: dict[str, VisualDescriptor] | None = None,
) -> list[Candidate]:
    """Filter contours and derive geometry and hue-vote labels."""
    if (
        hsv_image.ndim != 3
        or hsv_image.shape[2] != 3
        or hsv_image.dtype != np.uint8
    ):
        raise ValueError("Expected an 8-bit, three-channel HSV image.")

    height, width = hsv_image.shape[:2]
    min_area = max(100.0, height * width * 0.0005)

    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / float(height)
        if not 0.4 <= aspect_ratio <= 2.5:
            continue

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        region_mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        cv2.drawContours(
            region_mask,
            [contour],
            -1,
            255,
            thickness=cv2.FILLED,
        )
        descriptor = describe_region(
            hsv_image,
            region_mask,
            aspect_ratio,
            circularity,
        )
        match_score = None
        if references is None:
            label, ranking_score = _classify_by_hue(hsv_image, contour)
        else:
            label, match_score = classify_by_references(descriptor, references)
            ranking_score = match_score

        candidates.append(
            Candidate(
                x=x,
                y=y,
                width=width,
                height=height,
                area=area,
                perimeter=perimeter,
                aspect_ratio=aspect_ratio,
                circularity=circularity,
                descriptor=descriptor,
                label=label,
                ranking_score=ranking_score,
                match_score=match_score,
            )
        )

    return sorted(candidates, key=lambda item: (item.y, item.x))
