import cv2
import numpy as np

from src.detection import Candidate


LABEL_COLORS = {
    "Apple": (0, 0, 255),
    "Orange": (0, 165, 255),
    "Unknown": (180, 180, 180),
}


def intersection_over_union(left: Candidate, right: Candidate) -> float:
    left_x1 = left.x + left.width
    left_y1 = left.y + left.height
    right_x1 = right.x + right.width
    right_y1 = right.y + right.height

    intersection_width = max(
        0,
        min(left_x1, right_x1) - max(left.x, right.x),
    )
    intersection_height = max(
        0,
        min(left_y1, right_y1) - max(left.y, right.y),
    )
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union if union > 0 else 0.0


def suppress_duplicates(
    candidates: list[Candidate],
    iou_threshold: float = 0.5,
) -> list[Candidate]:
    """Keep the strongest candidate and suppress boxes above the IoU threshold."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be between 0 and 1.")

    ordered = sorted(
        enumerate(candidates),
        key=lambda item: (
            -item[1].ranking_score,
            item[1].y,
            item[1].x,
            item[0],
        ),
    )
    retained: list[Candidate] = []
    for _, candidate in ordered:
        if all(
            intersection_over_union(candidate, existing) <= iou_threshold
            for existing in retained
        ):
            retained.append(candidate)

    return sorted(retained, key=lambda item: (item.y, item.x))


def annotate_candidates(
    image: np.ndarray,
    candidates: list[Candidate],
) -> np.ndarray:
    annotated = image.copy()
    counts = {"Apple": 0, "Orange": 0, "Unknown": 0}
    for candidate in candidates:
        counts[candidate.label] += 1
        color = LABEL_COLORS[candidate.label]
        top_left = (candidate.x, candidate.y)
        bottom_right = (
            candidate.x + candidate.width,
            candidate.y + candidate.height,
        )
        cv2.rectangle(annotated, top_left, bottom_right, color, 2)
        text_y = max(20, candidate.y - 8)
        label = candidate.label
        if candidate.match_score is not None:
            label = f"{label} {candidate.match_score:.2f}"
        cv2.putText(
            annotated,
            label,
            (candidate.x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    summary = (
        f"Apple: {counts['Apple']}  Orange: {counts['Orange']}  "
        f"Unknown: {counts['Unknown']}"
    )
    cv2.putText(
        annotated,
        summary,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return annotated


def render_watershed_regions(
    image: np.ndarray,
    markers: np.ndarray,
) -> np.ndarray:
    """Overlay watershed instances and boundaries for visual inspection."""
    if markers.shape != image.shape[:2]:
        raise ValueError("Marker image must match the input image dimensions.")

    regions = np.zeros_like(image)
    for marker_id in np.unique(markers):
        if marker_id > 1:
            color = (
                int((marker_id * 73) % 206 + 40),
                int((marker_id * 151) % 206 + 40),
                int((marker_id * 199) % 206 + 40),
            )
            regions[markers == marker_id] = color

    overlay = cv2.addWeighted(image, 0.55, regions, 0.45, 0)
    overlay[markers == -1] = (0, 0, 255)
    return overlay
