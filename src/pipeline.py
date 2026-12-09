import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.detection import Candidate, candidates_from_contours
from src.matching import VisualDescriptor
from src.preprocess import load_and_preprocess
from src.proposals import build_color_masks
from src.separation import separate_touching_instances
from src.visualization import (
    annotate_candidates,
    render_watershed_regions,
    suppress_duplicates,
)


@dataclass(frozen=True)
class PipelineResult:
    image: np.ndarray
    apple_mask: np.ndarray
    orange_mask: np.ndarray
    markers: np.ndarray
    candidates: list[Candidate]
    annotated_image: np.ndarray
    watershed_visualization: np.ndarray
    processing_ms: float
    proposed_candidate_count: int


def run_pipeline(
    input_path: Path,
    max_width: int = 1200,
    references: dict[str, VisualDescriptor] | None = None,
) -> PipelineResult:
    """Run image processing through final annotation and measure its runtime."""
    started = time.perf_counter()
    image, hsv_image = load_and_preprocess(input_path, max_width)
    apple_mask, orange_mask = build_color_masks(hsv_image)
    foreground_mask = cv2.bitwise_or(apple_mask, orange_mask)
    markers, instance_contours = separate_touching_instances(
        image,
        foreground_mask,
    )
    proposed_candidates = candidates_from_contours(
        hsv_image,
        instance_contours,
        references,
    )
    candidates = suppress_duplicates(proposed_candidates)
    annotated_image = annotate_candidates(image, candidates)
    watershed_visualization = render_watershed_regions(image, markers)
    processing_ms = (time.perf_counter() - started) * 1000.0

    return PipelineResult(
        image=image,
        apple_mask=apple_mask,
        orange_mask=orange_mask,
        markers=markers,
        candidates=candidates,
        annotated_image=annotated_image,
        watershed_visualization=watershed_visualization,
        processing_ms=processing_ms,
        proposed_candidate_count=len(proposed_candidates),
    )
