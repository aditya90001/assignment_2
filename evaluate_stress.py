import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.evaluation import evaluate_predictions, load_ground_truth
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_ROOT / "data" / "input.jpg"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "ground_truth.csv"
REPORT_PATH = PROJECT_ROOT / "outputs" / "stress_evaluation.json"


def _scale_boxes(
    boxes: list[dict[str, Any]],
    scale_x: float,
    scale_y: float,
) -> list[dict[str, Any]]:
    return [
        {
            **box,
            "x_min": round(box["x_min"] * scale_x),
            "y_min": round(box["y_min"] * scale_y),
            "x_max_exclusive": round(box["x_max_exclusive"] * scale_x),
            "y_max_exclusive": round(box["y_max_exclusive"] * scale_y),
        }
        for box in boxes
    ]


def _make_variants(
    image: np.ndarray,
    boxes: list[dict[str, Any]],
) -> dict[str, tuple[np.ndarray, list[dict[str, Any]], str]]:
    height, width = image.shape[:2]
    variants = {
        "touching_and_separated": (
            image,
            boxes,
            "Original synthetic fixture with isolated fruit and two touching pairs.",
        ),
        "mild_brightness_change": (
            cv2.convertScaleAbs(image, alpha=0.92, beta=12),
            boxes,
            "Synthetic brightness adjustment (alpha=0.92, beta=12).",
        ),
    }

    shadow = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        center_x = (box["x_min"] + box["x_max_exclusive"]) // 2 + 8
        center_y = box["y_max_exclusive"] - 3
        radius_x = max(20, (box["x_max_exclusive"] - box["x_min"]) // 2)
        cv2.ellipse(
            shadow,
            (center_x, center_y),
            (radius_x, 14),
            0,
            0,
            360,
            255,
            -1,
        )
    shadow = cv2.GaussianBlur(shadow, (0, 0), 18).astype(np.float32) / 255.0
    shadowed = np.clip(
        image.astype(np.float32) * (1.0 - 0.25 * shadow[:, :, None]),
        0,
        255,
    ).astype(np.uint8)
    variants["soft_synthetic_shadows"] = (
        shadowed,
        boxes,
        "Added low-opacity blurred elliptical shadows under the synthetic shapes.",
    )

    scale = 0.85
    scaled = cv2.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    variants["scale_85_percent"] = (
        scaled,
        _scale_boxes(boxes, scale, scale),
        "Resized the synthetic fixture to 85%; ground-truth boxes were scaled.",
    )

    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    rotated_boxes = [
        {
            **box,
            "x_min": height - box["y_max_exclusive"],
            "y_min": box["x_min"],
            "x_max_exclusive": height - box["y_min"],
            "y_max_exclusive": box["x_max_exclusive"],
        }
        for box in boxes
    ]
    variants["rotate_90_clockwise"] = (
        rotated,
        rotated_boxes,
        "Rotated the synthetic fixture 90 degrees clockwise.",
    )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    background = hsv[:, :, 1] < 30
    similar_background = image.copy()
    similar_background[background] = (0, 140, 225)
    variants["orange_like_background"] = (
        similar_background,
        boxes,
        "Replaced the neutral background with a saturated orange-like colour.",
    )

    crop_x0, crop_y0, crop_x1, crop_y1 = 560, 100, 950, 350
    crop = image[crop_y0:crop_y1, crop_x0:crop_x1]
    crop_boxes = [
        {
            **box,
            "x_min": box["x_min"] - crop_x0,
            "y_min": box["y_min"] - crop_y0,
            "x_max_exclusive": box["x_max_exclusive"] - crop_x0,
            "y_max_exclusive": box["y_max_exclusive"] - crop_y0,
        }
        for box in boxes
        if (
            box["x_min"] >= crop_x0
            and box["x_max_exclusive"] <= crop_x1
            and box["y_min"] >= crop_y0
            and box["y_max_exclusive"] <= crop_y1
        )
    ]
    if crop_boxes:
        variants["separated_fruit_crop"] = (
            crop,
            crop_boxes,
            "Crop containing two non-touching fruit from the synthetic fixture.",
        )

    return variants


def main() -> int:
    image = cv2.imread(str(INPUT_PATH), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Error: Could not decode synthetic input image: {INPUT_PATH}")
        return 1

    try:
        boxes = load_ground_truth(GROUND_TRUTH_PATH)
        variants = _make_variants(image, boxes)
        report: dict[str, Any] = {
            "notice": (
                "Synthetic fixture stress checks only; these results are not "
                "real-fruit performance."
            ),
            "iou_threshold": 0.5,
            "scenarios": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, (variant, variant_boxes, description) in variants.items():
                image_path = Path(directory) / f"{name}.png"
                if not cv2.imwrite(str(image_path), variant):
                    raise OSError(f"Could not write temporary variant: {image_path}")
                result = run_pipeline(image_path)
                metrics = evaluate_predictions(
                    result.candidates,
                    variant_boxes,
                    iou_threshold=0.5,
                )
                report["scenarios"][name] = {
                    "description": description,
                    **metrics,
                    "runtime_ms": result.processing_ms,
                }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REPORT_PATH.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")

        for name, metrics in report["scenarios"].items():
            print(
                f"{name}: TP={metrics['tp']} FP={metrics['fp']} "
                f"FN={metrics['fn']} P={metrics['precision']:.3f} "
                f"R={metrics['recall']:.3f} F1={metrics['f1_score']:.3f} "
                f"count_error={metrics['count_error']} "
                f"runtime={metrics['runtime_ms']:.2f} ms"
            )
        print(f"Saved synthetic stress report: {REPORT_PATH}")
        return 0
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
