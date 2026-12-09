import csv
from pathlib import Path
from typing import Any

from src.detection import Candidate


def load_ground_truth(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file does not exist: {path}")

    required_columns = {
        "class",
        "x_min",
        "y_min",
        "x_max_exclusive",
        "y_max_exclusive",
    }
    boxes = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Ground-truth CSV must contain class, x_min, y_min, "
                "x_max_exclusive, and y_max_exclusive columns."
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                box = {
                    "class": row["class"],
                    "x_min": int(row["x_min"]),
                    "y_min": int(row["y_min"]),
                    "x_max_exclusive": int(row["x_max_exclusive"]),
                    "y_max_exclusive": int(row["y_max_exclusive"]),
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid ground-truth coordinates on CSV line {line_number}."
                ) from error
            if (
                not box["class"]
                or box["x_min"] < 0
                or box["y_min"] < 0
                or box["x_max_exclusive"] <= box["x_min"]
                or box["y_max_exclusive"] <= box["y_min"]
            ):
                raise ValueError(
                    f"Invalid ground-truth box on CSV line {line_number}."
                )
            boxes.append(box)

    if not boxes:
        raise ValueError(f"Ground-truth CSV contains no boxes: {path}")
    return boxes


def _iou(candidate: Candidate, expected: dict[str, Any]) -> float:
    pred_x0 = candidate.x
    pred_y0 = candidate.y
    pred_x1 = pred_x0 + candidate.width
    pred_y1 = pred_y0 + candidate.height
    gt_x0 = expected["x_min"]
    gt_y0 = expected["y_min"]
    gt_x1 = expected["x_max_exclusive"]
    gt_y1 = expected["y_max_exclusive"]

    intersection_width = max(0, min(pred_x1, gt_x1) - max(pred_x0, gt_x0))
    intersection_height = max(0, min(pred_y1, gt_y1) - max(pred_y0, gt_y0))
    intersection = intersection_width * intersection_height
    predicted_area = candidate.width * candidate.height
    expected_area = (gt_x1 - gt_x0) * (gt_y1 - gt_y0)
    union = predicted_area + expected_area - intersection
    return intersection / union if union > 0 else 0.0


def _calculate_rates(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def evaluate_predictions(
    candidates: list[Candidate],
    ground_truth: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Match predictions one-to-one by class and IoU; return count and rates."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be between 0 and 1.")

    unmatched = set(range(len(ground_truth)))
    true_positives = 0
    false_positives_by_class: dict[str, int] = {}
    true_positives_by_class: dict[str, int] = {}

    for candidate in sorted(candidates, key=lambda item: -item.ranking_score):
        matching = [
            (index, _iou(candidate, ground_truth[index]))
            for index in unmatched
            if candidate.label == ground_truth[index]["class"]
        ]
        best_match = max(matching, key=lambda item: item[1], default=None)
        if best_match is not None and best_match[1] >= iou_threshold:
            unmatched.remove(best_match[0])
            true_positives += 1
            true_positives_by_class[candidate.label] = (
                true_positives_by_class.get(candidate.label, 0) + 1
            )
        else:
            false_positives_by_class[candidate.label] = (
                false_positives_by_class.get(candidate.label, 0) + 1
            )

    class_names = sorted(
        {box["class"] for box in ground_truth}
        | {candidate.label for candidate in candidates}
    )
    per_class = {}
    for label in class_names:
        tp = true_positives_by_class.get(label, 0)
        fp = false_positives_by_class.get(label, 0)
        fn = sum(
            1
            for index in unmatched
            if ground_truth[index]["class"] == label
        )
        rates = _calculate_rates(tp, fp, fn)
        predicted_count = sum(candidate.label == label for candidate in candidates)
        actual_count = sum(box["class"] == label for box in ground_truth)
        per_class[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **rates,
            "predicted_count": predicted_count,
            "actual_count": actual_count,
            "count_error": abs(predicted_count - actual_count),
        }

    false_positives = sum(false_positives_by_class.values())
    false_negatives = len(unmatched)
    rates = _calculate_rates(true_positives, false_positives, false_negatives)
    predicted_count = len(candidates)
    actual_count = len(ground_truth)
    return {
        "iou_threshold": iou_threshold,
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        **rates,
        "predicted_count": predicted_count,
        "actual_count": actual_count,
        "count_error": abs(predicted_count - actual_count),
        "per_class": per_class,
    }
