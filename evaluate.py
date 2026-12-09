import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluation import evaluate_predictions, load_ground_truth
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fruit detections against a ground-truth CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "input.jpg",
        help="Input image path (default: data/input.jpg).",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=PROJECT_ROOT / "data" / "ground_truth.csv",
        help="Ground-truth CSV path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation.json",
        help="Path for the evaluation JSON report.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1200,
        help="Resize wider images to this width while preserving aspect ratio.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ground_truth = load_ground_truth(args.ground_truth)
        result = run_pipeline(args.input, args.max_width)
        report: dict[str, Any] = evaluate_predictions(
            result.candidates,
            ground_truth,
            iou_threshold=0.5,
        )
        report["input"] = str(args.input)
        report["ground_truth"] = str(args.ground_truth)
        report["runtime_ms"] = result.processing_ms

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")

        print(f"IoU threshold: {report['iou_threshold']:.2f}")
        print(
            f"Overall: TP={report['tp']} FP={report['fp']} FN={report['fn']} "
            f"precision={report['precision']:.3f} "
            f"recall={report['recall']:.3f} F1={report['f1_score']:.3f}"
        )
        for label, metrics in report["per_class"].items():
            print(
                f"{label}: TP={metrics['tp']} FP={metrics['fp']} "
                f"FN={metrics['fn']} count_error={metrics['count_error']}"
            )
        print(
            f"Counts: predicted={report['predicted_count']} "
            f"actual={report['actual_count']} "
            f"absolute_error={report['count_error']}"
        )
        print(f"Runtime: {report['runtime_ms']:.2f} ms")
        print(f"Saved evaluation report: {args.output}")
        return 0
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
