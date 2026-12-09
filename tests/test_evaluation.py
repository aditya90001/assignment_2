import unittest
from dataclasses import replace
from pathlib import Path

from src.evaluation import evaluate_predictions, load_ground_truth
from src.pipeline import run_pipeline


class EvaluationTests(unittest.TestCase):
    def test_fixture_metrics_match_all_instances_one_to_one(self) -> None:
        root = Path(__file__).resolve().parents[1]
        ground_truth = load_ground_truth(root / "data" / "ground_truth.csv")
        result = run_pipeline(root / "data" / "input.jpg")

        report = evaluate_predictions(result.candidates, ground_truth)

        self.assertEqual(report["tp"], 8)
        self.assertEqual(report["fp"], 0)
        self.assertEqual(report["fn"], 0)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["f1_score"], 1.0)
        self.assertEqual(report["count_error"], 0)
        self.assertEqual(report["per_class"]["Apple"]["tp"], 4)
        self.assertEqual(report["per_class"]["Orange"]["tp"], 4)

    def test_zero_denominators_are_explicitly_zero(self) -> None:
        report = evaluate_predictions([], [])

        self.assertEqual(report["precision"], 0.0)
        self.assertEqual(report["recall"], 0.0)
        self.assertEqual(report["f1_score"], 0.0)
        self.assertEqual(report["per_class"], {})

    def test_wrong_class_is_a_false_positive_and_false_negative(self) -> None:
        root = Path(__file__).resolve().parents[1]
        ground_truth = load_ground_truth(root / "data" / "ground_truth.csv")
        result = run_pipeline(root / "data" / "input.jpg")
        apple = next(
            candidate
            for candidate in result.candidates
            if candidate.label == "Apple"
        )
        apple_truth = max(
            (box for box in ground_truth if box["class"] == "Apple"),
            key=lambda box: min(
                apple.x + apple.width,
                box["x_max_exclusive"],
            )
            - max(apple.x, box["x_min"]),
        )
        wrong_class = replace(apple, label="Orange")

        report = evaluate_predictions([wrong_class], [apple_truth])

        self.assertEqual(report["tp"], 0)
        self.assertEqual(report["fp"], 1)
        self.assertEqual(report["fn"], 1)
        self.assertEqual(report["precision"], 0.0)
        self.assertEqual(report["recall"], 0.0)
        self.assertEqual(report["f1_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
