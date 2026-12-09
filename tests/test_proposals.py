import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.preprocess import load_and_preprocess
from src.proposals import build_color_masks
from src.detection import candidates_from_contours
from src.detection import find_candidates
from src.matching import (
    VisualDescriptor,
    classify_by_references,
    load_reference_descriptors,
)
from src.separation import separate_touching_instances
from src.visualization import (
    intersection_over_union,
    render_watershed_regions,
    suppress_duplicates,
)


class PreprocessTests(unittest.TestCase):
    def test_missing_input_has_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            load_and_preprocess(Path("missing-fruit-image.jpg"))

    def test_resizes_while_preserving_aspect_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            image = np.zeros((100, 200, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(path), image))

            resized, hsv = load_and_preprocess(path, max_width=100)

        self.assertEqual(resized.shape[:2], (50, 100))
        self.assertEqual(hsv.shape[:2], (50, 100))


class ColorProposalTests(unittest.TestCase):
    def test_red_wraparound_orange_and_low_saturation_background(self) -> None:
        hsv = np.zeros((40, 80, 3), dtype=np.uint8)
        hsv[:, :] = (60, 0, 220)
        hsv[5:35, 5:25] = (2, 200, 200)
        hsv[5:35, 30:50] = (178, 200, 200)
        hsv[5:35, 55:75] = (18, 220, 220)

        red_mask, orange_mask = build_color_masks(hsv)

        self.assertGreater(cv2.countNonZero(red_mask[:, 5:25]), 0)
        self.assertGreater(cv2.countNonZero(red_mask[:, 30:50]), 0)
        self.assertGreater(cv2.countNonZero(orange_mask[:, 55:75]), 0)
        self.assertEqual(cv2.countNonZero(red_mask[:, :5]), 0)
        self.assertEqual(cv2.countNonZero(orange_mask[:, :5]), 0)

    def test_fixture_produces_both_class_masks_and_excludes_background(self) -> None:
        root = Path(__file__).resolve().parents[1]
        _, hsv = load_and_preprocess(root / "data" / "input.jpg")
        red_mask, orange_mask = build_color_masks(hsv)

        self.assertGreater(cv2.countNonZero(red_mask), 10000)
        self.assertGreater(cv2.countNonZero(orange_mask), 10000)
        self.assertEqual(int(red_mask[50, 50]), 0)
        self.assertEqual(int(orange_mask[50, 50]), 0)


class CandidateDetectionTests(unittest.TestCase):
    def test_fixture_candidates_are_labelled_and_touching_pairs_merge(self) -> None:
        root = Path(__file__).resolve().parents[1]
        _, hsv = load_and_preprocess(root / "data" / "input.jpg")
        apple_mask, orange_mask = build_color_masks(hsv)

        candidates = find_candidates(hsv, apple_mask, orange_mask)
        counts = {label: sum(c.label == label for c in candidates)
                  for label in ("Apple", "Orange", "Unknown")}

        self.assertEqual(len(candidates), 6)
        self.assertEqual(counts, {"Apple": 3, "Orange": 3, "Unknown": 0})
        self.assertTrue(all(c.area > 1000 for c in candidates))
        self.assertTrue(all(c.perimeter > 0 for c in candidates))
        self.assertTrue(all(c.circularity > 0 for c in candidates))

    def test_low_saturation_candidate_is_unknown(self) -> None:
        hsv = np.zeros((100, 100, 3), dtype=np.uint8)
        hsv[:, :] = (60, 0, 220)
        hsv[30:70, 30:70] = (60, 0, 160)
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (30, 30), (69, 69), 255, thickness=cv2.FILLED)

        candidates = find_candidates(hsv, mask, np.zeros_like(mask))

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].label, "Unknown")


class WatershedTests(unittest.TestCase):
    def test_splits_touching_pairs_and_preserves_isolated_instances(self) -> None:
        root = Path(__file__).resolve().parents[1]
        image, hsv = load_and_preprocess(root / "data" / "input.jpg")
        apple_mask, orange_mask = build_color_masks(hsv)
        foreground = cv2.bitwise_or(apple_mask, orange_mask)

        markers, contours = separate_touching_instances(image, foreground)
        candidates = candidates_from_contours(hsv, contours)
        candidates = suppress_duplicates(candidates)
        counts = {label: sum(c.label == label for c in candidates)
                  for label in ("Apple", "Orange", "Unknown")}

        self.assertEqual(len(candidates), 8)
        self.assertEqual(counts, {"Apple": 4, "Orange": 4, "Unknown": 0})
        self.assertEqual(sum(counts.values()), len(candidates))
        for index, candidate in enumerate(candidates):
            for other in candidates[index + 1:]:
                self.assertLessEqual(
                    intersection_over_union(candidate, other),
                    0.5,
                )
        self.assertTrue(np.any(markers == -1))

        with (root / "data" / "ground_truth.csv").open(
            newline="",
            encoding="utf-8",
        ) as file:
            ground_truth = list(csv.DictReader(file))
        unmatched = candidates.copy()
        for expected in ground_truth:
            gx0 = int(expected["x_min"])
            gy0 = int(expected["y_min"])
            gx1 = int(expected["x_max_exclusive"])
            gy1 = int(expected["y_max_exclusive"])
            matching = [
                (self._iou(candidate, gx0, gy0, gx1, gy1), candidate)
                for candidate in unmatched
                if candidate.label == expected["class"]
            ]
            self.assertTrue(matching, f"No candidate for {expected['instance_id']}")
            iou, candidate = max(matching, key=lambda match: match[0])
            self.assertGreaterEqual(iou, 0.5, expected["instance_id"])
            unmatched.remove(candidate)
        self.assertEqual(unmatched, [])

        visualization = render_watershed_regions(image, markers)
        self.assertEqual(visualization.shape, image.shape)
        self.assertTrue(np.any(visualization != image))

    @staticmethod
    def _iou(candidate, x0: int, y0: int, x1: int, y1: int) -> float:
        px0, py0 = candidate.x, candidate.y
        px1 = px0 + candidate.width
        py1 = py0 + candidate.height
        intersection = max(0, min(px1, x1) - max(px0, x0)) * max(
            0,
            min(py1, y1) - max(py0, y0),
        )
        union = candidate.width * candidate.height + (x1 - x0) * (y1 - y0)
        union -= intersection
        return intersection / union if union else 0.0


class DuplicateSuppressionTests(unittest.TestCase):
    def test_keeps_highest_scoring_duplicate_and_separate_box(self) -> None:
        root = Path(__file__).resolve().parents[1]
        _, hsv = load_and_preprocess(root / "data" / "input.jpg")
        apple_mask, orange_mask = build_color_masks(hsv)
        base = find_candidates(hsv, apple_mask, orange_mask)[0]
        strongest = replace(
            base,
            x=100,
            y=100,
            width=100,
            height=100,
            ranking_score=0.95,
        )
        duplicate = replace(
            base,
            x=105,
            y=105,
            width=100,
            height=100,
            ranking_score=0.60,
        )
        separate = replace(
            base,
            x=300,
            y=100,
            width=100,
            height=100,
            ranking_score=0.40,
        )

        retained = suppress_duplicates([duplicate, separate, strongest])

        self.assertEqual([candidate.x for candidate in retained], [100, 300])


class ReferenceMatchingTests(unittest.TestCase):
    def test_histogram_and_geometry_match_class_references(self) -> None:
        root = Path(__file__).resolve().parents[1]
        image_path = root / "data" / "input.jpg"
        image, hsv = load_and_preprocess(image_path)
        apple_mask, orange_mask = build_color_masks(hsv)
        foreground = cv2.bitwise_or(apple_mask, orange_mask)
        _, contours = separate_touching_instances(image, foreground)

        with (root / "data" / "ground_truth.csv").open(
            newline="",
            encoding="utf-8",
        ) as file:
            ground_truth = list(csv.DictReader(file))
        image_for_crops = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        with tempfile.TemporaryDirectory() as directory:
            reference_directory = Path(directory)
            for label, filename in (
                ("Apple", "apple_reference.jpg"),
                ("Orange", "orange_reference.jpg"),
            ):
                entry = next(row for row in ground_truth if row["class"] == label)
                x0 = int(entry["x_min"])
                y0 = int(entry["y_min"])
                x1 = int(entry["x_max_exclusive"])
                y1 = int(entry["y_max_exclusive"])
                crop = image_for_crops[y0:y1, x0:x1]
                self.assertTrue(
                    cv2.imwrite(str(reference_directory / filename), crop)
                )

            references = load_reference_descriptors(reference_directory)
            candidates = candidates_from_contours(hsv, contours, references)

        counts = {label: sum(c.label == label for c in candidates)
                  for label in ("Apple", "Orange", "Unknown")}
        self.assertEqual(counts, {"Apple": 4, "Orange": 4, "Unknown": 0})
        self.assertTrue(all(c.match_score is not None for c in candidates))
        self.assertTrue(all(c.match_score >= 0.60 for c in candidates))
        self.assertTrue(
            all(abs(float(c.descriptor.color_histogram.sum()) - 1.0) < 1e-5
                for c in candidates)
        )

    def test_weak_reference_match_returns_unknown(self) -> None:
        root = Path(__file__).resolve().parents[1]
        image_path = root / "data" / "input.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        apple_mask, orange_mask = build_color_masks(hsv)
        with tempfile.TemporaryDirectory() as directory:
            references_dir = Path(directory)
            cv2.imwrite(
                str(references_dir / "apple_reference.jpg"),
                image[162:298, 150:290],
            )
            cv2.imwrite(
                str(references_dir / "orange_reference.jpg"),
                image[464:606, 147:293],
            )
            references = load_reference_descriptors(references_dir)

        unknown = VisualDescriptor(
            color_histogram=np.zeros((18, 8), dtype=np.float32),
            aspect_ratio=1.0,
            circularity=0.8,
        )
        label, score = classify_by_references(unknown, references)

        self.assertEqual(label, "Unknown")
        self.assertLess(score, 0.60)


if __name__ == "__main__":
    unittest.main()
