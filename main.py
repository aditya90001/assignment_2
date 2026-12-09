import argparse
from pathlib import Path

import cv2

from src.matching import VisualDescriptor, load_reference_descriptors
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect fruit using a classical computer-vision pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "input.jpg",
        help="Path to the input image (default: data/input.jpg).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory for generated masks (default: outputs).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1200,
        help="Resize wider images to this width while preserving aspect ratio.",
    )
    parser.add_argument(
        "--references-dir",
        type=Path,
        help=(
            "Optional directory containing apple_reference.jpg and "
            "orange_reference.jpg; enables reference matching."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        references: dict[str, VisualDescriptor] | None = None
        if args.references_dir is not None:
            references = load_reference_descriptors(args.references_dir)
        result = run_pipeline(args.input, args.max_width, references)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            "apple_mask.png": result.apple_mask,
            "orange_mask.png": result.orange_mask,
            "annotated.jpg": result.annotated_image,
            "watershed_regions.png": result.watershed_visualization,
        }
        for filename, mask in outputs.items():
            output_path = args.output_dir / filename
            if not cv2.imwrite(str(output_path), mask):
                raise OSError(f"Could not write output image: {output_path}")
            print(f"Saved {output_path}")

        height, width = result.image.shape[:2]
        print(f"Loaded {args.input} ({width}x{height})")
        print(
            f"Duplicate suppression: "
            f"{result.proposed_candidate_count - len(result.candidates)} "
            "candidate(s) removed (IoU > 0.50)"
        )
        if references is None:
            print("Classification: saturated-pixel HSV hue voting")
        else:
            print(
                "Classification: weighted reference match "
                "(65% colour histogram, 35% geometry; threshold 0.60)"
            )
        counts = {"Apple": 0, "Orange": 0, "Unknown": 0}
        for index, candidate in enumerate(result.candidates, start=1):
            counts[candidate.label] += 1
            match_text = (
                f" match_score={candidate.match_score:.2f}"
                if candidate.match_score is not None
                else ""
            )
            print(
                f"Candidate {index}: {candidate.label} "
                f"box=({candidate.x}, {candidate.y}, "
                f"{candidate.width}, {candidate.height}) "
                f"area={candidate.area:.0f} "
                f"perimeter={candidate.perimeter:.1f} "
                f"aspect={candidate.aspect_ratio:.2f} "
                f"circularity={candidate.circularity:.2f}{match_text}"
            )
        print(
            f"Counts: Apple={counts['Apple']}, Orange={counts['Orange']}, "
            f"Unknown={counts['Unknown']}"
        )
        print(
            f"Processing time: {result.processing_ms:.2f} ms "
            "(includes loading and image processing; excludes output writes)"
        )
        print(
            "Watershed is a classical heuristic; inspect its region image for "
            "missed splits or over-segmentation."
        )
        return 0
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
