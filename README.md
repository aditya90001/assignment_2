# Classical CV Fruit Object Detection

This project builds an explainable apple/orange proposal pipeline using Python,
OpenCV, and NumPy. It uses no pretrained detector, neural network, or labelled
training data.

## Current checkpoint

The current implementation covers:

- Input path validation and image loading.
- Optional width-limited resizing that preserves aspect ratio.
- Gaussian denoising and BGR-to-HSV conversion.
- Red masks using two hue ranges because red wraps around the HSV hue boundary.
- An approximate orange hue range.
- Morphological opening and closing; both masks are saved for inspection.
- Combined-mask contour proposals, broad area/aspect-ratio filtering, and
  per-candidate area, perimeter, aspect ratio, and circularity measurements.
- Saturated-pixel hue voting with an `Unknown` label when colour evidence is weak.
- Normalized HSV histogram plus geometry descriptors, available for optional
  run-time reference matching.
- IoU-based duplicate suppression that keeps the candidate with the stronger
  classification evidence.
- An annotated output with bounding boxes, labels, and candidate counts.

The HSV intervals are starting values from the project guide, not universal fruit
thresholds. Lighting, fruit varieties, camera settings, and background colours
can change the result. Inspect and tune the masks against the intended image.

The checked-in `data/input.jpg` is a synthetic test fixture, not a photograph of
real fruit. It is suitable for exercising the code only. Replace it with an
original self-captured photograph and record that photo's ground truth before
making assignment claims or reporting evaluation results.

## Setup

Use Python 3.11 or newer, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run from the project root:

```powershell
python main.py
```

Specify another image or output directory:

```powershell
python main.py --input data\input.jpg --output-dir outputs
```

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The program writes `apple_mask.png` and `orange_mask.png` to `outputs/` by
default, plus `annotated.jpg` with final candidate boxes and counts and
`watershed_regions.png` for instance-separation inspection.

Duplicate suppression uses IoU > 0.50 and ranks candidates by their hue-vote
strength or reference match score. Counts and annotations are generated only
after suppression. Each run also prints processing time measured with
`time.perf_counter()`; it includes image loading and processing through
annotation, but excludes writing output files. Runtime varies by machine.

## Optional reference matching

Hue voting remains the default because it labels the current synthetic fixture
consistently. If hue voting is unreliable on the photograph you capture, prepare
one tightly cropped example of each class and put them in a `references/`
directory:

```text
references/
├── apple_reference.jpg
└── orange_reference.jpg
```

Then run:

```powershell
python main.py --references-dir references
```

Each candidate and reference uses an L1-normalized 18-by-8 hue/saturation
histogram plus aspect ratio and circularity. The match score combines colour
similarity (65%) and geometry similarity (35%); scores below `0.60` are labelled
`Unknown`. A match score is not a calibrated probability. These crops are
manually supplied run-time examples, not a labelled training dataset and not a
trained model. The printed and annotated outputs show match scores when this
mode is selected. If either reference image is missing or unreadable, the
program reports an error instead of silently switching classification methods.

The fixture reference-mode test uses crops from the same synthetic image, so it
only verifies the code path and must not be treated as independent evaluation.
Hu moments and HOG are not included because the current fixture does not show a
need for those more complex descriptors.

## Watershed fixture result

The current synthetic fixture has four isolated shapes and two touching pairs.
With watershed enabled, the pipeline produces eight candidate boxes: four
labelled Apple and four Orange. The ground-truth test confirms each rendered
instance has a same-class box with IoU ≥ 0.5, and the saved region visualization
shows the watershed boundaries. The seed threshold is image-dependent; this
fixture uses 0.5, and other images may need tuning. Low-contrast touching fruit
can still merge, while poor seeds can over-segment an object.

These results describe only the synthetic fixture, not real-fruit detection
performance.

On one current fixture run, duplicate suppression removed zero candidates and
the program reported eight final boxes (four per class).

## Evaluation

Run the reproducible ground-truth evaluation:

```powershell
python evaluate.py
```

The evaluator uses one-to-one class-matched box assignments at IoU ≥ 0.50 and
writes `outputs/evaluation.json`. Precision, recall, and F1 use a value of `0.0`
when their denominator is zero. Count error is the absolute difference between
the number of predictions and ground-truth objects.

- **TP:** class matches and box IoU ≥ 0.50 for an unmatched ground-truth box.
- **FP:** prediction has no valid unmatched same-class ground-truth match.
- **FN:** ground-truth object has no valid prediction.
- **Precision:** `TP / (TP + FP)`.
- **Recall:** `TP / (TP + FN)`.
- **F1:** `2 × precision × recall / (precision + recall)`.

The report includes overall and per-class counts and metrics. Runtime is
measured in milliseconds by the shared pipeline, including image loading and
processing but excluding output-file writes.

On the current synthetic fixture, one evaluation run measured:

| Result | Value |
|---|---:|
| Apple | 4 TP, 0 FP, 0 FN |
| Orange | 4 TP, 0 FP, 0 FN |
| Overall precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| Predicted / actual count | 8 / 8 |
| Absolute count error | 0 |
| Processing runtime | 687.12 ms |

Runtime varies by machine and run. This perfect score is against the generated
shapes' known coordinates, not manually annotated real fruit.

Run additional deterministic synthetic-condition checks:

```powershell
python evaluate_stress.py
```

This writes `outputs/stress_evaluation.json`. Results from one run:

| Synthetic condition | TP / FP / FN | F1 | Count error |
|---|---:|---:|---:|
| Separated crop | 2 / 0 / 0 | 1.000 | 0 |
| Separated and touching fruit | 8 / 0 / 0 | 1.000 | 0 |
| Mild brightness change | 8 / 0 / 0 | 1.000 | 0 |
| Added soft synthetic shadows | 8 / 0 / 0 | 1.000 | 0 |
| 85% scale | 8 / 0 / 0 | 1.000 | 0 |
| 90-degree rotation | 8 / 0 / 0 | 1.000 | 0 |
| Orange-like background | 0 / 1 / 8 | 0.000 | 7 |

The similar-colour background case fails because colour segmentation includes
the background. All stress conditions are generated from the same synthetic
fixture; they are code-path checks, not evidence of robustness to real lighting,
shadows, fruit, or backgrounds.

| Risk | Mitigation / current limitation |
|---|---|
| Red hue wraps at the HSV boundary | Use two red hue intervals. |
| Thresholds vary with lighting, fruit, and background | Tune on the actual photo; the stress test shows similar-colour backgrounds remain a failure. |
| Touching fruits merge | Use watershed and inspect its saved region visualization. |
| Watershed can miss splits or over-segment | Tune seed threshold per image; do not assume one setting generalizes. |
| Similar colours confuse classes | Combine colour and geometry, use optional reference crops, and allow `Unknown`; similar backgrounds can still defeat proposals. |
| Duplicate proposals overlap | Suppress boxes using IoU and retain the strongest candidate. |
| Results may be overstated | Report measured values and fixture/real-photo status explicitly. |

## Submission status

The code, dependencies, commands, synthetic input, annotated output, masks,
watershed visualization, and evaluation reports are packaged in this workspace.
The current `data/input.jpg` is synthetic, so it does not meet the assignment's
self-captured-photograph requirement. Before final submission, replace it with
an original photo, record that photo's ground-truth boxes in
`data/ground_truth.csv`, rerun both evaluation commands, and update any results
using those actual measurements. The project uses no pretrained detector,
neural network, or labelled training dataset.

Definition of done is complete for the synthetic implementation and its
repeatable checks. It is not complete for the assignment's real-photo
requirement until the self-captured input and manually checked ground truth
replace the synthetic fixture.
#   a s s i g n m e n t _ 2  
 