# Classical CV Fruit Instance Detection

An explainable Python/OpenCV pipeline for proposing, separating, labelling, and
counting apple- and orange-coloured regions in one image. It uses classical
computer vision and handcrafted features only: **no pretrained detector, neural
network, vision-language model, or labelled training dataset**.

> **Fixture warning:** `data/input.jpg` is a synthetic test image, not a
> self-captured photograph. Its metrics only verify the implementation on
> generated shapes. Replace it with your own original fruit photo and manually
> checked ground truth before making assignment claims or submitting results.

## Pipeline

```text
Input photo
  -> validate/load, resize, denoise, convert BGR to HSV
  -> red/orange colour masks and morphological cleanup
  -> combined foreground candidates
  -> distance transform, foreground seeds, watershed instance splitting
  -> contour geometry and normalized HSV histogram descriptors
  -> hue voting (default) or optional reference matching
  -> IoU-based duplicate suppression
  -> labelled image, counts, masks, watershed visualization
  -> optional comparison with ground truth
```

## Project layout

| Path | Purpose |
|---|---|
| `main.py` | Run detection, report counts/runtime, save output images |
| `src/preprocess.py` | Validate/load, resize, denoise, convert the input |
| `src/proposals.py` | Build and clean red/orange HSV masks |
| `src/separation.py` | Split touching regions using distance-transform watershed |
| `src/detection.py` | Filter contours and calculate candidate features/labels |
| `src/matching.py` | Create descriptors and optionally match reference crops |
| `src/visualization.py` | IoU suppression and visualization helpers |
| `src/pipeline.py` | Shared per-image pipeline used by app and evaluator |
| `evaluate.py` | Evaluate detections against a ground-truth CSV |
| `evaluate_stress.py` | Run generated synthetic stress conditions |
| `data/input.jpg` | Current synthetic fixture; replace for assignment use |
| `data/ground_truth.csv` | Fixture annotations; replace for a real photo |
| `data/README.md` | Explains fixture status and how to replace the data |
| `outputs/` | Masks, annotations, watershed regions, evaluation reports |
| `tests/` | Unit and fixture-level tests |
| `requirements.txt` | OpenCV and NumPy dependencies |
| `ARCHITECTURE_PLAN.md` | Checkpoints, architecture, risks, completion status |

## Processing details

Current values are starting points tuned on the fixture, not universal fruit
definitions:

- Images wider than 1200 px are resized with aspect ratio preserved; Gaussian
  denoising uses a 5×5 kernel.
- Red HSV mask uses both `(0,55,45)`–`(10,255,255)` and
  `(170,55,45)`–`(179,255,255)` because red wraps around the hue boundary.
- Orange HSV mask uses `(10,60,45)`–`(27,255,255)`.
- Both masks use 5×5 morphological opening and closing.
- Candidate filtering uses area `max(100 px, 0.0005 × image area)` and aspect
  ratio 0.4–2.5. Candidate area, perimeter, aspect ratio, and circularity are
  recorded.
- Hue-voting classification requires at least 40% of saturated candidate pixels
  to support a class; otherwise the label is `Unknown`.
- Watershed uses a distance-transform seed threshold of 0.5 on the fixture.
  Tune this value per image and inspect the saved region visualization.
- Duplicate suppression removes boxes with IoU greater than 0.50, retaining the
  candidate with the stronger ranking score.

Lighting, fruit varieties, camera settings, fruit overlap, and background
colours affect these rules. In particular, similar-coloured backgrounds may be
included in the foreground mask.

## Setup and run

Use Python 3.11 or newer. From the project root:

```powershell
python -m pip install -r requirements.txt
python main.py
```

Choose a different image or output folder:

```powershell
python main.py --input data\my_fruit_photo.jpg --output-dir outputs
```

The program reports candidate boxes, class counts, how many duplicates were
removed, and processing time. Runtime includes image loading and processing
through annotation, measured with `time.perf_counter()`; it excludes writing
output files and will vary by machine.

Default outputs under `outputs/`:

- `apple_mask.png` and `orange_mask.png` — intermediate HSV masks.
- `watershed_regions.png` — coloured watershed regions and boundaries.
- `annotated.jpg` — final boxes, labels, and per-class counts.
- `evaluation.json` and `stress_evaluation.json` — created by the evaluation
  commands below.

## Optional reference matching

Hue voting is the default. If it is unreliable on your captured image, prepare
one tightly cropped reference per class:

```text
references/
├── apple_reference.jpg
└── orange_reference.jpg
```

Run:

```powershell
python main.py --references-dir references
```

The matcher compares L1-normalized 18×8 hue/saturation histograms and geometry
(aspect ratio and circularity). Its score combines colour similarity (65%) and
geometry similarity (35%); scores below `0.60` become `Unknown`. A match score
is **not** a calibrated probability. These crops are manually supplied
run-time examples, not training data. If a reference is missing or unreadable,
the program reports an error instead of silently changing modes. Hu moments and
HOG are not included because the current fixture did not show a need for them.

## Evaluation

Run the one-image ground-truth evaluation:

```powershell
python evaluate.py
```

Optional paths:

```powershell
python evaluate.py --input data\my_fruit_photo.jpg `
  --ground-truth data\ground_truth.csv --output outputs\evaluation.json
```

The evaluator uses one-to-one matching: a prediction is a true positive only
when its class is correct and its box has IoU ≥ 0.50 with an unmatched
ground-truth box.

- **TP:** correct class and valid IoU match.
- **FP:** prediction has no valid unmatched same-class ground-truth match.
- **FN:** ground-truth object has no valid prediction.
- **Precision:** `TP / (TP + FP)`.
- **Recall:** `TP / (TP + FN)`.
- **F1:** `2 × precision × recall / (precision + recall)`.
- **Count error:** `|predicted count − actual count|`.
- **Runtime:** milliseconds from image loading through processing and
  annotation; output writes are excluded.

Results are reported overall and per class. If a precision, recall, or F1
denominator is zero, the evaluator writes `0.0` explicitly. The JSON report is
saved to `outputs/evaluation.json`.

### Current fixture measurements

One standalone run of `python evaluate.py` on the synthetic fixture reported:

| Result | Value |
|---|---:|
| Apple | 4 TP, 0 FP, 0 FN |
| Orange | 4 TP, 0 FP, 0 FN |
| Overall precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| Predicted / actual count | 8 / 8 |
| Absolute count error | 0 |
| Runtime for that run | 687.12 ms |

This perfect score is against the generated shapes' known coordinates, not
manually annotated real fruit. Runtime is one measurement, not a benchmark.

### Synthetic stress checks

Run:

```powershell
python evaluate_stress.py
```

This writes `outputs/stress_evaluation.json`. One run produced:

| Generated condition | TP / FP / FN | F1 | Count error |
|---|---:|---:|---:|
| Separated-fruit crop | 2 / 0 / 0 | 1.000 | 0 |
| Separated fruit and touching pairs | 8 / 0 / 0 | 1.000 | 0 |
| Mild brightness change | 8 / 0 / 0 | 1.000 | 0 |
| Added soft synthetic shadows | 8 / 0 / 0 | 1.000 | 0 |
| 85% scale | 8 / 0 / 0 | 1.000 | 0 |
| 90-degree rotation | 8 / 0 / 0 | 1.000 | 0 |
| Orange-like background | 0 / 1 / 8 | 0.000 | 7 |

The orange-like background test fails because the colour mask includes the
background. These checks are generated from the same synthetic fixture; they
are not evidence of robustness to real fruit or arbitrary scenes.

## Risks and mitigations

| Risk | Mitigation or limitation |
|---|---|
| Red hue wraps around the HSV boundary | Use two red hue intervals. |
| Thresholds vary with lighting, fruit, and background | Tune on the actual photo; the similar-colour background test remains a known failure. |
| Touching fruits merge | Use watershed and inspect its saved region visualization. |
| Watershed misses a split or over-segments | Tune the seed threshold per image; do not assume one value generalizes. |
| Similar colours cause wrong labels | Combine colour and geometry, optionally use references, and allow `Unknown`; proposal masks can still fail on similar backgrounds. |
| Duplicate boxes overlap | Apply IoU suppression and keep the stronger candidate. |
| Performance claims exceed evidence | Report only measured values and clearly state whether the input is synthetic or real. |

## Tests

Run:

```powershell
python -m unittest discover -s tests -v
```

The test suite covers image validation/resizing, red hue wrap-around,
background rejection, candidate geometry and labels, watershed matching against
all eight fixture boxes, duplicate suppression, reference matching,
wrong-class FP/FN handling, and zero-denominator metrics.

## Assignment submission checklist

1. Replace the synthetic `data/input.jpg` with an original, unedited photo
   containing 4–5 apples and 4–5 oranges.
2. Update `data/ground_truth.csv` with manually checked boxes for that image.
   The maximum box coordinates in this CSV are exclusive.
3. Run `python main.py` and `python evaluate.py`; inspect `outputs/annotated.jpg`
   and confirm the displayed labels/counts agree with the image.
4. Run the tests. Use `evaluate_stress.py` only for its documented synthetic
   fixture checks; it is not a real-photo evaluation.
5. Upload the real input image and its generated annotated output. Masks and
   watershed visualization are optional supporting images.
6. If uploading code to a form with a 10-file limit, include `main.py`, the
   `src/` modules it imports, `requirements.txt`, and this README.
7. Describe only the method and results you actually ran. If a form asks for a
   response “in your own words,” write that answer yourself rather than copying
   generated text.

The current fixture is **not** a self-captured photo, and its ground truth is
generated rather than manually annotated. The technical pipeline and repeatable
fixture checks are complete; the real-photo assignment requirement remains
pending until you replace the fixture and re-evaluate.

For the checkpoint-by-checkpoint build plan, see
[ARCHITECTURE_PLAN.md](./ARCHITECTURE_PLAN.md). For the data-file status, see
[data/README.md](./data/README.md).
