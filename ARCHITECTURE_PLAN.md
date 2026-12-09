# Classical CV Fruit Instance Detection — Architecture and Build Plan

## 1. Goal

Build a small, explainable Python/OpenCV program that detects individual apples
and oranges in a photograph, labels each detected instance, draws bounding boxes,
and reports counts. The first required photo should contain approximately 4–5
apples and 4–5 oranges.

The solution uses classical image processing and handcrafted features only. It
does not use a neural network, pretrained detector, vision-language model, or
labelled training dataset. Any reference crops are optional run-time examples,
not training data.

## Implementation progress

- **Checkpoint 0:** A synthetic practice fixture and its ground-truth boxes are
  available under `data/`. They are not a self-captured photograph; replace
  them with a real photo and its manually checked ground truth before final
  assignment evaluation.
- **Checkpoints 1–2:** Implemented in `main.py` and `src/`. The command validates
  and loads the image, resizes while preserving aspect ratio, denoises and
  converts to HSV, creates red/orange masks, and saves both masks under
  `outputs/`. The masks were visually inspected on the synthetic fixture.
- **Checkpoint 3:** Implemented contour proposals from the union of both masks,
  broad area/aspect-ratio filtering, candidate geometry, saturated-pixel hue
  voting, `Unknown` fallback, and annotated output. On the synthetic fixture it
  produces six boxes (three Apple, three Orange): the two touching pairs each
  merge into one contour, while all four isolated shapes are boxed individually.
  The resulting undercount is documented and visible in `outputs/annotated.jpg`.
- **Checkpoint 4:** Implemented distance-transform seeds and watershed in
  `src/separation.py`. The marker visualization is saved to
  `outputs/watershed_regions.png`. A 0.4 seed threshold did not split the
  fixture's touching pairs, so the default was tuned to 0.5 after inspecting
  the distance profile. The resulting output has eight boxes (four per class);
  each matches one fixture ground-truth box at IoU ≥ 0.5. This setting is
  image-dependent and may over- or under-segment other images.
- **Checkpoint 5:** Candidates now have L1-normalized HSV histograms and
  geometry descriptors. Hue voting remains the default because it classifies
  the controlled fixture correctly; optional `--references-dir` matching
  combines colour similarity (65%) and geometry similarity (35%), with a 0.60
  `Unknown` threshold. Scores are labelled match scores, not probabilities.
  Reference crops are run-time examples only. Hu moments and HOG were not added
  because the current fixture did not demonstrate a need.
- **Checkpoint 6:** Added IoU suppression at 0.50, ranking overlapping
  candidates by their hue-vote or reference-match evidence score. Counts and
  annotations use only retained candidates. On the synthetic fixture, no boxes
  exceeded the overlap threshold and the final eight boxes had consistent
  labels/counts. Outputs include `annotated.jpg`, both masks, and
  `watershed_regions.png`.
- **Runtime:** `time.perf_counter()` measures from image loading through
  processing and annotation, excluding output-file writes. One fixture run took
  687.12 ms in a standalone evaluation; timings vary by machine and this is not
  a benchmark.
- **Checkpoint 7:** Added `evaluate.py` for one-to-one same-class matching at
  IoU ≥ 0.50 and per-class/overall precision, recall, F1, count error, and
  runtime. It saves `outputs/evaluation.json`. Added `evaluate_stress.py` to
  test the synthetic separated crop, touching pairs, brightness, generated
  shadows, scale, rotation, and similar-colour background; it saves
  `outputs/stress_evaluation.json`.
- **Fixture measurements:** The primary synthetic image produced TP=8, FP=0,
  FN=0, precision=1.000, recall=1.000, F1=1.000, and count error=0. The stress
  suite remained perfect for its separated/brightness/shadow/scale/rotation
  variants, but failed on the orange-like background (TP=0, FP=1, FN=8,
  count error=7). These generated-shape results are not real-fruit performance.
- **Validation:** Thirteen focused unit tests pass, covering input errors, resize,
  red hue wrap-around, background rejection, baseline touching-pair behavior,
  `Unknown` classification, watershed matching against all eight fixture
  ground-truth boxes, normalized reference matching, and weak-match rejection.
  Duplicate suppression, final counts, metric matching, wrong-class FP/FN
  handling, and zero-denominator behavior are covered. The reference CLI path
  was also run end-to-end with temporary crops from the same fixture, not an
  independent evaluation.
- **Assignment limitation:** The project still needs an original self-captured
  fruit photograph and manually recorded ground truth before final submission.

### Definition-of-done status

- **Verified on the synthetic fixture:** documented run/evaluation commands,
  annotated boxes and counts, saved masks and watershed visualization, touching
  instance test, one-to-one class/IoU evaluation, per-class metrics, runtime,
  and documented limitations.
- **Pending for assignment submission:** replace the generated `data/input.jpg`
  with an original self-captured photograph and replace the generated-coordinate
  `data/ground_truth.csv` with manually checked boxes; rerun the evaluations and
  report those actual results.

## 2. System architecture

```text
data/input.jpg
      |
      v
Image loading and validation
      |
      v
Preprocessing (resize, denoise, BGR -> HSV)
      |
      v
Foreground proposals (red + orange HSV masks, morphology)
      |
      v
Instance extraction (contours/components; watershed for touching fruit)
      |
      v
Candidate filtering and feature description
      |  HSV histogram, area, aspect ratio, circularity
      |  optional Hu moments / HOG
      v
Classification (hue rules first; optional reference matching; Unknown allowed)
      |
      v
Duplicate suppression (IoU)
      |
      v
Annotated image + masks + counts + runtime
```

### Component responsibilities

| Component | Responsibility | Main output |
|---|---|---|
| `main.py` | Parse input/options, orchestrate stages, report errors and results | Run summary |
| `src/preprocess.py` | Load, validate, resize, denoise, and convert the image | BGR and HSV images |
| `src/proposals.py` | Create red/orange masks, clean masks, form candidate regions | Masks and proposals |
| `src/separation.py` | Split touching foreground objects with distance transform and watershed | Instance regions |
| `src/descriptors.py` | Calculate normalized colour histogram and geometry; optional shape descriptors | Feature record per candidate |
| `src/matching.py` | Assign Apple, Orange, or Unknown using rules or reference similarity | Label and match score |
| `src/visualization.py` | Suppress duplicate boxes, annotate detections, save visual diagnostics | Output images and counts |

Keep the initial implementation simple. Add optional descriptors or reference
matching only when observed failures justify them.

## 3. Proposed repository layout

```text
classical-cv-object-detection/
├── data/
│   └── input.jpg                 # Original, unmodified photo
├── references/                   # Optional manually selected class crops
│   ├── apple_reference.jpg
│   └── orange_reference.jpg
├── outputs/
│   ├── annotated.jpg
│   ├── apple_mask.png
│   ├── orange_mask.png
│   └── watershed_regions.png     # When watershed is enabled
├── src/
│   ├── preprocess.py
│   ├── proposals.py
│   ├── separation.py
│   ├── descriptors.py
│   ├── matching.py
│   └── visualization.py
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

Create only modules that contain implemented functionality; do not add empty
placeholders. Keep generated outputs reproducible from the original input.

## 4. Step-by-step implementation checkpoints

### Checkpoint 0 — Define the experiment

**Work**
- Confirm the input is a self-captured photograph with all fruit visible.
- Use a plain, contrasting background and diffuse lighting where possible.
- Arrange some fruit separately and some touching to test both cases.
- Manually record each fruit's class and approximate bounding box as ground truth.
- Decide whether the first version will use hand-designed colour rules. Keep
  reference-crop matching as an optional improvement.

**Exit criteria**
- Original photo is saved as `data/input.jpg`.
- Ground-truth apple/orange counts and boxes are written down for evaluation.
- The project constraints and permitted methods are documented.

### Checkpoint 1 — Create a runnable project skeleton

**Work**
- Create the repository layout and `requirements.txt` with `opencv-python` and
  `numpy` (add Matplotlib only if it is actually used).
- Add input-path validation and create the output directory from the program.
- Implement image loading; fail clearly if the input cannot be read.

**Exit criteria**
- Dependencies install in the selected Python environment.
- Running the entry point on the input loads the image or reports a clear error.
- No detector/model or training dependency is introduced.

### Checkpoint 2 — Build and inspect colour proposals

**Work**
- Resize while preserving aspect ratio if needed; denoise and convert BGR to HSV.
- Create a red mask using two hue intervals to handle HSV hue wrap-around.
- Create an orange mask with an approximate interval.
- Apply morphological opening to remove small noise and closing to fill small gaps.
- Save both masks; inspect them and tune thresholds to the actual photograph.

**Exit criteria**
- Both masks are saved and visibly cover the intended fruit pixels.
- Threshold choices and their image-specific limitations are recorded.
- Grey/dark regions and obvious background noise are mostly excluded.

### Checkpoint 3 — Produce baseline candidate boxes and labels

**Work**
- Combine masks for proposal extraction so the same region is not processed twice.
- Find external contours or connected components and calculate area, perimeter,
  bounding box, aspect ratio, and circularity.
- Use permissive, image-resolution-aware filtering to reject obvious noise.
- Classify candidates initially with saturated-pixel hue voting; return `Unknown`
  when the evidence is weak.
- Draw labels and boxes and print class counts.

**Exit criteria**
- Each separated visible fruit has one candidate box in the baseline output.
- Saved annotated output is readable and counts agree with the number of labels.
- False positives and missed detections are noted rather than hidden by editing.
- Baseline limitations, especially touching fruit, are documented.

### Checkpoint 4 — Separate touching instances

**Work**
- Build a foreground mask and compute its distance transform.
- Derive foreground seeds from distance peaks and apply watershed.
- Save or inspect a marker/region visualization before accepting the split.
- Convert watershed regions into candidate instances and filter boundary/noise regions.

**Exit criteria**
- Touching fruit that has distinct visible peaks is represented as separate boxes.
- Separated fruit remains one instance each; watershed has not introduced obvious
  over-segmentation.
- Cases that cannot be separated from the image are recorded as limitations.

### Checkpoint 5 — Improve class decisions only if required

**Work**
- Use normalized HSV histograms and geometry together; do not rely on circularity
  alone to distinguish apples from oranges.
- If colour voting is unreliable, select one clear reference crop per class and
  compare each candidate using the same histogram and shape descriptors.
- Start with a weighted colour/shape similarity score, tune it using the test
  photograph, and use an `Unknown` threshold for weak matches.
- Add Hu moments or HOG only if tests demonstrate a specific need.

**Exit criteria**
- Classification decisions are inspectable and produce Apple, Orange, or Unknown.
- A score is described as a match score, not a probability.
- The README explains any reference crops are run-time examples, not a trained model.
- The final method matches what was actually implemented.

### Checkpoint 6 — Deduplicate and finalize outputs

**Work**
- Apply IoU-based duplicate suppression when proposals overlap; retain the
  strongest candidate.
- Draw one final box and label per retained instance and calculate counts from
  those retained detections.
- Save `annotated.jpg` and useful intermediate masks/regions.
- Measure one-image processing time with `time.perf_counter()`.

**Exit criteria**
- No obvious duplicate boxes remain.
- Count totals equal the number of final boxes and labels.
- Output files are saved in the documented paths and runtime is measured.

### Checkpoint 7 — Evaluate and package the submission

**Work**
- Match predictions to the manually recorded ground truth using class agreement
  and IoU ≥ 0.5.
- Calculate precision, recall, F1-score, absolute count error, and runtime.
- Test normal/separated fruit, touching or partially overlapping fruit, mild
  shadows/brightness changes, scale/orientation changes, and similar-colour
  backgrounds where available.
- Document measured values, failure cases, run command, dependencies, and the
  no-model/no-training constraint in `README.md`.
- Include the original input and final annotated output, subject to ownership
  and privacy requirements.

**Exit criteria**
- Metrics and counts come from the actual run; none are invented.
- The output image visually agrees with the reported counts.
- README instructions reproduce the outputs from the original image.
- Code and required image files are ready for repository or form submission.

## 5. Evaluation definitions

- **True positive (TP):** predicted class is correct and predicted box has IoU
  ≥ 0.5 with a ground-truth box.
- **False positive (FP):** prediction has no valid unmatched ground-truth match.
- **False negative (FN):** a ground-truth object has no valid prediction.
- **Precision:** `TP / (TP + FP)`
- **Recall:** `TP / (TP + FN)`
- **F1-score:** `2 × precision × recall / (precision + recall)`
- **Count error:** `|predicted count − actual count|`
- **Runtime:** milliseconds to process one image.

Record per-class results where practical. The evaluator writes zero for a metric
whose denominator is zero, and documents this convention in `README.md`.

## 6. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Red hue wraps around the HSV boundary | Use two red hue intervals |
| Thresholds change with lighting, fruit colour, or background | Tune on the captured image and document the limitation |
| Touching fruits merge into one contour | Add and inspect watershed instance separation |
| Watershed splits one fruit or fails to split a pair | Tune seeds and inspect marker/region visualization |
| Similar colours cause incorrect class labels | Combine colour with shape; use references or `Unknown` when uncertain |
| Multiple proposals yield duplicate boxes | Apply IoU-based suppression |
| Claims overstate performance | Report only measured counts, metrics, and runtime, including failure examples |

## 7. Definition of done

- The project runs from a documented command using the original input.
- It produces an annotated image, class counts, and useful intermediate masks.
- Individual instances are boxed; touching-instance behavior is tested.
- Evaluation is compared against manually recorded ground truth.
- README accurately describes the classical pipeline, measured results, and
  limitations without claiming general robustness from one controlled image.
