# Data folder

## Current files

- `input.jpg` is a **synthetic test fixture**, not a photograph of real fruit. It
  is 1024×768 and contains four red apple-like shapes and four orange-like
  shapes, including two touching pairs.
- `ground_truth.csv` records the generated shapes' intended classes and
  bounding boxes. The maximum coordinates are exclusive.

These files are useful for repeatable code tests only. Their perfect evaluation
scores do not represent real-fruit performance and must not be submitted as
results from a self-captured photo.

## Before assignment submission

1. Take an original photo with 4–5 apples and 4–5 oranges. Keep some fruit
   separate and arrange a few to touch; use a clear, contrasting background.
2. Replace `input.jpg` with that original photo.
3. Replace `ground_truth.csv` with manually checked class labels and boxes for
   the photo. Keep the CSV columns and exclusive maximum-coordinate convention.
4. From the project root, run `python main.py` and `python evaluate.py`. Inspect
   the annotated image and evaluation report; report only measured real-photo
   results. `evaluate_stress.py` is specifically for the current synthetic
   fixture and is not a real-photo evaluation tool.

The project uses classical OpenCV processing: HSV colour masks, morphology,
contours, distance transform, watershed, handcrafted descriptors, and optional
run-time reference crops. It uses no pretrained detector, neural network, or
labelled training dataset. See the [project README](../README.md) for setup,
commands, scoring, limitations, and submission guidance.
