# Lung Cancer Prediction — My First CNN (Deep Learning) Project

A 4-class lung cancer image classification project built from scratch with a
Convolutional Neural Network (CNN) in TensorFlow/Keras. The model classifies a
lung CT-scan image as **adenocarcinoma**, **large cell carcinoma**, **normal**,
or **squamous cell carcinoma**.

> **This is my first Deep Learning / CNN project.** I built it to learn the
> complete workflow end to end: exploring a messy real dataset, preprocessing
> images into arrays, designing a CNN, training it, reading the training
> curves, and — most importantly — debugging why validation accuracy stayed
> stuck. Several things broke along the way; this README documents what broke,
> how I checked it, and what I tried to fix it, including the attempts that
> did **not** work.
>
> ⚠️ **Educational project only. This is not a medical diagnostic tool** and
> must not be used for any clinical decision.

---

## Table of Contents

- [Project Overview](#project-overview)
- [What I Learned (First-CNN Takeaways)](#what-i-learned-first-cnn-takeaways)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Notebooks Walkthrough](#notebooks-walkthrough)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Model Architecture](#model-architecture)
- [Training Setup](#training-setup)
- [Results](#results)
- [Problems Encountered, How I Checked Them, and What I Tried](#problems-encountered-how-i-checked-them-and-what-i-tried)
- [Experiments That Did Not Beat the Baseline](#experiments-that-did-not-beat-the-baseline)
- [How to Run](#how-to-run)
- [Limitations and Future Work](#limitations-and-future-work)

---

## Project Overview

| Item | Detail |
| --- | --- |
| Task | Multi-class image classification (4 classes) |
| Input | Grayscale CT-scan image, resized/padded to `128 × 128 × 1` |
| Model | 3-block CNN trained from scratch (no pretrained weights) |
| Framework | TensorFlow / Keras, NumPy, Pillow, scikit-learn |
| Total images | 1,000 (train 613 · valid 72 · test 315) |
| Best test accuracy | **53.65%** in the saved training run (~51% in a second run; random guessing = 25%) |
| Parameters | 4,288,516 total (4,288,068 trainable) |

The headline result is also the main lesson of the project: the model learned
to separate **normal vs. cancer** very well, but it struggled to tell the three
cancer subtypes apart. Getting from ~99% training accuracy down to an honest
~54% test accuracy — and understanding *why* — taught me more than the accuracy
number itself.

## What I Learned (First-CNN Takeaways)

- A CNN pipeline is mostly data work: folder layouts, inconsistent image
  sizes/modes, and label mapping caused more trouble than the network itself.
- `model.summary()` output shapes must be checked layer by layer before
  training (padding choice alone changed the Flatten size from 32,768 to
  25,088).
- Loss and labels must match: integer labels (`0–3`) pair with
  `sparse_categorical_crossentropy`; one-hot labels pair with
  `categorical_crossentropy`.
- Batch Normalization has a `momentum` setting that matters a lot on small
  datasets — the default silently broke validation here (see Problem 8).
- Where you place Dropout matters: dropout before BatchNorm broke validation
  in my experiments (see Problem 9).
- Training accuracy near 100% with much lower validation/test accuracy is the
  classic signature of overfitting — especially with only 613 training images
  and a 4.19M-parameter Dense head.
- A confusion matrix and per-class classification report show *which* classes
  the model confuses. Here they revealed one dominant failure mode: the model
  over-predicts "large cell carcinoma" for the other cancer types.
- Saved notebook outputs can disagree with the text around them (two runs gave
  ~51% vs. 53.65%). Recording which run produced which number matters.

## Dataset

- Raw dataset: `lungCancer Dataset.zip` (~124 MB, git-ignored) which extracts
  to `Data/` with predefined `train` / `valid` / `test` splits.
- Images are PNG (plus a few JPG in `train/normal`); 1,000 images in total.
- The four classes:

  1. **Adenocarcinoma** — cancer starting in mucus-producing gland cells,
     usually in the outer areas of the lung; the most common type of
     non-small-cell lung cancer.
  2. **Large cell carcinoma** — a less common, fast-growing cancer made of
     large, abnormal cells that can appear anywhere in the lung.
  3. **Normal** — healthy, unmutated cells with regular size, shape, and
     orderly growth patterns.
  4. **Squamous cell carcinoma** — cancer starting in flat cells lining the
     airways, typically near the center of the lung and strongly linked to
     smoking.

### Class distribution

| Split | Adenocarcinoma | Large cell carcinoma | Normal | Squamous cell carcinoma | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 195 | 115 | 148 | 155 | 613 |
| Valid | 23 | 21 | 13 | 15 | 72 |
| Test | 120 | 51 | 54 | 90 | 315 |

Notes I took from these counts:

- The training set is **imbalanced** (195 adenocarcinoma vs. 115 large cell
  carcinoma), and the test set has a different class mix again — one reason
  validation and test accuracy differ.
- The validation set is very small (72 images, only 13 "normal"), so a single
  image is worth ~1.4 percentage points of validation accuracy. Validation
  numbers from this split are noisy.
- In `train`/`valid`, the raw folder names carried extra suffixes
  (e.g. `adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib`), while `test` already
  used short names. I standardized them (see Problem 2).

## Project Structure

```text
Lung Cancer Prediction/
├── Data/                              # Raw dataset (from lungCancer Dataset.zip)
│   ├── train/  valid/  test/          #   each with the 4 class folders
├── Processed_Data/                    # Intermediate step: all images converted
│   ├── train/  valid/  test/          #   to RGB 128×128 PNGs (1,000 files)
├── Processed_Arrays/                  # Final arrays actually fed to the CNN
│   ├── X_train.npy  y_train.npy       #   (613, 128, 128, 1) float32 in [0, 1]
│   ├── X_valid.npy  y_valid.npy       #   (72, 128, 128, 1)
│   ├── X_test.npy   y_test.npy        #   (315, 128, 128, 1)
│   └── classes.npy                    #   ['adenocarcinoma', 'large.cell.carcinoma',
│                                      #    'normal', 'squamous.cell.carcinoma']
├── notebooks/
│   ├── 01_Dataset_exploration.ipynb        # EDA + preprocessing → .npy arrays
│   └── Lung_Cancer_CNN_Model_Training (1).ipynb  # CNN training + evaluation
├── lungCancer Dataset.zip             # Raw dataset archive (git-ignored)
├── Processed_Arrays.zip               # Zipped arrays for Colab (git-ignored)
└── .gitignore
```

There is currently **no saved model file** (`.keras`/`.h5`), **no
`requirements.txt`**, and no standalone `.py` script — everything lives in the
two notebooks. See [Limitations](#limitations-and-future-work).

## Notebooks Walkthrough

### 1. `notebooks/01_Dataset_exploration.ipynb` (run locally, Windows/Anaconda)

1. Imports (`os`, NumPy, pandas, matplotlib, seaborn, PIL, `Counter`).
2. Extracts `lungCancer Dataset.zip` into the project folder and prints the
   folder tree to confirm `Data/train|valid|test` exist.
3. Counts images per class per split with `os.listdir` — this is where the
   class imbalance and the long `train`/`valid` folder names showed up.
4. Renames the long train/valid class folders to the short standard names.
5. Displays one image per class in a 2×2 grid; then (because the first
   large-cell image showed no visible cancer cells) samples 8 random
   large-cell images to look again.
6. Inspects raw image properties: sizes like `(423, 213)`, `(437, 258)` and
   mode `RGBA` — i.e. images are **not** a uniform size or mode.
7. Tests preprocessing on a single image: convert to RGB/grayscale, pad to
   128×128, and normalize pixels by /255 (0–255 → 0–1).
8. First full preprocessing pass: writes RGB 128×128 PNGs to
   `Processed_Data/` (1,000 images).
9. Final array-building pass (`load_images`): loads from the original `Data/`,
   converts each image to grayscale (`"L"`), pads to 128×128 with black,
   normalizes by /255, reshapes to `(-1, 128, 128, 1)`, labels 0–3 by class
   index, and saves `X_*.npy` / `y_*.npy` / `classes.npy` to
   `Processed_Arrays/`, then zips them to `Processed_Arrays.zip`.
10. Verifies shapes, dtype (`float32`), pixel range (0.0–1.0), and per-split
    class counts; visualizes one processed image per class.

### 2. `notebooks/Lung_Cancer_CNN_Model_Training (1).ipynb` (run on Google Colab)

1. Extracts `Processed_Arrays.zip` from `/content/` and loads the `.npy`
   arrays; prints shapes, pixel range, and class names.
2. Builds the 3-block CNN (architecture table below), prints
   `model.summary()`, and compiles with Adam + sparse categorical
   cross-entropy.
3. Defines `EarlyStopping` and `ReduceLROnPlateau` callbacks and trains for up
   to 50 epochs (batch size 32 → 20 steps/epoch). Training stopped at epoch 32
   and restored the best weights (epoch 17).
4. Plots training/validation loss and accuracy curves.
5. Evaluates on the test set: `model.evaluate`, `model.predict`, and a
   scikit-learn `classification_report` + confusion matrix.
6. Sanity-checks: compares pixel mean/std across train/valid/test, and
   re-evaluates on the training set (99.84% train accuracy vs. 53.65% test —
   the overfitting check).
7. Conclusion cell: what worked, what didn't (the experiment table), and
   future work.

## Preprocessing Pipeline

Final pipeline (what produced the `.npy` arrays the CNN trained on), applied
identically to train/valid/test:

```python
img = Image.open(path).convert("L")                  # grayscale (1 channel)
img = ImageOps.pad(img, (128, 128), color=0)         # fit 128×128, keep aspect ratio, black borders
arr = np.array(img, dtype=np.float32) / 255.0        # normalize 0–255 → 0.0–1.0
arr = arr.reshape(-1, 128, 128, 1)                   # add channel dim for the CNN
# label = index in ["adenocarcinoma", "large.cell.carcinoma",
#                   "normal", "squamous.cell.carcinoma"]  → 0..3
```

Decisions worth recording:

- **Pad, don't stretch.** I first tested plain `resize((128, 128))` on one
  image. Because the raw images are non-square (e.g. 423×213), resizing would
  distort anatomy. The final pipeline uses `ImageOps.pad`, which preserves
  aspect ratio and fills the remainder with black.
- **Grayscale, 1 channel.** CT scans carry no colour information, so the
  final arrays are `(128, 128, 1)`. (The intermediate `Processed_Data/` PNGs
  are RGB — see Problem 5.)
- **Normalize by /255** and store as `float32`. Verified on the full training
  array: min 0.0, max 1.0.
- **Preprocessing stayed consistent across splits.** I later compared pixel
  mean/std per split (train 0.228/0.270, valid 0.211/0.241, test 0.189/0.242)
  to rule out a preprocessing mismatch as the cause of the val–test gap
  (see Problem 10).

## Model Architecture

A 3-block CNN for `128 × 128 × 1` grayscale input, 4-class softmax output:

| Stage | Layer | Configuration | Output shape |
| --- | --- | --- | --- |
| Input | Image | Grayscale | `128 × 128 × 1` |
| Block 1 | Conv2D | 32 filters, `3×3`, `padding='same'`, ReLU | `128 × 128 × 32` |
| Block 1 | MaxPooling2D | `2×2`, stride 2 | `64 × 64 × 32` |
| Block 1 | BatchNormalization | `momentum=0.9` | `64 × 64 × 32` |
| Block 2 | Conv2D | 64 filters, `3×3`, `padding='same'`, ReLU | `64 × 64 × 64` |
| Block 2 | MaxPooling2D | `2×2`, stride 2 | `32 × 32 × 64` |
| Block 2 | BatchNormalization | `momentum=0.9` | `32 × 32 × 64` |
| Block 3 | Conv2D | 128 filters, `3×3`, `padding='same'`, ReLU | `32 × 32 × 128` |
| Block 3 | MaxPooling2D | `2×2`, stride 2 | `16 × 16 × 128` |
| Block 3 | BatchNormalization | `momentum=0.9` | `16 × 16 × 128` |
| Head | Flatten | 3D → 1D | `32,768` |
| Head | Dense + Dropout | 128 units, ReLU, Dropout `0.5` | `128` |
| Output | Dense | 4 units, softmax | `4` |

- **Parameters:** 4,288,516 total · 4,288,068 trainable · 448 non-trainable
  (BatchNorm running statistics). Note that the Flatten→Dense(128) layer alone
  holds 4,194,432 parameters — over 97% of the model — which is a big head for
  613 training images and part of the overfitting story.
- **Padding note:** shapes above assume `padding='same'`. With `valid`
  padding, Flatten would shrink to `14 × 14 × 128 = 25,088`.
- **Alternative left in the notebook (commented out):** the same architecture
  with `kernel_regularizer=l2(0.001)` on the Dense(128) layer. It scored 49%
  test accuracy, so the plain version was kept (see Experiments).

## Training Setup

| Setting | Value (as run in the saved notebook) |
| --- | --- |
| Optimizer | Adam, `learning_rate=0.0001` |
| Loss | `sparse_categorical_crossentropy` (integer labels 0–3) |
| Metric | `accuracy` |
| Epochs | up to 50 — **early stopping ended training at epoch 32** |
| Batch size | 32 (≈20 steps/epoch on 613 images) |
| EarlyStopping | `monitor='val_loss', patience=15, start_from_epoch=10, restore_best_weights=True` |
| ReduceLROnPlateau | `monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001` |
| Best weights | Restored from **epoch 17** |

Training-curve behaviour in the saved run: epoch 1 already reached 98.2%
training / 80.6% validation accuracy; validation accuracy then plateaued at
75.0–77.8% for the remaining epochs while validation loss crept up
(0.64 → 0.78) — the visual signature of overfitting in the loss/accuracy
plots. One inconsistency to be aware of: the notebook's markdown describes
`EarlyStopping` patience 8 / `ReduceLROnPlateau` patience 4 and mentions a
`ModelCheckpoint` callback, but the code that actually ran uses patience 15/5
and no checkpoint callback. The code (and the run log) is what produced the
results below.

## Results

Saved run (`Lung_Cancer_CNN_Model_Training (1).ipynb`, test set, 315 images):

- **Test accuracy: 53.65%** (test loss 1.7052) — vs. 25% for random guessing
  across 4 classes.
- **Train accuracy: 99.84%** (loss 0.0075) — the ~46-point train–test gap is
  severe overfitting.
- A second run recorded in the notebook conclusion reproduced ~51% test
  accuracy with slightly different per-class numbers, so expect roughly
  **51–54%** depending on the run.

Per-class report (saved run):

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Adenocarcinoma | 0.56 | 0.41 | 0.47 | 120 |
| Large cell carcinoma | 0.34 | 1.00 | 0.51 | 51 |
| Normal | 0.91 | 0.96 | 0.94 | 54 |
| Squamous cell carcinoma | 0.77 | 0.19 | 0.30 | 90 |
| **Accuracy** | | | **0.54** | **315** |

Confusion matrix (rows = true label, columns = predicted, class order as above):

```text
[[49 62  4  5]
 [ 0 51  0  0]
 [ 2  0 52  0]
 [37 35  1 17]]
```

How to read this (my interpretation while debugging):

- **Normal vs. cancer works.** 52 of 54 normal images are correct, and only 2
  normal images are called cancer. The model clearly learned "healthy vs.
  diseased".
- **Large cell carcinoma is the model's default answer for cancer.** Every
  true large-cell image is caught (recall 1.00), but 62 adenocarcinoma and 35
  squamous images are also predicted as large cell — hence its low precision
  (0.34). The model over-predicts this class.
- **Squamous cell carcinoma is the weakest class:** only 17 of 90 correct
  (recall 0.19); most are misread as adenocarcinoma (37) or large cell (35).
- **Adenocarcinoma** sits in between: 49 of 120 correct (recall 0.41), with 62
  lost to large cell carcinoma.

In short: the from-scratch CNN learned the coarse normal-vs-cancer boundary
but not the finer subtype boundaries on 613 training images.

## Problems Encountered, How I Checked Them, and What I Tried

This is the honest debugging log for my first CNN. "Checked" means the
notebook cell/output where I verified it; "fix tried" includes attempts that
failed and were reverted.

### Problem 1 — Environment switch: Colab snippets vs. local Windows paths

- **What happened:** The exploration notebook started life as a Colab notebook
  (an upload-and-unzip snippet using `google.colab.files`, `/content/...`
  paths). That code could not run on my Windows/Anaconda setup, and the
  training notebook expects `Processed_Arrays.zip` under `/content/` (and
  extracts to a misspelled `/content/Processes_Arrays` folder).
- **How I checked:** Printed the extracted folder tree and the dataset path
  after unzipping locally; listed the extracted `.npy` files in Colab.
- **Fix tried:** Rewrote extraction with a local Windows absolute path
  (`C:\Users\thaku\hackathon-projects\Lung Cancer Prediction\...`) for the
  exploration notebook; kept the `/content/` version in the training notebook
  because that notebook runs on Colab.
- **Status:** Works in both places, but neither notebook is portable as-is —
  paths are hard-coded. Anyone else running this must edit the paths first
  (see [How to Run](#how-to-run)).

### Problem 2 — Inconsistent class folder names between splits

- **What happened:** In `train`/`valid` the folders were named with long
  suffixes (`adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib`,
  `large.cell.carcinoma_left.hilum_T2_N2_M0_IIIa`,
  `squamous.cell.carcinoma_left.hilum_T1_N2_M0_IIIa`), while `test` already
  used the short names (`adenocarcinoma`, …). Code that assumes one naming
  scheme breaks on the other splits.
- **How I checked:** Printed per-split class counts with `os.listdir` before
  renaming — the long names were visible in the output.
- **Fix tried:** `os.rename` on the six train/valid folders to standardize all
  splits to the four short names, then proceeded with a single `classes` list.
- **Status:** Fixed in the current `Data/` folder. ⚠️ The rename cell is
  **not re-runnable**: the old folder names no longer exist, so re-running it
  on the current dataset will raise `FileNotFoundError`. Skip that cell if
  you start from the repo's current `Data/`.

### Problem 3 — Images are not uniform: many sizes, mixed modes, non-square shapes

- **What happened:** Raw images vary wildly in size (in the saved notebook
  sample: `(423, 213)`, `(437, 258)`, `(443, 260)` …; across the full dataset
  there are hundreds of distinct sizes) and mode (`RGBA` mostly, plus `RGB`
  and `L`). A CNN needs one fixed input shape and channel count.
- **How I checked:** Opened the first 5 large-cell training images and printed
  `img.size` and `img.mode` for each; visualized one image per class.
- **Fix tried:** Two-step check on a single image first — (a) plain
  `resize((128, 128))`, then (b) convert + `ImageOps.pad(img, (128,128))`.
  Chose **pad** for the final pipeline because resizing non-square scans
  would stretch/distort them; padding preserves proportions and fills with
  black. Converted to grayscale `"L"` for the final arrays (RGB for the
  intermediate PNG pass).
- **Status:** Fixed. All 1,000 images end up 128×128; verified by counts per
  split/class after processing.

### Problem 4 — First sample image was misleading ("no cancer visible")

- **What happened:** The first displayed large-cell carcinoma image did not
  visibly show cancer cells, which made me doubt the labels/images.
- **How I checked:** Sampled 8 random large-cell images
  (`random.sample(images, 8)`) and displayed them in a grid to see whether
  this was typical.
- **Fix tried:** None needed — sampling more images confirmed it was a
  sampling/display issue, not a dataset-wide labelling problem. Lesson:
  always look at several examples per class before judging a class.

### Problem 5 — Two parallel preprocessing routes (Processed_Data vs. arrays)

- **What happened:** The exploration notebook first writes a full processed
  image tree (`Processed_Data/`, RGB 128×128 PNGs, 1,000 files). But the
  arrays the CNN actually trained on were built in a later step by reloading
  from the **original** `Data/` and converting to grayscale — so the RGB PNG
  tree is an intermediate artefact, not the model's input.
- **How I checked:** Compared per-split/per-class counts between the two
  routes (identical: 613/72/315) and verified the final array shapes
  `(613, 128, 128, 1)`, `(72, …)`, `(315, …)`.
- **Fix tried:** Kept both artefacts but documented the truth: `Processed_Data/`
  = visual intermediate step; `Processed_Arrays/*.npy` = actual training
  input. If you only need to train, you can load the `.npy` files directly.
- **Status:** Works, but redundant. A cleanup pass would generate the arrays
  (or the PNGs) from a single pipeline.

### Problem 6 — Pixel scale (0–255 raw values)

- **What happened:** Raw grayscale pixels are in 0–255; feeding those
  unnormalized values to the network is a common first-project mistake.
- **How I checked:** On one image: original min 0 / max 238 → after `/255.0`:
  min 0.0 / max 0.9333, shape `(128, 128)`. Then verified on the full training
  array: min 0.0, max 1.0, dtype `float32`.
- **Fix tried:** Normalize every image with `pixel / 255.0` while building the
  arrays, and print min/max/dtype afterwards as a verification step.
- **Status:** Fixed and verified.

### Problem 7 — Class imbalance and a very small validation set

- **What happened:** Training classes are imbalanced (195 / 115 / 148 / 155),
  the test mix differs (120 / 51 / 54 / 90), and validation has only 72
  images (23 / 21 / 13 / 15).
- **How I checked:** Counted files per folder per split, then re-counted from
  the label arrays (`np.sum(y == i)`) for train/valid/test.
- **Fix tried:** None in the final model — I deliberately recorded the counts
  and used per-class metrics (classification report) instead of relying on
  overall accuracy alone. No `class_weight`, resampling, or oversampling was
  used.
- **Status:** **Open limitation.** Imbalance may contribute to over-predicting
  some classes, and the tiny validation set makes `val_loss`-based callbacks
  noisy. Fixing this (class weights, a larger/stratified validation split) is
  future work.

### Problem 8 — Batch Normalization default momentum broke validation (the big one)

- **What happened:** With Keras' default `BatchNormalization(momentum=0.99)`,
  validation accuracy stayed stuck at **20.8%** — worse than the 25% random
  baseline — and early stopping ended training at epoch 9.
- **How I checked:** Compared training vs. validation curves: the model could
  train, but validation never learned. Reasoning from the setup: with only
  ~20 steps per epoch (613 images ÷ batch 32), the running mean/variance
  statistics update too slowly at momentum 0.99, so at inference time
  BatchNorm uses stale statistics that don't match training batches.
- **Fix tried:** Set `momentum=0.9` on all three BatchNormalization layers.
- **Status:** **Fixed.** Validation accuracy recovered to ~76–81% and training
  ran normally. This single change is recorded in the notebook's architecture
  notes as the fix for the stuck-validation problem.

### Problem 9 — Dropout placement broke validation

- **What happened:** Adding Dropout (0.25) after the convolution blocks —
  i.e. before/within the BatchNorm sections — broke validation (~35%).
- **How I checked:** Ran the variant and compared validation accuracy against
  the no-dropout-after-conv baseline; validation collapsed while training
  still progressed.
- **Diagnosis recorded in the notebook:** BatchNorm learns its statistics
  with dropout active during training, but dropout is off at inference, so
  the statistics mismatch — "Dropout placed before BatchNorm broke inference,
  because BatchNorm learned its statistics with dropout active."
- **Fix tried:** Removed dropout from the conv blocks entirely; kept a single
  `Dropout(0.5)` only after `Dense(128)` in the classification head.
- **Status:** Fixed by reversion to the safer placement. The conv-stack
  dropout experiment was abandoned (see Experiments table).

### Problem 10 — Severe overfitting (train ~99.8% vs. test ~54%)

- **What happened:** The model memorized the training set: final train
  accuracy 99.84% (loss 0.0075) against ~76% validation and 53.65% test
  accuracy, with validation loss rising while training loss fell.
- **How I checked:**
  1. Plotted loss/accuracy curves — train and validation diverge early.
  2. Re-evaluated the trained model on `X_train` directly (99.84%).
  3. Compared pixel statistics across splits (mean/std: train 0.228/0.270,
     valid 0.211/0.241, test 0.189/0.242) to rule out a preprocessing
     mismatch causing the val–test gap; the notebook conclusion records the
     gap is **not** explained by preprocessing.
  4. Noted the capacity mismatch: 4,288,516 parameters (4.19M in the Dense
     head) vs. only 613 training images.
- **Fixes tried (none beat the baseline — see Experiments):**
  `GlobalAveragePooling2D` instead of Flatten (39%), data augmentation (39%),
  L2 on the Dense layer (49%), extra conv-block dropout (broke validation,
  Problem 9). Kept `EarlyStopping(restore_best_weights=True)` +
  `ReduceLROnPlateau` to at least stop and restore the best epoch (17 of 32).
- **Status:** **Open.** The baseline Flatten model remained best. The honest
  conclusion in the notebook: more data or transfer learning is needed, not
  more regularization knobs on this setup.

### Problem 11 — Cancer subtypes are confused; "large cell carcinoma" is over-predicted

- **What happened:** Test recall was only 0.41 (adenocarcinoma) and 0.19
  (squamous cell carcinoma), while large-cell recall was 1.00 with precision
  0.34 — the model uses large-cell as a default for cancer images.
- **How I checked:** Full test evaluation — `classification_report` plus the
  confusion matrix (62 adenocarcinoma → large cell; 35 squamous → large cell;
  37 squamous → adenocarcinoma). Also confirmed the normal class separates
  cleanly (52/54 correct), so the failure is specifically
  subtype-vs-subtype, not cancer-vs-normal.
- **Fix tried:** The regularization/architecture variants in Problem 10 /
  Experiments were aimed largely at this; none fixed subtype confusion.
- **Status:** **Open.** Recorded future direction: pretrained-model transfer
  learning and/or substantially more training data.

### Problem 12 — Callback/documentation mismatch and run-to-run variance

- **What happened:** (a) The training notebook's markdown describes
  EarlyStopping patience 8, ReduceLROnPlateau patience 4, and a
  ModelCheckpoint callback, but the executed code uses patience 15/5,
  `start_from_epoch=10`, and no checkpoint. (b) Two runs give different
  numbers (saved run: 53.65% test, normal recall 0.96; conclusion text:
  ~51% test, normal precision/recall 0.93/0.98, adenocarcinoma recall 0.32).
  (c) A latent fragility: one preprocessing cell defines a variable `floder`
  (typo) but uses the previously-defined `folder`, so it only works if the
  earlier cell ran in the same session.
- **How I checked:** Compared markdown against code and the saved run log
  (which shows early stopping at epoch 32 restoring epoch 17); compared the
  two reported result sets.
- **Fix tried:** Documented the discrepancy here and in the Training Setup
  section — trust the code + run log over the older markdown. No seed fixing
  was done, hence the variance.
- **Status:** Documented, not cleaned up in the notebooks. Treat ~51–54% as
  the reproducible range, not a single exact number.

### Problem 13 — Reproducibility gaps (paths, versions, saved model)

- **What happened:** Hard-coded absolute paths (Windows in notebook 1,
  `/content/` in notebook 2), no `requirements.txt`/pinned versions (the
  exploration notebook records Python 3.13.9 on Anaconda `base`; the training
  notebook is a generic Colab Python 3 kernel), and no saved `.keras` model
  artefact in the repo.
- **How I checked:** Listed repo files — only the two notebooks, data folders,
  arrays, zips, and `.gitignore` (which ignores the two zips) are present.
- **Fix tried:** This README: exact shapes/counts/parameters, the run commands
  below, and path-edit instructions so someone else can recreate the run.
- **Status:** **Open** — pinning dependencies, relative paths, and saving the
  best model are listed under Future Work.

### Things I checked that turned out *not* to be the problem

Recording negative results mattered, so they are not lost:

- **Preprocessing mismatch between splits:** pixel mean/std are similar
  across train/valid/test, so the val–test gap is not a normalization or
  resizing bug (Problem 10, check 3).
- **Loss/label pairing:** integer labels with
  `sparse_categorical_crossentropy` is correct as used; the notebook notes
  the one-hot + `categorical_crossentropy` alternative explicitly so the two
  are not mixed.
- **"Invisible" first large-cell image:** not a labelling failure — random
  sampling showed representative images (Problem 4).
- **Array integrity:** shapes, dtype, value range, and class counts were all
  verified after saving/loading the `.npy` files in both notebooks.

## Experiments That Did Not Beat the Baseline

Recorded in the training notebook's conclusion (test accuracy):

| Change tried | Test accuracy | Verdict |
| --- | ---: | --- |
| **Flatten head (final model)** | **~51%** (53.65% in saved run) | Kept as baseline |
| GlobalAveragePooling2D instead of Flatten | 39% | Worse — reverted |
| Data augmentation | 39% | Worse in this setup — not kept |
| Dropout(0.25) after conv blocks / before BatchNorm | Validation broken (~35%) | Broke validation — reverted (Problem 9) |
| L2 regularization on Dense (`l2(0.001)`, left commented in code) | 49% | Slightly worse — not kept |

The takeaway I wrote down: none of the standard anti-overfitting fixes beat
the baseline on this small dataset, and dropout-before-BatchNorm actively
breaks inference. More data or a pretrained model is the likely real fix.

## How to Run

**Prerequisites:** Python with `tensorflow`, `numpy`, `pandas`, `matplotlib`,
`seaborn`, `Pillow`, and `scikit-learn`. (Exact versions were not pinned in
the notebooks — the exploration notebook ran on Python 3.13.9 / Anaconda
`base`; the training notebook ran on Google Colab. Expect to install current
versions and adjust if APIs differ.)

**Step 0 — get the data.** Unzip `lungCancer Dataset.zip` into the project
root so you have `Data/train|valid|test/<4 classes>/`. (Both zips are
git-ignored; they are not downloaded by cloning.)

**Step 1 — preprocessing (local).** Open
`notebooks/01_Dataset_exploration.ipynb`. Before running:

- Edit the hard-coded Windows paths (`zip_path`, `extract_path`,
  `dataset_path`) to point at your copy of the project.
- If your `Data/train` and `Data/valid` folders already use the short class
  names (`adenocarcinoma`, …) — as in the current repo — **skip the rename
  cell**; it will fail because the long names no longer exist (Problem 2).

Run top to bottom. It recreates `Processed_Data/` and `Processed_Arrays/`
(`X_train.npy` `(613, 128, 128, 1)`, `X_valid.npy` `(72, …)`,
`X_test.npy` `(315, …)`, plus `y_*.npy` and `classes.npy`) and
`Processed_Arrays.zip`.

**Step 2 — training (Colab or local).** Open
`notebooks/Lung_Cancer_CNN_Model_Training (1).ipynb`.

- On Colab: upload `Processed_Arrays.zip` to `/content/` and run as-is (note
  it extracts to `/content/Processes_Arrays` — the code uses that same path
  consistently afterwards, so it works despite the spelling).
- Locally: change `zip_path`/`extract_path` to your `Processed_Arrays/`
  folder and load the `.npy` files directly.

Run top to bottom: build (print `model.summary()` — expect 4,288,516 params)
→ compile → train (up to 50 epochs; early stopping should end it sooner and
restore the best epoch) → evaluate. Expect roughly **51–54% test accuracy**
with strong normal-class scores and weak squamous/adenocarcinoma recall
(run-to-run variance is normal; see Problem 12). Training is small
(20 steps/epoch) and each epoch took ~1s in the saved Colab run.

## Limitations and Future Work

Honest limitations of this first CNN:

- **Tiny dataset for a from-scratch CNN:** 613 training images vs. 4.29M
  parameters → severe overfitting that regularization tweaks did not cure.
- **No transfer learning:** features are learned from scratch; a pretrained
  backbone (e.g. VGG16/ResNet/EfficientNet fine-tuning) is the recorded next
  step and the most likely way to separate cancer subtypes better.
- **Class imbalance unaddressed** (no class weights/resampling) and a **very
  small validation set** (72 images) make validation-based decisions noisy.
- **No patient-level leakage check:** the dataset ships with predefined
  splits and many near-duplicate filenames (`000108 (3).png`, `… - Copy.png`).
  I did not deduplicate images or verify that slices from one source scan
  cannot appear in multiple splits — worth checking before trusting the
  numbers further.
- **No saved model, no pinned dependencies, hard-coded paths** (Problem 13):
  add `model.save(...)` for the best epoch, a `requirements.txt`, and
  relative paths.
- **No explainability:** no Grad-CAM/saliency checks on *where* the model
  looks — a natural next step for medical images.
- **Subtypes remain confused** (Problem 11): squamous recall 0.19 and
  adenocarcinoma recall 0.41 in the saved run. More/better-labelled subtype
  data would help more than architecture tinkering at this scale.

Suggested next steps, in order: (1) save + reload the best model and verify
53% reproduces; (2) try transfer learning with a frozen pretrained backbone;
(3) class weights + a stratified validation split; (4) tuned augmentation
(and re-test GAP with the pretrained backbone); (5) Grad-CAM review of
misclassified subtypes.

---

*Built as a first Deep Learning/CNN learning project. Results are a learning
artefact on a small public-style dataset — educational use only, not for
medical diagnosis.*



