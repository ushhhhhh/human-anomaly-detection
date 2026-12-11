# Human Anomaly Detection in Surveillance Video

An undergraduate AIML mini-project that detects abnormal human activity in fixed-camera
surveillance video. It learns what normal activity looks like and moves from
**frame-wise anomaly scores** to **detected abnormal events**. It is built to run on a
laptop CPU (a GPU is used automatically if available).

It has three objectives:

| # | Objective | What was built |
|---|---|---|
| 1 | **Event-level evaluation** | Temporal smoothing, a threshold set without test labels, grouping of frames into events, tIoU matching, and event TP/FP/FN/Precision/Recall/F1 compared with frame AUC |
| 2 | **Motion feature addition** | A frame-differencing motion descriptor joined to the CNN appearance features; appearance-only vs appearance+motion comparison |
| 3 | **Cross-scene generalisation and false-alarm reduction** | Train on one scene, test on an unseen one without retraining, then reduce false alarms by tuning the threshold on normal validation videos from the new scene |

---

## 1. Architecture

```
 video frames ──► pre-processing ──► ResNet-18 (ImageNet, frozen) ──► 512-d appearance ─┐
 (folder/.avi/.mp4)  resize 224, RGB,                                                      │ StandardScaler
                     ImageNet normalise                                                    │ + PCA(64)
                                                                                           ▼
             ┌── grayscale 128², blur ──► |I_t − I_{t−1}| ──► 4×4 grid energy +  ──► [appearance | w·motion]
             │   (Objective 2)            frame difference     4 global stats (20-d)    (each block unit variance)
             │                                                                             │
             └─────────────────────────────────────────────────────────────────────────────┘
                                                                                           ▼
                           memory bank of NORMAL training frames ──► k-NN distance (k=5) = anomaly score per frame
                                                                                           ▼
   Objective 1:  temporal smoothing ─► threshold (99th pct of normal-validation scores) ─► merge gaps / drop
                 short runs ─► events ─► tIoU matching with ground truth ─► event P / R / F1  (+ frame AUC)
   Objective 3:  same model on an unseen scene ─► FPR, false alarms ─► threshold re-calibrated on normal
                 videos of the new scene (no retraining, no test labels) ─► before / after comparison
```

### Baseline model (why this one)

* **Appearance features:** a pretrained ResNet-18 with its classifier removed. Every frame
  becomes a 512-d vector. The CNN is never fine-tuned: training a deep network is not
  needed and would not be practical on a laptop.
* **Training (one-class):** these datasets only have *normal* training videos, so the model
  learns what normal looks like. Features of normal training frames are standardised,
  reduced with PCA to 64 dimensions, and stored as a **memory bank**.
* **Anomaly score:** the mean Euclidean distance from a frame to its *k* = 5 nearest
  frames in the memory bank. Frames unlike anything seen in normal training get a higher
  score. This is a standard and well-understood approach, and every part is easy to
  explain and inspect.
* **Validation:** about 20% of the normal training videos (whole videos, never single
  frames) are held out of the memory bank. Their scores show what normal scores look like,
  and that sets the decision threshold. Test labels are never used to choose a threshold.

### Code layout

```
configs/config.yaml          all paths and parameters (relative paths, no absolute paths)
configs/synthetic.yaml       smoke-test profile (synthetic clips -> outputs_synthetic/)
main.py                      single command-line entry point
src/
  data/annotations.py        parsers for every annotation format (UCSD .m, Avenue .mat, ShanghaiTech .npy, UCF txt)
  data/dataset_loader.py     one adapter per dataset -> VideoRecord(video_id, frames, labels...)
  data/preprocessing.py      frame reading (image folders and video files), resize, normalisation
  data/synthetic.py          synthetic smoke-test clip generator (NOT a dataset)
  features/appearance.py     ResNet-18 appearance features
  features/motion.py         frame-differencing motion feature            (Objective 2)
  features/extract.py        per-video feature extraction with disk cache
  models/baseline.py         NormalityModel: scaler + PCA + k-NN memory bank
  models/anomaly_scorer.py   frame scores, temporal smoothing, threshold calibration
  training/train.py          training, normal validation split, checkpoints
  inference.py               score a test set and save frame scores, predictions and events
  evaluation/frame_metrics.py  AUC, frame P/R/F1/FPR
  evaluation/event_detection.py  threshold -> events                       (Objective 1)
  evaluation/event_metrics.py    tIoU, matching, event P/R/F1               (Objective 1)
  evaluation/evaluate.py         one shared evaluation used by all objectives
  evaluation/cross_scene.py      unseen-scene analysis, false-alarm reduction  (Objective 3)
  visualization/plots.py     all figures
experiments/objective_{1,2,3}/run_objective_{1,2,3}.py   the three experiments
tests/                       pytest suite (39 tests, runs offline in under a minute)
outputs/                     metrics/ (CSV + summary.md), graphs/ (PNG), predictions/, checkpoints/
```

---

## 2. Installation

Requires Python 3.10-3.12 and about 1.5 GB of disk space for PyTorch (CPU build).

```bash
cd Human-Anomaly-Detection
python -m venv .venv
# Windows:  .venv\Scripts\activate          Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the ResNet-18 ImageNet weights (~45 MB) into the PyTorch cache.

## 3. Dataset setup

```bash
python main.py setup-datasets     # creates datasets/<NAME>/ with a README in each
python main.py check-datasets     # shows which datasets are on disk
```

Download links, the expected folder layouts and **how the annotation formats differ**
(for example UCF-Crime's video-level training labels) are in
[datasets/README.md](datasets/README.md). Experiments whose datasets are missing are
recorded as **PENDING**. No results are produced for them and no data is faked.

## 4. Quick check without any dataset (synthetic smoke test)

```bash
python main.py make-synthetic
python main.py --config configs/synthetic.yaml all      # ~5 min the first time, then cached
```

This runs all three objectives on small, procedurally generated clips with walking
"pedestrians", plus "runners" and "vehicles" as anomalies. It writes to
`outputs_synthetic/`, and every summary carries a **SYNTHETIC SMOKE TEST** banner. These
numbers only show that the pipeline works. **They are not experimental results.**

## 5. Running the real experiments

The default config uses **UCSD Ped2** for Objectives 1 and 2, and **Ped2 → Avenue** for
Objective 3.

```bash
python main.py train --dataset ucsd_ped2                           # baseline model (appearance)
python main.py train --dataset ucsd_ped2 --feature-set appearance_motion
python main.py infer --dataset ucsd_ped2                           # frame scores + events CSV

python main.py objective1          # Experiment 1: frame-level vs event-level evaluation
python main.py objective2          # Experiment 2: appearance vs appearance+motion
python main.py objective3          # Experiment 3: original vs unseen scene, before/after tuning
python main.py report              # collects everything into outputs/RESULTS.md

python main.py all                 # all three objectives + report
```

Each experiment can also be run on its own:
`python experiments/objective_1/run_objective_1.py --config configs/config.yaml`.

To use other datasets, edit `configs/config.yaml`. For example:

```yaml
objective_1: {dataset: avenue}
objective_3: {source: ucsd_ped2, target: shanghaitech}
```

For cross-scene tests within ShanghaiTech, copy the `shanghaitech` entry under two keys
with `scenes: ["01"]` and `scenes: ["04"]`, and use those keys as `source` and `target`.

Reproducibility: every random choice (validation split, PCA, memory-bank subsample) uses
`project.seed`. Checkpoints and feature caches are keyed by a hash of every relevant
setting, so changing the config never reuses stale results. Re-running gives identical
numbers.

## 6. Tests

```bash
python -m pytest -q
```

The tests cover:
* each dataset adapter, using tiny copies of each official folder layout
* each annotation parser
* smoothing, thresholding, event grouping, tIoU and matching
* that the motion feature is really extracted, and that it changes the score of the
  combined model but not the appearance-only one
* checkpoint invalidation and no fit/validation overlap
* an end-to-end run of all three experiments
* PENDING handling for missing datasets

---

## 7. The three objectives in detail

### Objective 1 - Event-level evaluation (`experiments/objective_1`)

1. **Frame scores:** k-NN distance per frame (section 1).
2. **Smoothing:** Gaussian filter over time (`postprocessing.smoothing`, `smoothing_window`;
   moving average is also available). Single-frame spikes are mostly noise, while real
   events last many frames.
3. **Thresholding:** `threshold_percentile` (default 99) of the smoothed scores on the
   **normal validation videos**, i.e. roughly a 1% frame FPR on normal data. A fixed
   threshold can be set instead. Raw and smoothed scores are calibrated separately.
4. **Events:** consecutive frames above the threshold form a run. Runs separated by fewer
   than `merge_gap` frames are merged, and runs shorter than `min_event_length` are
   dropped.
5. **tIoU** = |P ∩ G| / |P ∪ G| in frames.
6. **Matching:** for each video, all (predicted, GT) pairs are sorted by tIoU, highest
   first. Pairs are accepted one-to-one while tIoU ≥ `tiou_threshold` (default 0.5).
   TP = matched pairs, FP = unmatched predictions, FN = unmatched GT events. Counts are
   summed over videos to give Precision, Recall and F1.
   **False alarms** are the subset of FPs that overlap no GT event at all. A detection
   that overlaps an anomaly but is badly localised is an FP, not a false alarm.
7. **Outputs:**
   * `frame_vs_event_metrics.csv`: frame AUC/P/R/F1 next to event metrics, for raw and
     smoothed scores
   * `event_metrics_by_tiou.csv` (tIoU 0.1/0.25/0.5/0.75)
   * `event_matches.csv` and `ground_truth_events.csv`
   * figures: raw/smoothed score curves with GT shading, GT-vs-predicted timelines, ROC,
     and a threshold sensitivity plot (descriptive only)

*Why both:* frame AUC is threshold-free and rewards ranking frames correctly. Event
metrics ask the operational question: "did the system raise one alert per incident, at
the right time, without extra alerts?" A model can have a good AUC but fragmented or
mistimed events.

### Objective 2 - Motion feature (`experiments/objective_2`)

* **Choice:** frame differencing rather than optical flow. All datasets use static
  cameras, it costs one subtraction per pixel, and it needs no extra model.
* **Descriptor (20-d):** the frame is converted to grayscale, resized to 128×128 and
  blurred, then D = |I_t − I_{t−1}|. From D we take the mean of each cell of a 4×4 grid,
  plus the global mean, standard deviation, fraction of moving pixels (D > 0.08) and the
  maximum cell energy. This captures *where* motion happens and *how strong* it is, which
  separates running, cycling or vehicles from walking people that look the same.
* **Normalisation:** values are in [0, 1]. Each dimension is then standardised using
  normal training frames only.
* **Integration:** `feature_set: appearance_motion` concatenates [PCA(appearance) and
  motion], with each block scaled to unit training variance and the motion block weighted
  by `model.motion_weight`. The k-NN model, threshold protocol and evaluation stay
  unchanged, so the comparison only measures the effect of the feature. A motion-only
  ablation is also reported.
* **Outputs:**
  * `feature_comparison.csv` (AUC, frame and event P/R/F1)
  * `motion_feature_separability.csv` (Cohen's d per motion dimension)
  * figures: motion maps for a normal and an abnormal frame, motion energy over time,
    score curves and ROC for both models

### Objective 3 - Cross-scene generalisation (`experiments/objective_3`)

* **Train** on `source` (default UCSD Ped2). **Test** on `target` (default Avenue) with
  identical pre-processing and features, and no retraining.
* **Reported:** precision, recall, F1, AUC, **FPR**, false-positive frames, **number of
  false alarms**, and event metrics for:
  1. the original scene
  2. the unseen scene with the source threshold ("before")
  3. the unseen scene after threshold tuning ("after")
* **False-alarm reduction (option A, threshold tuning):** the threshold is re-calibrated
  as the 99th percentile of scores on `target_val_videos` **normal videos from the
  target's training split**. The model is unchanged, and target test videos and labels
  are never used.
* **Why false alarms happen:** the k-NN score is a distance to the *source* memory bank.
  A new background, viewpoint, scale of people, lighting and colour make every target
  frame look unfamiliar, so the score distribution of normal frames shifts upwards. The
  experiment measures this shift (`generalization_analysis.json`, score histograms) and
  writes an explanation based on the measured numbers into `summary.md`.
* **Trade-off:** `threshold_tradeoff.csv` and its plot show FPR against recall for
  several calibration percentiles, all chosen on validation data only. A lower
  false-alarm rate is paid for with missed anomalies.

---

## 8. Understanding the outputs

| File | Meaning |
|---|---|
| `outputs/RESULTS.md` | combined report of all objectives (PENDING when data is missing) |
| `outputs/metrics/objective_N/summary.md` | tables and explanation for one objective |
| `outputs/metrics/objective_N/*.csv` | every metric in machine-readable form |
| `outputs/metrics/objective_N/STATUS.json` | completed or pending, dataset, timestamp, synthetic flag |
| `outputs/graphs/objective_N/*.png` | all figures |
| `outputs/predictions/.../frame_scores.csv` | video, frame, raw and smoothed score, prediction, label |
| `outputs/predictions/.../events.csv` | detected events (start, end, length, peak score) |
| `outputs/checkpoints/*.pkl` | trained models (with their normal-validation scores) |

**Metric definitions:**
* **AUC:** frame-level ROC AUC over all test frames pooled. There is no per-video
  normalisation, because that uses the statistics of each test video.
* **FPR** = FP / (FP + TN) over frames.
* **False alarms:** predicted events with no overlap with any GT event.

## 9. Limitations

* A frozen ImageNet CNN describes objects, not actions. Subtle anomalies with normal
  appearance and normal motion speed, such as loitering, are hard to detect.
* Frame differencing has no direction information, and is sensitive to camera shake and
  global lighting changes. It assumes a static camera.
* k-NN distances are absolute, so thresholds do not transfer between scenes. That is the
  problem Objective 3 addresses, and only for the calibration part.
* Results from published papers often use per-video score normalisation and different AUC
  conventions, so numbers here are not directly comparable to them.
* UCF-Crime training labels are video-level only, so only its normal videos are used for
  training. Use `max_videos` and `frame_stride` to keep runs manageable.
* The tIoU threshold and post-processing parameters change event metrics noticeably. Use
  the tIoU table rather than a single number.
