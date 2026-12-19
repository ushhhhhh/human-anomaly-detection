# App anomaly protocol: evaluation summary

Written for: the project author, reviewing whether the app's anomaly logic is better than the research baseline.

This folder is a read-only evaluation of the app's within-video anomaly rule against the existing research
pipeline. Nothing in `outputs/`, `src/` or `experiments/objective_*` was changed. The research results
are in `outputs/RESULTS.md` and are reproduced exactly by the harness (Ped2 AUC 0.797, Avenue AUC 0.845).

Files:
- `app_protocol_metrics.csv`: every variant, both datasets, all metrics.
- `app_protocol_summary.json`: video and frame counts, anomalous-frame share, research threshold (1.578).
- `avenue_split_selection.csv`: two-fold check of the event-rule grid (see caveat below).

## What was compared

- **Research baseline**: absolute threshold = 99th percentile of normal Ped2 validation scores (1.578),
  research event rules (min 5 frames, merge 10 frames). Same as Objectives 1 and 3.
- **App rule**: each video is compared with itself. Robust z = (s − median) / (1.4826 · MAD) on
  Gaussian-smoothed kNN distances (1.5 s, sampled at 5 fps). Event = z above threshold for at least
  the minimum event length; events separated by ≤ 1.0 s are merged.
- Event matching uses the existing one-to-one tIoU matching (`src/evaluation/event_metrics.py`).
  Frame and event metrics come from the existing `src/evaluation` modules.

The app default (z ≥ 3.5, min 1.0 s) was chosen before this evaluation, as a sensitivity default
(3.0 / 3.5 / 4.5 offered in the dashboard). Other variants are shown for transparency.

## Results (test videos, appearance + motion)

| Dataset | Variant | Frame AUC | Frame F1 | Frame FPR | Event P / R / F1 (tIoU 0.5) | False-alarm events |
|---|---|---|---|---|---|---|
| UCSD Ped2 (12 videos, 82% anomalous frames) | Research, absolute p99 | 0.797 | 0.737 | 0.122 | 0.467 / 0.583 / 0.519 | 2 |
| UCSD Ped2 | App, z ≥ 3.5, min 1.0 s (default) | 0.656 | 0.106 | 0.000 | 0.500 / 0.083 / 0.143 | 0 |
| UCSD Ped2 | App, z ≥ 3.0, min 1.0 s | 0.656 | 0.112 | 0.000 | 0.500 / 0.083 / 0.143 | 0 |
| Avenue (21 videos, 24% anomalous frames) | Research, absolute p99 (Ped2 threshold) | 0.845 | 0.390 | 1.000 | 0.238 / 0.068 / 0.105 | 0 |
| Avenue | App, z ≥ 3.5, min 1.0 s (default) | 0.784 | 0.520 | 0.073 | 0.500 / 0.216 / 0.302 | 6 |
| Avenue | App, z ≥ 3.0, min 1.0 s | 0.784 | 0.525 | 0.083 | 0.429 / 0.203 / 0.275 | 8 |
| Avenue | App, z ≥ 4.5, min 1.0 s | 0.784 | 0.469 | 0.057 | 0.440 / 0.149 / 0.222 | 4 |

Notes:
- Frame AUC for the app is computed from the pooled within-video z-scores, so it is not directly
  comparable with the research AUC (which uses absolute scores). Frame F1 and FPR use each rule's own
  decision.
- Event F1 is also given at tIoU 0.1 and 0.25 in the CSV (Avenue app z 3.5: 0.453 and 0.396).

## What this shows

1. **On Avenue, the app rule is clearly better than the research absolute threshold.** The research
   threshold flags every test frame (FPR 1.000), so its frame F1 is low (0.390). The app rule has a
   frame FPR of 0.073, and event F1 at tIoU 0.5 rises from 0.105 to 0.302.
2. **On UCSD Ped2, the app rule is clearly worse.** Most Ped2 test frames are anomalous (82%), and
   the within-video median is then itself anomalous. The z-score is near zero, so the rule misses most
   events. Event F1 falls from 0.519 to 0.143. This is structural, not a threshold issue.
3. **Per-video (app, z 3.5):** on Ped2, 11 of 12 test clips are 47–100% anomalous and only one clip
   (Test002) is detected. On Avenue, videos 8, 17, 18 and 21 are 70–100% anomalous and are missed.
   Avenue video 13 has a mean z of 16 and a false-positive frame rate of 0.31, so normal frames are
   flagged there too.
4. **Lowering thresholds is not the answer.** The calmer-half diagnostic (baseline from the calmest half
   of each video) raises Avenue frame F1 to 0.561, but FPR rises to 0.247 and false-alarm events to 18.
   It is reported only as a diagnostic and is not used by the app.

## Negative result: scale floor

A minimum on the normal scale (the MAD-based scale, floored at 0.054, the smallest normal reference
scale/median ratio) was tested. It changed no result on either dataset, so it was rejected. The
normal reference ratios were: min 0.054, median 0.145, max 0.274 across 10 normal videos.

## Caveats (important)

- **Test-label contamination.** Avenue test labels are used for the event-rule comparison above. The
  app defaults were not tuned on them, but the split-selection grid (below) was run on the same labelled
  videos. It is therefore not a clean held-out result.
- **Split-selection check (`avenue_split_selection.csv`).** Avenue test videos were split into even and
  odd sets, and a grid of z (3.0, 3.5, 4.5), min event (1, 2 s), merge (1, 3 s) and smoothing (1.0, 1.5 s)
  was scored on each half. The app default (z 3.5, min 1.0 s, merge 1.0 s, smoothing 1.5 s) was the best
  or near best on both halves (fold A event F1 0.295, fold B 0.311, all 0.302). This supports keeping
  the rule unchanged, but it is not a clean out-of-sample test.
- **No labelled abnormal-event validation set** exists for the app's own dataset mix. The research
  labels are the only ground truth used.
- **Long anomalies cannot be flagged** by a within-video rule that assumes most of the video is normal.
- **Ped2 result is a real regression** for the app relative to the research threshold. The app is not
  a replacement for the research model on Ped2-like scenes.
- **Moving camera** has no labelled evaluation. Camera-moving warnings are shown on events but do not
  change the anomaly decision.

## What changed in the app (this round)

- Fast movement no longer escalates an anomaly to an alert. Running is normal, so an anomaly with fast
  movement stays a *potential anomaly* for review. Object-of-concern overlap still gives an alert.
- The category label "Unclassified anomaly" is now "Potential anomaly", and the status text says these
  are not confirmed abnormal events.
- Camera-moving warnings are attached to events and the video, but never create or remove an event.
- Normal status carries a note that "normal" means nothing stood out from the rest of the video.
- The stat row shows alerts and potential anomalies separately.

No threshold or event rule was changed. The evidence supports the current rule on Avenue, and does
not support any change that would improve Ped2.
