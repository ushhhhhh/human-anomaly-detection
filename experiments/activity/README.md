# Experimental activity recognition (manual clip route)

**Status: pipeline ready, dataset not yet provided, no model trained, no results.**

This is a separate experiment. It classifies short clips into labelled activities
using a frozen, pretrained video model (torchvision S3D, Kinetics-400) and a small
classifier trained on your clips. It does **not** change the anomaly model, the
decision engine, alerts, the dashboard, or Objectives 1–3.

## 1. Clips you need to provide

Clips must come from a source whose licence you have checked. Record the source page
address and creator name for each clip in the manifest. The pipeline does not download
clips and needs no API key.

Targets per category (minimum 5, aim for 10):

| Category (`category` value) | Clips | Include | Reject |
|---|---|---|---|
| `walking` | 10 | one person walking, body visible | running, standing |
| `running` | 10 | clearly running or jogging | fast walking |
| `standing` | 10 | standing, idle or talking in place | walking, sitting |
| `sitting` | 10 | seated, mostly still | standing, lying |
| `boxing_sparring` | 10 | sport boxing, gloves, gym or ring | any real altercation |
| `fighting` | 10 | real physical altercation or clearly acted one (note it) | sport boxing, martial arts, sparring |
| `falling` | 10 | a fall or slip to the ground | sitting down, lying still |
| `normal_interaction` | 10 | two or more people talking, working or greeting | arguments, fights |

**Clips of real fighting may be scarce.** If you cannot find clips that are clearly a
physical fight, provide fewer and say so. Do not fill the class with sports
boxing, martial arts or other sport: boxing is its own class and must not be
labelled as violence.

Clip rules:
- MP4 file, 4–60 s long (4–20 s preferred). One activity per clip.
- One main subject or group; avoid text overlays, captions and watermarks where possible.
- Name the file `<category>_<number>.mp4`, for example `walking_001.mp4`.
- Keep the source page address, creator name and duration for each clip.
- Place the file in `datasets/activity/videos/` (git-ignored; never committed).

## 2. Manifest

Add one row per clip to `experiments/activity/manifest.csv` (the header is already there):

| column | required | example |
|---|---|---|
| `filename` | yes | `walking_001.mp4` |
| `category` | yes | `walking` |
| `source_url` | yes | the source page address of the clip |
| `creator` | yes | the creator's displayed name |
| `declared_duration_s` | no | `12.5` (checked against the file) |
| `width`, `height` | no | `1920`, `1080` |
| `licence_note` | no | the licence as stated on the source page |
| `download_date` | no | `2026-12-12` |
| `notes` | no | `staged/acted`, `low light` |

## 3. Commands (from the project root)

```
.venv\Scripts\python.exe -m experiments.activity.pipeline status     # what is ready and what is missing
.venv\Scripts\python.exe -m experiments.activity.pipeline validate   # format, duration, label, duplicate checks
.venv\Scripts\python.exe -m experiments.activity.pipeline split      # video-level, creator-grouped split
.venv\Scripts\python.exe -m experiments.activity.pipeline train      # features + classifier + test evaluation
```

`validate` writes `outputs/activity/validation.csv`; `split` writes `split.csv` and `split_check.json`.
`train` runs only when the data is sufficient and otherwise reports what is missing.
Its features step downloads the S3D weights (about 32 MB, official torchvision source), so it runs only after you approve that download.

## 4. Rules that protect the evaluation

- **Video-level split, not frame-level.** Each clip is in exactly one of train, validation or test.
- **Creator-grouped.** All clips by one creator stay in the same split, so the model can't learn one person's style and score well on the same person.
- **Test set untouched until the end.** The classifier's regularisation strength is chosen on validation only.
- **Exact duplicates are rejected** (SHA-256). Near-duplicates (same footage re-encoded) are not detected; check them by eye.
- **Insufficient data is reported, not hidden.** A class with fewer than 5 valid clips, or fewer than 2 test clips, has no reported test metrics.

## 5. What will be reported

- Accuracy, macro F1, and per-class precision, recall, F1 and support on the test split
- Confusion matrix (rows true, columns predicted)
- Per-clip predictions with confidence and the top-3 classes
- Confusions named explicitly, and the test support for each class
- "Incomplete" if any class is below the thresholds

Predictions are activity labels only. They are never alerts and do not change the anomaly score or decision.
