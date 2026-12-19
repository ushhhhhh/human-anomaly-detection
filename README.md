# Human Anomaly Detection in Surveillance Video

An undergraduate AIML project that looks for unusual activity in fixed-camera surveillance video.
It has two parts that share one codebase:

1. **Research pipeline** (`main.py`, `src/`, `experiments/`): learns what normal activity looks like
   from normal training videos, turns frame scores into events, and evaluates them against labelled
   test sets (UCSD Ped2, CUHK Avenue, ShanghaiTech).
2. **Surveillance dashboard** (`python -m app`): a local web app that analyses uploaded images and
   videos, reports people and objects, and shows the anomaly score as a *potential* anomaly for review.

It runs on a laptop CPU. A GPU is used automatically if PyTorch can see one.

> **Status in one paragraph.** The research pipeline and the Ped2/Avenue evaluations were run on the
> development laptop. The dashboard runs locally and its main paths are tested. Several parts are
> **experimental** and are labelled as such in the app: activity recognition, sitting/standing/walking,
> people counting, the motion-pattern check and the dataset-folder labels. **Nothing in this project
> detects firearms.** The ShanghaiTech per-scene experiment is **pre-registered but has NOT been run on
> the real ShanghaiTech dataset**. Its code has been tested only on a small synthetic dataset with the
> same folder layout, and those numbers are meaningless. No ShanghaiTech result exists yet.

---

## 1. Overview

| Part | What it does | Where |
|---|---|---|
| Frame scoring | ResNet-18 appearance features (frozen, ImageNet) plus an optional frame-differencing motion feature; a k-NN distance to a memory bank of normal training frames gives one anomaly score per frame | `src/features`, `src/models` |
| Event evaluation | Temporal smoothing, a threshold set from normal validation videos only, grouping of frames into events, one-to-one temporal-IoU matching | `src/evaluation` |
| Experiments | Objective 1 (event-level evaluation), Objective 2 (motion feature), Objective 3 (cross-scene), plus protocol checks and the ShanghaiTech per-scene experiment | `experiments/` |
| Dashboard | Upload an image or video, get people and object detections, tracked people, a within-video anomaly rule, a decision category and an HTML/CSV report. History is kept in a local SQLite database | `app/` |

The three research objectives from the original project brief are still in place:

| # | Objective | Status |
|---|---|---|
| 1 | Event-level evaluation next to frame AUC | Implemented; run on UCSD Ped2 |
| 2 | Motion feature added to the appearance features | Implemented; run on UCSD Ped2 |
| 3 | Cross-scene generalisation and false-alarm reduction | Implemented; run Ped2 → Avenue |

## 2. Architecture

```
research pipeline
  video frames ─► resize 224, ImageNet normalise ─► ResNet-18 (frozen) ─► 512-d ─► scaler + PCA(64) ─┐
                                                                                                    ├─► k-NN (k=5)
  frame differencing (128², blur) ─► 4×4 grid + 4 global stats = 20-d motion (Objective 2) ────────┘   distance to a
                                                                                                        normal memory bank
  per frame score ─► Gaussian smoothing ─► threshold (99th percentile of NORMAL validation scores)
                  ─► events (merge gaps, drop short runs) ─► tIoU matching ─► event P / R / F1, frame AUC

dashboard (python -m app)
  browser ─► FastAPI (app/server.py) ─► job queue (app/jobs.py, one worker) ─► analysis pipeline (app/pipeline.py)
                                                                            ├─ COCO detector (torchvision) + tracker
                                                                            ├─ anomaly rule (within-video z-score, app/anomaly.py, uses src/)
                                                                            ├─ decision engine (app/decision.py)
                                                                            └─ experimental lanes (activity, posture, people, motion pattern)
  results ─► SQLite (app_data/app.db, schema version 2) + shared media store (app_data/media, SHA-256 keyed)
```

Code layout (the important parts):

```
main.py                         command-line entry point for the research pipeline
configs/config.yaml             research settings (dataset folders are relative paths)
configs/app.yaml                dashboard settings, including the experimental lanes
configs/video_datasets.yaml     labelled-video folders for the dataset inventory
src/data/                       dataset adapters, annotation parsers, frame reading, download helpers
src/features/                   appearance (ResNet-18) and motion features, feature cache
src/models/                     k-NN normality model, anomaly scoring, smoothing, threshold
src/evaluation/                 frame metrics, event detection, tIoU matching, shared evaluation
experiments/                    objective_1..3, protocol_check, app_anomaly, reference_scene,
                                shanghaitech_scene_reference, activity, motion_pattern, person_avenue,
                                firearm_colab, fight_colab, dataset_inventory
app/                            dashboard: server, pipeline, detector, tracker, decision engine,
                                storage and migrations, reports, experimental lanes, static front end
colab/                          Google Colab workflow (datasets on Google Drive)
tests/                          pytest suite (run offline; some tests skip when optional data is absent)
outputs/                        results committed to the repository (see outputs/RESULTS.md)
datasets/                       dataset folders (NOT in git; see section 7)
app_data/                       dashboard database and uploads (NOT in git; created on first run)
```

## 3. Features

**Research**
* One-class anomaly scoring: trained only on normal videos, with frame, event and cross-scene metrics.
* Threshold chosen from normal validation videos only. Test labels are never used to pick it.
* Reproducible: every random choice uses `project.seed`; checkpoints and feature caches are keyed by a hash of their settings.
* Trivial baselines (flag every frame, flag no frame) are reported next to the Ped2 results (section 13), because frame and event F1 depend strongly on the anomalous share of a test set.

**Dashboard** (`python -m app`, then open http://127.0.0.1:8000)
* Image analysis: people and COCO objects (Faster R-CNN MobileNetV3, torchvision).
* Video analysis: frame sampling, a greedy centre-distance person tracker, people counts, fast-movement context, object-of-concern hits, the within-video anomaly rule, and a camera-movement warning.
* Decision categories (exact wording in `app/decision.py`):
  * *Normal activity*: no anomaly and no object of concern.
  * *Insufficient evidence*: too little usable video.
  * *Supported activity*: a supported activity was seen (informational, not an alert).
  * *Potential anomaly*: the rule found an unusual segment; it is for review only and is never called a confirmed event.
  * *Potentially suspicious*: an anomaly that overlaps an object of concern, or an object of concern seen repeatedly. Shown for review.
* Job queue with progress and cancellation, a shared media store keyed by SHA-256, history, alerts, and HTML and CSV reports.
* Upload limit 500 MB (`server.max_upload_mb`). Unreadable images and videos are reported with a clear message and do not stay "running".

**Experimental (labelled in the app; not validated; never an alert)**
* Activity recognition: pretrained S3D (Kinetics-400) on 3-second windows. Uses only weights already in the local torch cache; never downloads them.
* Sitting / standing / walking: MediaPipe Pose in a separate environment (`.pose-venv`).
* People counting: visible-in-frame counts are exact for each sampled frame; the unique count is an estimate.
* Motion-pattern check: optical-flow summary, run on demand.
* Dataset-folder labels: off by default (`research.dataset_labels: false`).

**Not supported (the app says so and never reports them as detected)**: firearms and pointing a firearm, argument or verbal conflict, fighting, snatching, falling. See `app/FIREARMS.md` and `app/README.md`.

## 4. Technology stack

* Python 3.12 (tested on Windows 11 with Python 3.12.3). Google Colab was tested with Python 3.13.
* PyTorch and torchvision (CPU build by default), OpenCV (headless), NumPy, pandas, SciPy, scikit-learn, PyYAML, matplotlib.
* FastAPI, uvicorn, python-multipart, SQLite (standard library).
* Front end: plain HTML, CSS and JavaScript (no build step).
* Tests: pytest.
* Optional: MediaPipe 1.3.0 in `.pose-venv` (see `requirements-pose.txt`); Node.js for an optional JavaScript syntax check.

## 5. Installation

Full step-by-step instructions for a new machine are in **[TEAMMATE_SETUP.md](TEAMMATE_SETUP.md)**. In short:

```powershell
git clone https://github.com/ushhhhhh/human-anomaly-detection.git
cd human-anomaly-detection
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the venv's Python directly, as shown. Do not activate it: PowerShell's script policy can block
`Activate.ps1`, and the commands in this README all call `.venv\Scripts\python.exe`.

`requirements.txt` already points pip at the PyTorch CPU index. For the exact versions used on the
development laptop, use `requirements-lock.txt` with `--extra-index-url https://download.pytorch.org/whl/cpu`.
Full details: TEAMMATE_SETUP.md, section 3.

The first analysis downloads the torchvision COCO detector weights (about 78 MB) and the ImageNet ResNet-18
weights (about 47 MB) into the torch cache. Nothing else is downloaded automatically.

## 6. Environment and configuration

* **Paths:** every path in `configs/*.yaml` is relative to the project folder. Nothing in the repository
  depends on a particular user's folders.
* **Environment variables** (optional):

| Variable | Used for | Default |
|---|---|---|
| `HAD_APP_DATA_DIR` | dashboard data folder (database, uploads, backups) | `app_data` |
| `HAD_DB_MIGRATE` | `refuse` (default), or `apply` to upgrade an older database automatically (with a verified backup first) | `refuse` |
| `HAD_POSE_PYTHON` | Python in the pose environment | `.pose-venv/Scripts/python.exe` |
| `HAD_POSE_MODEL` | path to the MediaPipe pose model | `models/pose/pose_landmarker_lite.task` |
| `HAD_VIDEO_ROOT` | folder that holds the labelled clips for the motion-pattern check | the folder that contains the project |

* **Secrets:** the project needs no API keys, passwords or tokens. The Colab notebook asks the user to
  sign in to Google Drive in the browser; it never stores or prints a password or token.

## 7. Datasets

Datasets are **not** in the repository. They are large and have their own licences. The official sources and
expected folder layouts are in [datasets/README.md](datasets/README.md). The short version:

| Dataset | Folder | Official source |
|---|---|---|
| UCSD Ped1 / Ped2 | `datasets/UCSD_Ped1/`, `datasets/UCSD_Ped2/` | http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm |
| CUHK Avenue | `datasets/Avenue/` | http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html |
| **ShanghaiTech Campus** | `datasets/ShanghaiTech/` | **https://svip-lab.github.io/dataset/campus_dataset.html** (`shanghaitech.tar.gz`) |
| UCF-Crime | `datasets/UCF_Crime/` | https://www.crcv.ucf.edu/projects/real-world/ |

Check what is on disk:

```powershell
.venv\Scripts\python.exe main.py check-datasets
```

A missing dataset never breaks the rest of the project: the objectives that need it are recorded as
**PENDING** and no result is faked.

## 8. Checkpoints and model files

| File | In git? | How to obtain it |
|---|---|---|
| `outputs/checkpoints/*.pkl` (research models, git-ignored) | No | Train on UCSD Ped2: `python main.py train --dataset ucsd_ped2 --feature-set appearance_motion` (needs Ped2 on disk). The dashboard needs `ucsd_ped2_appearance_motion.pkl`. |
| torchvision ImageNet ResNet-18, COCO Faster R-CNN | No | Downloaded automatically into the torch cache on first use |
| S3D Kinetics-400 weights (activity lane) | No | Optional. Place in the torch cache; the app never downloads them |
| MediaPipe pose model (`models/pose/`, git-ignored) | No | Optional. Copy by hand (licence not clearly established) |

Verify every model file with the read-only checker: `python -m app.model_files` (exit code 0 means all present and matching). Details and SHA-256 values are in [app/README.md](app/README.md).

## 9. Database

* The dashboard stores its data in `app_data/app.db` (SQLite). A **fresh** database is created automatically on first start at the current schema version (**2**). Nothing needs to be imported.
* Schema version 2 adds a `media` table and `analyses.media_sha256`. The server **refuses to start** on an older database by default: it stops with an error that lists the commands below, and the file is not changed.
* Check or upgrade a database explicitly (both commands are safe to run on a copy first):

```powershell
.venv\Scripts\python.exe -m app.db_migrate --db app_data\app.db            # preview only (default)
.venv\Scripts\python.exe -m app.db_migrate --db app_data\app.db --apply    # back up, then upgrade
```

* `--apply` first writes a verified backup to `app_data/backups/` (SQLite backup API, integrity and row-count
  check), upgrades additively, and aborts if any row would be lost. Existing rows are never deleted.
* The owner's live database and personal analysis records are **not** in the repository and must never be committed.

## 10. Running the dashboard

```powershell
.venv\Scripts\python.exe -m app                 # http://127.0.0.1:8000
.venv\Scripts\python.exe -m app --port 8010     # another port
```

The server listens on `127.0.0.1` only. To test with a scratch database, set `HAD_APP_DATA_DIR` to a new folder.

## 11. Using the front end

Open http://127.0.0.1:8000, choose an image or video, and start the analysis. Progress is shown while the
job runs; cancelling is supported. Finished analyses appear in the history, with a result page, a preview,
an HTML report and a CSV export. Alerts for *potentially suspicious* results are listed separately.

Read the result as a **prompt for review**, not a verdict. The anomaly rule compares each part of a video
with the rest of that video, so an unusual event that fills most of the video is not found by it. See the
limitations in [app/README.md](app/README.md).

### Human review

Every flagged item (potential anomaly or object of concern) has a **Review** button on the overview, the alerts page,
the result page and the history. It opens the evidence frame with the AI label, time and reason, and records a human
decision with an optional explanation.

* Reviews are stored in `app_data/reviews.db`, separate from the AI results in `app.db`. They never change a detection
  and are not used for training. Include this file when you back up `app_data`.
* *Correct* and *Unusual activity* count as **Confirmed**; *Incorrect* and *Normal activity* as **Incorrect Detection**;
  *Uncertain* and *Other* as **Uncertain**.
* Reviewing an item again keeps the earlier reviews; the newest one is the current decision.
* Submitting a review also sets the alert status (confirmed, dismissed or escalated). Changing the alert status by hand
  does not create a review.

## 12. Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The suite runs offline in about 3 to 4 minutes. Last full run on the development laptop: **447 passed, 0 failed**.
A fresh clone with no datasets or checkpoint: **431 passed, 0 failed, 16 skipped**. Tests that need an optional item
are **skipped** with the reason printed, not failed: the live database (`test_db_migration.py`), the UCSD Ped2 ground
truth (`test_ucsd_ped2_ground_truth.py`), the S3D weights (`test_activity.py`), the pose environment and sample clip
(`test_pose_integration.py`), and the video-pipeline and Avenue tests that need the Ped2 checkpoint
(`test_app_pipeline_integration.py`, `test_person_avenue.py`).

Other checks:

```powershell
.venv\Scripts\python.exe -m compileall -q app src experiments main.py   # syntax of every module
node --check app\static\app.js                                           # front-end syntax (needs Node.js)
.venv\Scripts\python.exe experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py --help
```

## 13. UCSD Ped2 evaluation

The UCSD Ped2 test set has 12 videos and 2,010 frames, of which 82.0% are anomalous (1,648 frames). The
frame ranges in `UCSDped2.m` were checked against the per-frame pixel masks on all 12 clips and agree.

Saved results (`outputs/protocol_check_2026-12-19/protocol_check.md`, using the saved checkpoints; no training was run):

| Feature set | Threshold | Frame AUC | Frame F1 | Event F1 (tIoU 0.5) | False-alarm events |
|---|---|---|---|---|---|
| appearance | 1.197 | 0.776 | 0.402 | 0.091 | 0 |
| appearance + motion | 1.578 | 0.797 | 0.737 | 0.519 | 2 |
| motion only | 0.779 | 0.751 | 0.803 | 0.600 | 3 |
| *constant: flag every frame* | — | — | 0.901 | 0.917 | — |

Because 82% of the frames are anomalous, a predictor that flags everything scores higher on F1 than the
model. Read the frame AUC and the event metrics first. Protocol details: [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

Run:

```powershell
.venv\Scripts\python.exe main.py train --dataset ucsd_ped2 --feature-set appearance_motion
.venv\Scripts\python.exe main.py infer --dataset ucsd_ped2
.venv\Scripts\python.exe main.py objective1
.venv\Scripts\python.exe experiments\protocol_check\run_protocol_check.py
```

## 14. CUHK Avenue evaluation

Avenue's test set has 21 videos and 15,324 frames, of which 24.2% are anomalous. Ground truth is
per-frame pixel masks (`testing_label_mask`). The Ped2-trained model is applied to Avenue without
retraining (Objective 3).

The dashboard's within-video rule was compared with the research threshold on Avenue, with the sensitivity
presets. Saved numbers: `experiments/app_anomaly/results/app_protocol_metrics.csv` and its
[README](experiments/app_anomaly/results/README.md). Briefly: on Avenue the within-video rule gives far fewer
false-alarm frames than the absolute research threshold (FPR 0.073 against 1.000 at the research threshold
for the same model), while on Ped2 it finds fewer anomalies, because most of Ped2 is anomalous throughout.

Run:

```powershell
.venv\Scripts\python.exe main.py objective3
```

Results are summarised in `outputs/RESULTS.md`.

## 15. ShanghaiTech per-scene reference experiment (NOT RUN)

**This experiment has not been run on the real ShanghaiTech dataset.** No ShanghaiTech result exists in
this repository. The code has been checked only on a small synthetic tree that has the same folder layout;
those numbers are not evidence and are not stored.

**Question:** does a normal reference clip from each camera scene improve the anomaly rule, compared with
the current within-video rule? The design is written down **before** any data is seen:

* Pre-registered design and acceptance criteria: `outputs/shanghaitech_scene_reference_2026-12-19/acceptance_criteria.md`
  (written 2026-12-19, timestamp in `criteria_written_at.txt`).
* Design: 13 camera scenes, 5 seeds, 8 normal training clips per scene as the reference; a calibration split
  (20%) sets the threshold (99th percentile of normal scores); test labels are read only for reporting. Frame
  stride 4 (`datasets.shanghaitech.frame_stride: 4` in `configs/config.yaml`).
* Leakage checks are recorded for every run and must all pass.
* Results will be written to `outputs/shanghaitech_scene_reference_2026-12-19/` (`results.json`, `report.md`). An existing
  `results.json` is never overwritten.
* Earlier work on the same question with Ped2 and Avenue is in `experiments/reference_scene/` and
  `outputs/reference_scene_2026-12-19/`. Its conclusion was **not to change the production rule**.

**To run it (only after the dataset is on disk, see TEAMMATE_SETUP.md, section 11):**

```powershell
.venv\Scripts\python.exe experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py --help
.venv\Scripts\python.exe experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py
```

If the dataset is missing, the script stops with the download instructions, exits with code 1 and writes
nothing. Feature extraction at stride 4 takes roughly 1.5 to 2 hours on the development laptop (about 16
frames per second with ResNet-18), so run it once and let the cache do the rest. Use `--root DIR` to point
at another copy and `--out DIR` to write somewhere else.

## 16. Tests and dataset-dependent checks: what each group needs

| Group | Needs | Without it |
|---|---|---|
| Core unit and integration tests | nothing (synthetic or tiny generated data) | run |
| Video-pipeline tests (`test_app_pipeline_integration.py`) and one Avenue test | the Ped2 checkpoint in `outputs/checkpoints/` | skipped until the checkpoint is trained (TEAMMATE_SETUP.md, section 6) |
| Ped2 ground-truth test | `datasets/UCSD_Ped2/` | skipped |
| Research vs dashboard score test (`test_inference_consistency.py`) | `datasets/UCSD_Ped2/` and the Ped2 checkpoint | skipped |
| Live database test | the owner's `app_data/app.db` (not in git) | skipped |
| S3D activity test | S3D weights in the torch cache | skipped |
| Pose integration test | `.pose-venv` and the pose model | skipped |

## 17. Limitations

* **Anomaly rule.** Within-video scoring assumes that most of a video is normal. It misses events that fill
  most of a video (Ped2 is the clearest case). It is not a trained detector of specific behaviours.
* **Frozen ImageNet features** describe objects and scenes, not actions. Subtle anomalies with normal
  appearance and normal motion speed, such as loitering, are hard to detect.
* **Motion** is frame differencing, with no direction information. It assumes a static camera and is sensitive
  to camera shake and to global lighting changes. The dashboard warns when the camera seems to move.
* **Thresholds do not transfer between scenes.** The k-NN distance is absolute, so a threshold from one scene
  does not fit another. This is the problem Objective 3 and the ShanghaiTech experiment address.
* **Metrics.** Frame and event F1 depend on the anomalous share of the test set. Compare them with the constant
  baselines, and use the frame AUC and the tIoU table rather than one number.
* **Published numbers are not directly comparable.** Papers often normalise scores per video and use other AUC conventions.
* **Experimental lanes** (activity, posture, people counting, motion pattern) are not validated and are never alerts.
* **No firearm, fight, argument or fall detection.** The app reports these as not supported.
* **UCF-Crime** has video-level training labels only, so only its normal videos are used for training.
* **Hardware.** Everything runs on a CPU. Feature extraction over the full ShanghaiTech training set takes hours.

## 18. Experimental status (summary)

| Item | Status |
|---|---|
| Research pipeline, Ped2 evaluation | Run; saved results in `outputs/` |
| Avenue evaluation (Ped2 model) | Run; saved results in `experiments/app_anomaly/results/` |
| Dashboard (image and video analysis, history, reports) | Implemented and tested; the main paths were checked by hand |
| Within-video anomaly rule | Current app default; measured as above; **production defaults unchanged** |
| Reference-clip rule (Ped2, Avenue) | Investigated; **not adopted** |
| ShanghaiTech per-scene experiment | **Pre-registered; NOT run on real data** |
| Activity, posture, people counting, motion pattern | Experimental; not validated |
| Firearm detection | **Not implemented**; not claimed |

---

## Further documents

* [TEAMMATE_SETUP.md](TEAMMATE_SETUP.md): step-by-step setup for a new developer
* [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md): how the evaluation is defined
* [datasets/README.md](datasets/README.md): dataset sources and layouts
* [app/README.md](app/README.md): dashboard details, model files, experimental lanes, settings
* [app/FIREARMS.md](app/FIREARMS.md): what is and is not detected
* [colab/README.md](colab/README.md): running the research pipeline on Google Colab
* [experiments/reference_scene/README.md](experiments/reference_scene/README.md): the reference-clip investigation
* [outputs/RESULTS.md](outputs/RESULTS.md): combined research results
