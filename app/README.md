# Surveillance dashboard (image and video analysis)

A local web application built on the research pipeline in `src/`. Upload an
image or a video and get people counts, detected objects, unusual segments
with timestamps, representative frames, alerts and reports. Analysis runs on the
CPU on your machine, and uploaded videos are not sent anywhere. The exception is
the pretrained model weights: a few files are downloaded once from PyTorch's
download servers if they are not already in your local cache. See
[Model files and setup](#model-files-and-setup).

## Run

```bash
# once, inside the project's virtual environment
pip install -r requirements.txt

python -m app                 # then open http://127.0.0.1:8000
```

The first analysis loads the models, so it takes about 10 s longer than later
ones. If the weights are not in the torch cache yet, the first run also downloads
the COCO detector weights (about 78 MB) and the ImageNet ResNet-18 weights (about
47 MB) from PyTorch's servers. Once they are cached, the application needs no
network connection for analysis.

## Model files and setup

Check every model file with the read-only checker. It hashes local files and
downloads nothing:

```bash
python -m app.model_files        # exit code 0 = every file present and matching
```

| File | Used for | Where it comes from | SHA-256 (expected) |
|---|---|---|---|
| `fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` (77.8 MB) | people and COCO object detection | torchvision COCO_V1 weights, downloaded by torchvision on first use | prefix `fb6a3cc7` (full hash `fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533`) |
| `resnet18-f37072fd.pth` (46.8 MB) | appearance features of the research model | torchvision IMAGENET1K_V1 weights, downloaded on first use | prefix `f37072fd` (full hash `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`) |
| `s3d-d76dad2f.pth` (33.5 MB) | experimental activity recognition | torchvision KINETICS400_V1 weights; the application never downloads this file | prefix `d76dad2f` (full hash `d76dad2f4b2a6701ad7f64e85b294b2d1989f1ea0d3f8b240446ed2152850bbb`) |
| `outputs/checkpoints/ucsd_ped2_appearance_motion.pkl` (0.86 MB) | anomaly scoring (ResNet-18 + motion → PCA → k-NN) | written by the research training step on UCSD Ped2 normal clips | `44155f6a591cc93900df131a321cec7a16729baf9ddfb705b4eedc194ed30cb8` |
| `models/pose/pose_landmarker_lite.task` (5.8 MB) | experimental sitting / standing / walking | Google MediaPipe model, copied in by hand; the application never downloads it; licence not clearly established | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` |

The three torchvision files live in the torch cache: `%USERPROFILE%\.cache\torch\hub\checkpoints\`
on Windows (or `$TORCH_HOME/hub/checkpoints` if `TORCH_HOME` is set). The
checkpoint and the pose model are project files. They are git-ignored, so they
are not in the repository and must be placed locally.

**Setting up a fresh copy of the project**

1. Clone the repository and install `requirements.txt` into `.venv` (see Run above).
2. Put `ucsd_ped2_appearance_motion.pkl` into `outputs/checkpoints/`. Without it,
   video analysis fails with an error. Image analysis still works; its anomaly
   reference is shown as an error.
   To regenerate it instead, run `python main.py train --dataset ucsd_ped2 --feature-set appearance_motion`.
   That needs the UCSD Ped2 dataset on disk. The regenerated file can differ
   from the one above, so run `python -m app.model_files` afterwards and record its hash.
3. Optional: place `pose_landmarker_lite.task` in `models/pose/` for the experimental posture lane.
   Without it, that lane reports an error and the rest of the analysis still runs.
4. Run `python -m app.model_files`. Each line should read `[ok]`.

Weights are downloaded only when the application first needs them and they are
missing. Any download of a new model or dataset needs explicit approval, and the
application never downloads S3D or MediaPipe weights itself.

## Queue, progress and cancelling

Uploaded videos are analysed one at a time, in arrival order, by one worker.
While an upload is sent, the page shows the byte progress. After the upload, the
analysis page shows:

- **Queue position** while the video waits ("Next in the queue", or how many are ahead).
- **Progress** of the analysis, and a rough **time left** once 5 % is done. It is an
  estimate from the speed so far; a later stage can make it longer.
- **Cancel analysis**. A waiting video is removed from the queue and never starts.
  A running video stops at its next progress update (about every half second of
  processing, and at the start of each later stage). A pose or activity step that is
  already running finishes first, so cancelling can take a little longer then.
  A cancelled analysis keeps no result. Its record can be deleted like any other.

## What it does

| Input | Result |
|---|---|
| Image | People count with boxes, COCO objects, objects of concern (knife, scissors, baseball bat), status *normal* / *potentially suspicious*. Activities and anomaly scores are **not** produced for a single image (see below). |
| Video | Validation and browser preview (VP8 WebM if the codec is not browser-friendly), people per frame and tracked people, objects, fast-movement episodes, unusual segments from the research anomaly model, events with timestamps and annotated frames, alerts, CSV / printable report. Click an event or the timeline to jump to that moment. |

### Models

| Part | Model | Notes |
|---|---|---|
| People & objects | torchvision Faster R-CNN MobileNetV3-Large FPN, COCO | ~1 s per frame on an i5-8265U at a 480 px short side; no firearm class |
| Tracking | greedy centre-distance tracker (`app/detection.py`) | no re-identification: "tracked people" is approximate |
| General anomaly | **research model** — ResNet-18 + frame-difference motion → PCA → k-NN, fitted on UCSD Ped2 normal clips (`outputs/checkpoints/ucsd_ped2_appearance_motion.pkl`) | calibrated **within each video** (robust z-score), because Objective 3 showed absolute Ped2 thresholds fail on new scenes |
| Activity (experimental) | torchvision S3D, Kinetics-400, pretrained and frozen (`app/activity.py`) | only running and boxing are mapped; 3-second windows every 2 s; cached weights (`s3d-d76dad2f.pth`), never downloaded at run time; not evaluated on labelled clips |
| Decision engine | rules in `app/decision.py` | anomaly z, detector confidence and speed are kept separate; alerts need agreeing evidence; activity never creates an alert |

### Decision categories

- **Normal activity** — nothing stood out.
- **Insufficient evidence** — video too short (< 4 s) for the anomaly model.
- **Supported activity** — fast movement measured by tracking; informational, not an alert (running is context-dependent).
- **Activity (experimental)** — running or boxing recognised by the S3D model in enough windows; shown separately, informational, never an alert.
- **Potential anomaly** (review, not an alert) — the anomaly model finds a segment that differs from the rest of the same video, but the type of activity is not recognised. It is not a confirmed abnormal event. Fast movement that happens during such a segment is shown as context only: running is normal, so it does not raise the level.
- **Potentially suspicious** (alert / review) — an object of concern (e.g. knife, scissors, bat) overlaps an unusual segment in time, or an object of concern is detected repeatedly. Fast movement alone never creates an alert, and neither does camera movement.

### Not supported (never reported as detected)

Fighting, physical altercations, snatching, firearm detection or pointing, and
walking / standing / sitting / falling classification. These need temporal action or
pose models trained and validated on suitable data (e.g. RWF-2000 or UCF-Crime
for fights, a dedicated weapon-detection dataset for firearms). Such events may
still appear as a *potential anomaly* if they make a segment differ from the rest of the video.

Kinetics-400 has no walking, standing, sitting, falling or fighting class, so
the activity model cannot report them. Wrestling, arm wrestling, sword fighting
and slapping exist in Kinetics but are deliberately **not** mapped to any
surveillance label. See the next section.

## Activity recognition (experimental)

`app/activity.py`, shown on the video page as **Activity (experimental)** and
on the Models page. It is separate from the anomaly model and from the decision
engine: it never creates an alert, never changes an anomaly threshold and does
not count as evidence for "potentially suspicious".

- **Model:** torchvision S3D trained on Kinetics-400 (pretrained, frozen; no
  fine-tuning). Weights are read from the local torch cache. If they are
  missing, the card shows *unavailable*; the app never downloads them. The file
  is checked against its SHA-256 prefix `d76dad2f` before loading.
- **Mapping (fixed, reviewed):** *running* = Kinetics "jogging" or "running on
  treadmill"; *boxing / punching* = "punching bag" or "punching person (boxing)".
  Every other Kinetics class is ignored.
- **Windows:** 16 frames over 3 s, one window every 2 s, resized to 256 px and
  centre-cropped to 224 px with Kinetics mean/std. A window counts only if its
  top-1 class is mapped and has probability >= 0.5. A label is reported only if
  it appears in >= 40 % of windows. Otherwise the status is *insufficient
  confidence* or *not recognised*.
- **Length:** the first 120 s are analysed (`activity.max_seconds`). The result
  says when a video was cut.
- **Statuses:** recognised, not recognised, insufficient confidence,
  insufficient evidence (video shorter than one window, empty or unreadable),
  unavailable (weights missing), error, disabled.
- **Timestamps:** each reported segment gives the start and end of its
  consecutive matching windows.
- **Cost:** about 2–3 s of CPU per window on the development laptop, so a
  two-minute clip takes a few minutes.

**Evaluation status:** not evaluated on labelled activity clips. On the one
boxing / sparring video tested, the model did *not* recognise boxing (best
boxing class ranked third, average top confidence 0.41). Running has not been
tested because no running clip was available locally. The manual activity
dataset pipeline in `experiments/activity/` has no labelled clips yet.

## Experimental: sustained upper-body movement

`app/gesture.py`, shown on the video page with an **Experimental** badge.
It describes movement only (e.g. "Sustained upper-body movement detected for
2 people (3.0-7.5 s)"). It does **not** identify arguing, fighting, aggression
or suspicious behaviour, is not used by the decision engine and never creates
an alert. Anomaly thresholds are unchanged.

How it works: on each detector sample, frame differencing (0.1 s apart) inside
each person's upper-body region (top 60 % of the box, widened for the hands;
pixels in other people's boxes excluded), compared with the background. It
counts only while the person stays in place: box speed <= 0.35 body-heights/s
**and** the legs move less than half as much as the upper body. The leg check
is applied only when the lower body is genuinely visible (box not touching the
frame edge, full-body shape, not covered by another person or by furniture /
vehicles from the detector). Otherwise the person is shown as
"Not measurable - lower body obstructed".

Evaluation (raw measurements of 8 videos, first 45 s; 2 detector samples/s):

| Approach | False observations in 7 Avenue videos | Uploaded close-up video (3 people, legs hidden) |
|---|---|---|
| No walking check beyond box speed | 5 (walkers in train 02, test 05, test 06; whole-body movement in test 05) | 1 person |
| Leg check always | 0 | "no movement" (wrong: legs not visible) |
| Box-growth check instead of legs | 1 (man walking towards the camera, test 06) | "no movement" (wrong) |
| **Leg check only when visible (implemented)** | **0** | **all 3 people "not measurable - lower body obstructed"** |

Limitations: no pose model (the region is a box heuristic); in the evaluated
real videos no person with fully visible legs moved their upper body in
place, so real-world sensitivity is shown only by the synthetic tests
(`tests/test_gesture.py`); close-ups, seated people and crowds are usually
not measurable.

## People counting (approximate unique estimate)

Two numbers are shown and never mixed:

- **Visible per frame** (max and median, from `people_series`): how many people the
  detector found in each sampled frame. Exact for that frame, up to detector misses.
- **Unique people (approx.)**: distinct tracked people across the video. A track counts
  if it has at least 3 detections lasting at least 1.0 s (`people:` in `configs/app.yaml`).
  Brief one-off detections are excluded and reported. Arrivals and departures are
  counted only away from the video edges.

Limits: the tracker is not a re-identification model. A person hidden for longer than
the 1.5 s track gap, or who leaves and returns, is counted again. The report flags the
estimate as approximate when many detections are low-confidence or many tracks are brief.
No counting accuracy has been evaluated on labelled footage.

## Sitting / standing / walking (experimental, not validated)

`app/posture.py` turns pose landmarks into labelled windows; `app/pose_bridge.py` runs the
pose worker that produces the landmarks; `app/pose_worker.py` runs MediaPipe Pose Landmarker
(lite) in its own environment.

- lower body not visible -> **not measurable** (a seated or cropped person is never assumed standing);
- standing or sitting from the knee-to-hip height ratio (torso lengths); being stationary is not evidence of sitting;
- walking needs sustained hip movement and visible ankles;
- labels are decided per 2 s window; short segments are dropped, so labels do not flicker;
- the posture result is separate from the anomaly decision and never creates an alert.

**Status:** thresholds are provisional and **not validated** on labelled clips. On the sample
clips tested so far, no standing or sitting label was produced (standing people fell between the
provisional cut-offs, reported as "uncertain"); some walking segments appeared, including during
sparring footwork, which is a known false-positive risk. No accuracy is claimed.

### Pose environment (sitting / standing / walking)

MediaPipe is kept out of the main `.venv` because it installs an OpenCV build that conflicts
with the project's. It lives in `.pose-venv` inside the project folder and is never committed.

Set up (Windows, PowerShell, from the project folder; Python 3.12 is recommended):

```powershell
py -3.12 -m venv .pose-venv
.pose-venv\Scripts\python.exe -m pip install --upgrade pip
.pose-venv\Scripts\python.exe -m pip install -r requirements-pose.txt
```

Model file (local only, about 5.8 MB, not committed): download
`https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task`
into `models/pose/`, then check its SHA-256 is
`59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`:

```powershell
New-Item -ItemType Directory -Force models\pose | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -OutFile models\pose\pose_landmarker_lite.task
(Get-FileHash models\pose\pose_landmarker_lite.task -Algorithm SHA256).Hash
```

Check the setup: `.pose-venv\Scripts\python.exe app\pose_worker.py --check --model models\pose\pose_landmarker_lite.task`
(prints `"ok": true` when MediaPipe, OpenCV and the model are present).

Paths are configurable: `posture.python` and `posture.model_path` in `configs/app.yaml`, or the
environment variables `HAD_POSE_PYTHON` and `HAD_POSE_MODEL`. Nothing is hard-coded to one computer.
If the environment or model is missing, the video result says so and the rest of the analysis is unchanged.

**Cost (measured on this laptop, CPU):** worker start-up including the environment check ~2.9 s;
pose inference ~80–140 ms per sampled frame at the detector rate (2 frames/s); worker peak memory
~180–280 MB. On the 12 s Avenue clip the whole pipeline took 66.0 s without the posture lane and
71.4 s with it. Anomaly events and the decision were identical in both runs.

## Motion-pattern check (experimental, on demand, not validated)

A separate check of measured visible motion (Farneback optical flow over 1-second windows),
from `experiments/motion_pattern/`. It runs only when you press **Run motion-pattern check**
on a finished video analysis. It is never run automatically after an upload.

- Shown as a separate card labelled *Motion-pattern check · EXPERIMENTAL – NOT VALIDATED*.
- Outcomes: `POTENTIAL ANOMALY DETECTED – REVIEW REQUIRED` (only when the defined rule is met),
  `ORDINARY MOTION`, or `INSUFFICIENT EVIDENCE` (for example, camera motion in most windows).
- Shows timestamps and the measured features (`mean_motion`, `sudden_change`, `regions`) only.
  It does not infer fighting, violence, aggression, arguments, shouting, facial expressions or
  physical contact.
- Stored in `motion.json` inside the analysis folder. Earlier runs are kept until a new run
  finishes; the card says whether it shows the latest run or an earlier one. Failed runs are
  recorded in `motion_error.json` and do not remove an earlier result.
- It does not change `result.json`, alerts, statistics, the event list, the printable report or
  the CSV exports. Its output cannot create or change an alert.
- Endpoints: `GET /api/analyses/{id}/motion` (status and latest result),
  `POST /api/analyses/{id}/motion` (start a run; 202, or 409 if one is already running).

## Settings

`configs/app.yaml`: detector sampling rate, anomaly sampling rate, robust-z
threshold, tracking speeds, upload limit, data folder. The dashboard exposes
the detector sampling (Fast 1 fps / Balanced 2 fps / Detailed 4 fps) and the
anomaly sensitivity (z ≥ 3.0 / 3.5 / 4.5) per upload.

Uploads, results and the SQLite history are stored in `app_data/`
(git-ignored). Delete that folder to reset the dashboard.

## Firearms and weapons: not detected

The application does **not** detect firearms or weapons. The COCO detector has no
firearm class, so a visible handgun is not reported. See [FIREARMS.md](FIREARMS.md)
for the reason, the planned open-vocabulary approach and the evaluation plan.
Weapon detection is a future enhancement and is not part of the current results.

## Known limitations

- Cancelling a running video takes effect at the next progress update. Inside a long
  pose or activity step it waits for that step to return.
- The time-left estimate is a rough guide and is not validated.
- Videos are analysed up to 10 minutes long by default. Analysis runs at about 5–8× the
  video length on the laptop, so a 10-minute video can take about an hour. Lowering that
  default is a product decision, not made in this change.
- Baseline: on the UCSD Ped2 test set, flagging every frame gets frame F1 0.901 and
  event F1 1.000 at tIoU 0.1. The research models score lower F1 than that reference,
  so their value is in ranking frames (frame AUC 0.75–0.80, above chance) and in
  their lower false-positive rate, not in beating the baseline. See
  [outputs/RESULTS_READING_NOTES.md](../outputs/RESULTS_READING_NOTES.md).
- CPU speed: a video takes roughly 5–8× its duration on "Balanced" (i5-8265U), less on "Fast".
- Within-video calibration assumes most of the video is normal; a video that
  is anomalous from start to end cannot be flagged this way. On the UCSD Ped2 test
  clips (most frames anomalous) the app rule finds far fewer events than the research
  threshold (event F1 0.143 vs 0.519); on Avenue it has fewer false alarms (frame FPR 0.07
  vs 1.00 for the research threshold). See `experiments/app_anomaly/results/README.md`.
- "Normal" means nothing stood out from the rest of the same video. It is not a
  guarantee that nothing unusual happened.
- A moving camera changes what the anomaly model sees. The camera warning is shown
  on events, but no labelled moving-camera data exists to measure its effect.
- The anomaly model was trained on one campus walkway (UCSD Ped2); it says
  *that* something is unusual, not *what* it is.
- People far from the camera (< ~40 px tall) are often missed and are ignored
  for speed estimation.
- Activity recognition is frozen Kinetics-400 with two mapped labels. It is
  not validated on surveillance footage and is not evidence of violence.
