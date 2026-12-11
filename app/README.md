# Surveillance dashboard (image and video analysis)

A local web application built on the research pipeline in `src/`. Upload an
image or a video and get people counts, detected objects, unusual segments
with timestamps, representative frames, alerts and reports. Everything runs on
the CPU; nothing leaves the machine.

## Run

```bash
# once, inside the project's virtual environment
pip install -r requirements.txt

python -m app                 # then open http://127.0.0.1:8000
```

The first analysis downloads the COCO detector weights (about 74 MB, into the
torch cache in your user folder) and loads the models, so it takes about 10 s
longer than later ones.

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
| Decision engine | rules in `app/decision.py` | anomaly z, detector confidence and speed are kept separate; alerts need agreeing evidence |

### Decision categories

- **Normal activity** — nothing stood out.
- **Insufficient evidence** — video too short (< 4 s) for the anomaly model.
- **Supported activity** — fast movement measured by tracking; informational, not an alert (running is context-dependent).
- **Unclassified anomaly** — the anomaly model finds a segment unusual for this video, but the type is not recognised → review.
- **Potentially suspicious** — anomaly and fast movement / object of concern agree in time, or an object of concern is detected repeatedly → alert / review.

### Not supported (never reported as detected)

Fighting, physical altercations, snatching, firearm detection or pointing, and
walking / standing / sitting classification. These need temporal action or
pose models trained and validated on suitable data (e.g. RWF-2000 or UCF-Crime
for fights, a dedicated weapon-detection dataset for firearms). Such events may
still appear as an *unclassified anomaly* if they make a segment unusual.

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

## Settings

`configs/app.yaml`: detector sampling rate, anomaly sampling rate, robust-z
threshold, tracking speeds, upload limit, data folder. The dashboard exposes
the detector sampling (Fast 1 fps / Balanced 2 fps / Detailed 4 fps) and the
anomaly sensitivity (z ≥ 3.0 / 3.5 / 4.5) per upload.

Uploads, results and the SQLite history are stored in `app_data/`
(git-ignored). Delete that folder to reset the dashboard.

## Known limitations

- CPU speed: a video takes roughly 5–8× its duration on "Balanced" (i5-8265U), less on "Fast".
- Within-video calibration assumes most of the video is normal; a video that
  is anomalous from start to end cannot be flagged this way.
- The anomaly model was trained on one campus walkway (UCSD Ped2); it says
  *that* something is unusual, not *what* it is.
- People far from the camera (< ~40 px tall) are often missed and are ignored
  for speed estimation.
