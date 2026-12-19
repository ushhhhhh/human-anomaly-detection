# EXPERIMENTAL: per-person anomaly scoring on CUHK Avenue

**Status: implemented and tested locally (48 tests in `tests/test_person_avenue.py`). Not run.** No dataset has been
staged, no weights downloaded, nothing uploaded to Google Drive, and no Colab run has happened. Every stage waits
for approval.

This folder is separate from the application. Nothing in `app/` or `src/` imports it. The Colab code bundle
includes it, so the experiment can run on Colab. Datasets, weights and outputs stay in Google Drive and Colab.

## What is tested

Whole-frame scores (the research model) are compared with per-person scores. A person's score comes from the
same normality model, applied to a crop of that person, plus the motion inside the box. The question is whether
per-person scores give a better answer than whole-frame scores on Avenue.

Protocol decided before any result was seen (see `BATCH3_AVENUE_COLAB_PLAN_2026-12-14.md`):

| Set | Clips | Used for |
|---|---|---|
| Fit | 12 training clips (all except 06, 07, 08, 10) | fitting the in-domain normality models |
| Calibration | training 06, 07, 08, 10 (normal) | the operating thresholds, and nothing else |
| Test | all 21 testing clips | evaluation only; labels are read after the thresholds are frozen |

Calibration clips 06, 07, 08 and 10 are the four clips Objective 3 used for its target validation. The seeded
selection (`split_train_val`, seed 42) returns exactly these four.

## Stage order (as approved)

The notebook and the command line run the same stages in this order:

1. **Dataset and annotation checks.** Drive check (names, sizes, expected SHA-256 from `SHA256SUMS`; reads no
   archive content), dataset staging (copy from Drive, verify SHA-256, extract; a valid copy is reused), and
   `check` (layout and file names; reads no masks).
2. **Reproduce Objective 3 (label-free part).** `precheck` checks the Ped2 checkpoints (full SHA-256, feature set,
   validation videos) and recomputes the appearance + motion threshold from the checkpoint's own validation scores.
   It must match 1.578. **It reads no test labels.** The full metric reproduction (frame AUC 0.845, F1 0.390,
   FPR 1.000) needs test labels, so it runs in stage 6, after the freeze.
3. **Extract features.** `features`. No labels.
4. **Fit the models** on the 12 approved training clips. `fit-freeze`.
5. **Calibrate and freeze thresholds** on the 4 calibration clips. Written once to `thresholds.json` with a digest.
6. **Evaluate on test data.** `test`: scores first (no labels), then labels one clip at a time through the gate, then
   the metric reproduction check, then the tables.
7. **Tables, graphs and logs.** `RESULTS.md`, `table_a/b/c.csv`, `association.json`, `graphs/*.png`,
   `access_log.jsonl`, `manifest.json`. The notebook then copies the run folder to Drive as a new `runs/run_<stamp>`
   folder and refuses to overwrite one.

## Model weights

Two pretrained weights are used. Nothing is downloaded until `DOWNLOAD_WEIGHTS = True` is set in the notebook.

| Role | File | torchvision enum | URL | 8-hex prefix | Bytes |
|---|---|---|---|---|---|
| Person detector (COCO) | `fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` | `FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1` | `https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` | `fb6a3cc7` | 77,844,807 |
| Appearance (ImageNet, ResNet-18) | `resnet18-f37072fd.pth` | `ResNet18_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/resnet18-f37072fd.pth` | `f37072fd` | 46,830,571 |

Full SHA-256 of the laptop copies (cross-check, not an official checksum):
- detector `fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533`
- ResNet-18 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`

**Verification.** torchvision checks the first 8 hex digits of each download against the file name
(`check_hash=True`), so a corrupted or altered file is rejected. torchvision does not publish full SHA-256 values, so
after the download `weights.verify_cache()` compares the size, the prefix and the full SHA-256 with the values above.
A Colab file that does not match the laptop copies is reported as not verified. `verify_cache()` only reads files.

## Compared variants

1. **Reproduction.** The Ped2 appearance + motion checkpoint on Avenue, with its Ped2 threshold (checked in stage 2
   and in full in stage 6).
2. Reference: the Ped2 checkpoint, appearance only.
3. In-domain whole-frame models: appearance, motion, appearance + motion.
4. In-domain per-person models: appearance, motion, appearance + motion.
5. The application's rule, reproduced: Ped2 checkpoint, sampling every 5 frames, motion over 0.1 s, within-clip
   robust z ≥ 3.5, Gaussian smoothing over 1.5 s.
6. Flag every frame (no model). Its F1 depends only on the anomaly share, so it is the floor to beat.

Per-person and whole-frame rows are compared on the same sampled frames: those with at least one measurable person.

## Metrics

- Frame level: AUC on the smoothed score; precision, recall, F1 and FPR on the frames covered by the final events.
- Event level: one-to-one greedy matching at tIoU 0.1, 0.25, 0.5 and 0.75; false alarms are events that overlap no
  anomaly at all.
- Threshold sensitivity: thresholds at the 90, 95, 97.5, 99 and 99.5 percentiles of calibration scores. Reported,
  never used to choose the operating point, which is fixed at the 99th percentile.

## Anomaly-region overlap (not tracking accuracy)

Avenue's masks show where anomalous pixels are in each frame. They do not say which person they belong to. So:

- A person "covers" an anomaly when its box contains at least 50 % of the anomaly pixels.
- Among anomalous sampled frames with a measurable person, the **top-scoring** person's box is checked.
- The random baseline is the exact expected rate for a person picked uniformly among the measurable people.

This is **not** a tracking-accuracy result. No track-level annotation exists for Avenue, so identity, ID switches and
fragmentation are never measured.

## Graphs

`graphs/table_a_frame_and_event_f1.png`, `graphs/table_b_person_vs_whole.png`, `graphs/table_c_sensitivity.png`, and one
`graphs/timeline_<clip>.png` for the first test clip with ground-truth anomalies (shaded red). Per-person scores are
drawn as dots at the sampled frames only.

## Leakage safeguards

Enforced in code (`evaluate.py`), not just by convention:

1. `calibration_thresholds()` rejects any clip that is not a calibration clip.
2. `RunGate.freeze()` writes `thresholds.json` once, with a SHA-256 digest. It refuses to overwrite it, refuses a clip
   set other than the four calibration clips, and refuses if a test label was already read in this run.
3. `RunGate.open_test_labels()` is the only route to test labels. It requires a valid frozen file, and it writes to
   `access_log.jsonl` before every read.
4. `evaluate_test()` takes the frozen thresholds, not calibration data.
5. `RunGate.load_frozen()` detects any edit to `thresholds.json` after freezing.
6. `stage_precheck()` logs its start and end, and a test checks that no `test_labels_read` entry appears in its log.

Because of (2) and (3), the full metric reproduction runs after the freeze, not before it, since it reads test labels.
The precheck's threshold comes from Ped2 validation data, so it does not depend on Avenue at all.

## Files

| File | Purpose |
|---|---|
| `protocol.py` | fixed split and clip keys; `validate_split()` |
| `masks.py` | Avenue mask reader (`volLabel`), frame flags, box coverage |
| `persons.py` | copies of the app's detector and tracker (the bundle excludes `app/`); crop geometry |
| `features.py` | whole-frame features (research code, cached there); per-person features (new, cached) |
| `app_rule.py` | the application's sampling, motion offset and calibration, reproduced; `app_calibrate` is a copy |
| `evaluate.py` | fitting, calibration thresholds, the freeze gate, person series, metrics, association, tables |
| `weights.py` | weight sources, versions, checksums; read-only verification (never downloads) |
| `graphs.py` | the table and timeline graphs (PNG) |
| `run_avenue.py` | command line: `check`, `precheck`, `features`, `fit-freeze`, `test`, `all` |
| `colab_setup.py` | Colab recovery: Python and pin check, code and checkpoint restore (verified), Avenue staging (skips complete folders) |
| `avenue_person_experiment.ipynb` | Colab notebook; every switch starts as `False`; set up first, then the stages |
| `../../configs/person_avenue.yaml` | experiment settings; copies of app values are checked by tests |

## Colab: restoring the environment after a restart

Colab's `/content` is wiped on every restart. The notebook rebuilds it from Google Drive in one pass:

1. **Python and scikit-learn.** `scikit-learn 1.10.0` is installed because the Ped2 checkpoints were saved with it
   (Colab's default was 1.6.1). That version needs **Python 3.12 or newer**; the notebook stops on an older runtime.
   If an older scikit-learn is already loaded in the session, the notebook asks for a runtime restart.
2. **Drive.** The project folder is found by name, ignoring capitals (`HAD_anomaly` or `HAD_Anomaly`).
3. **Code.** `code/had_code_person_avenue.zip` is unpacked into `/content/had_code`. The notebook refuses an older
   bundle (one without the experiment files) and says how to rebuild it.
4. **Checkpoints.** The two Ped2 checkpoints are copied from `outputs/checkpoints/` to the code folder. Each copy is
   checked against the laptop file's size and SHA-256. A different file is an error.
5. **Avenue dataset.** `datasets/Avenue_Dataset.zip` is extracted to `/content/data/avenue` if the videos are incomplete
   (16 training, 21 testing). `datasets/ground_truth_demo.zip` supplies the 21 label masks; if it is missing, the setup
   says so and the test stage does not run. A complete folder is never copied again.
6. **Weights.** Colab's torch cache is also wiped. Feature extraction stops with a message if the weights are missing;
   set `DOWNLOAD_WEIGHTS` to download them (approval needed).

Run the switch cell, set `MOUNT_DRIVE`, `INSTALL_DEPS` and `SETUP_ENVIRONMENT` to `True`, and run the cells from the top.

## Running

Local commands (for checks on the laptop; the real run is in Colab):

```
.venv\Scripts\python.exe -m experiments.person_avenue.run_avenue check
.venv\Scripts\python.exe -m experiments.person_avenue.run_avenue precheck   --run-dir outputs\person_avenue\run_X
.venv\Scripts\python.exe -m experiments.person_avenue.run_avenue features   --run-dir outputs\person_avenue\run_X
.venv\Scripts\python.exe -m experiments.person_avenue.run_avenue fit-freeze --run-dir outputs\person_avenue\run_X
.venv\Scripts\python.exe -m experiments.person_avenue.run_avenue test       --run-dir outputs\person_avenue\run_X
```

`check` reads only file names and video headers, never masks. Use a new run folder for every run. A run folder that
already exists is never overwritten by the notebook's save step.

## Before any run (approval gates)

Each of these waits for your explicit approval. None has been done.

1. Set up the environment (`SETUP_ENVIRONMENT`): restore the code and checkpoints from Drive and stage the Avenue archives
   from Drive, not from the laptop. The setup reports which files are present or missing.
2. Approve the two weight downloads (`DOWNLOAD_WEIGHTS`), listed above.
3. Approve each Google Drive upload, including the Ped2 checkpoint and `ground_truth_demo.zip` if they are missing.
4. Approve the precheck, then features, fit-freeze and test, one at a time.

## Limits and open points

- One dataset, one run, no repeats, no confidence intervals.
- Motion: research pairs consecutive frames. Avenue is 25 fps, so a consecutive pair is 0.04 s apart. Ped2 was about
  10 fps. This is a known difference, not corrected.
- The per-person motion uses the same box in both frames. A person who moves quickly leaves the box behind, so the motion
  descriptor is weaker for fast movers. This is a known limitation of the design.
- The detector is COCO-trained and runs every 5th frame. Missed detections are not scored at all.
- The person score is the maximum over people, so a frame with many people has more chances to score high.
- `loadmat` reads a whole clip's masks at once (about 330 MB of uint8 for the longest clip).
- The detector class caches one model for the process, so the first instance's settings apply to all.
- Weight checksums: no official full SHA-256 is published, so the full values above are cross-checks against the
  laptop copies, not official checksums.
- No claim is made that per-person scoring is better or worse until the results are read.
