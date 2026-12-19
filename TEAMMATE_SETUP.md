# Teammate setup: from a fresh clone to a running system

This guide is for a developer who has never set this project up. It starts from an empty folder
on a Windows 10 or 11 laptop and ends with the dashboard running, the tests passing, and the
experiments ready to run. Commands are for **Windows PowerShell**. Run every command from the
project folder unless it says otherwise.

Nothing here needs the owner's laptop, database, Python environment or files. Everything that is
not in Git is listed in section 12 with how to get it.

> **Not yet run:** the ShanghaiTech per-scene experiment has **not** been run on the real dataset.
> Section 11 explains what to do when you choose to run it. Do not report results from it until it has been run.

---

## 0. What you will end up with

- [ ] The project cloned from GitHub
- [ ] A Python 3.12 environment in `.venv` with the dependencies installed
- [ ] The test suite passing (optional data tests are skipped, not failed)
- [ ] UCSD Ped2 on disk, and the research checkpoint `outputs\checkpoints\ucsd_ped2_appearance_motion.pkl` (needed by the dashboard's video analysis)
- [ ] The dashboard running at http://127.0.0.1:8000
- [ ] (Optional) Avenue, and ShanghaiTech when you decide to run that experiment

## 1. Prerequisites

| Need | Why | How to get it |
|---|---|---|
| Windows 10 or 11, 64-bit | tested on Windows 11 | — |
| **Git for Windows** | to clone | https://git-scm.com/download/win |
| **Python 3.12** (64-bit) | the version the project is tested with | https://www.python.org/downloads/ (tick "Add python.exe to PATH", or install the `py` launcher) |
| About 6 GB free disk space | environment (about 1.5 GB) plus datasets (UCSD Ped2 and Avenue together are a few GB; ShanghaiTech is the largest) | — |
| Internet access, once | torchvision downloads the ImageNet ResNet-18 and COCO detector weights into your user cache on first use | — |
| Node.js (optional) | only for the front-end syntax check `node --check` | https://nodejs.org/ |

Check Python first:

```powershell
py -3.12 --version          # should print Python 3.12.x
```

If `py` is not found, use `python --version` instead. If neither prints 3.12, install Python 3.12 before continuing.

## 2. Clone the repository

```powershell
cd $HOME\Documents
git clone https://github.com/ushhhhhh/human-anomaly-detection.git
cd human-anomaly-detection
git log --oneline -1
```

Work from a folder that is **not** synced by OneDrive (or pause OneDrive sync for this folder). Sync
tools can lock or rename large files during a run.

## 3. Create the environment and install the dependencies

Do **not** activate the virtual environment. Use its Python directly. This avoids PowerShell's script policy.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` already points pip at the PyTorch **CPU** package index, so no extra option is needed.
The install is about 1.5 GB and can take several minutes.

For the exact versions the project was developed with (recommended for reproducing numbers):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Only use one of the two, in a fresh `.venv`. Do not install the MediaPipe pose environment into `.venv` (see section 10).

**Check the install:**

```powershell
.venv\Scripts\python.exe -c "import torch, torchvision, cv2, sklearn, fastapi, uvicorn; print('torch', torch.__version__, '| sklearn', sklearn.__version__)"
```

Expected: a line starting `torch 2.`. If it fails, see section 13.

## 4. Run the tests (before any data is present)

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: **all tests pass** and the summary ends with `passed`, with **no failures**. Tests that need an optional item
are reported as skipped. They are not failures. The groups and what they need are in
[README.md](README.md), section 16.

Measured results (Python 3.12, CPU, Windows 11):

* **Fresh clone, nothing else copied in** (no datasets, no checkpoint, no database): **431 passed, 0 failed, 16 skipped.**
  The skips are the optional items named in the reasons printed by pytest.
* **Development laptop** (UCSD Ped2, Avenue and the trained checkpoint present): **447 passed, 0 failed.** Your count depends
  on which optional items you have; it should never show a failure.

If you see a **failure**, send the full output to the project owner before changing anything.

Optional front-end syntax check:

```powershell
node --check app\static\app.js
```

Expected: no output and exit code 0.

## 5. Datasets: what you need and where to put it

Datasets are **never** in Git. Use the official sources only; do not use re-packaged copies with changed labels.

| Dataset | Needed for | Official source |
|---|---|---|
| **UCSD Ped2** | the research checkpoint (the dashboard's video analysis), Objectives 1 and 2, the Ped2 protocol check | http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm (`UCSD_Anomaly_Dataset.tar.gz`) |
| CUHK Avenue | Objective 3, the Avenue dashboard-rule evaluation, the Avenue experiments | http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html (`Avenue Dataset.zip` and `ground_truth_demo.zip`) |
| **ShanghaiTech Campus** | the ShanghaiTech per-scene experiment only | **https://svip-lab.github.io/dataset/campus_dataset.html** (`shanghaitech.tar.gz`) |
| UCSD Ped1, UCF-Crime | optional, other experiments | see [datasets/README.md](datasets/README.md) |

The loaders search inside each dataset folder, so an extra top-level folder from the archive is fine.

### 5.1 UCSD Ped2 (start here)

1. Download `UCSD_Anomaly_Dataset.tar.gz` from the official page above.
2. Extract it into `datasets\UCSD_Ped2\`. Windows 10 and 11 include `tar`:

   ```powershell
   New-Item -ItemType Directory -Force datasets\UCSD_Ped2 | Out-Null
   tar -xzf "$HOME\Downloads\UCSD_Anomaly_Dataset.tar.gz" -C datasets\UCSD_Ped2
   ```

   (Adjust the download path if the file is elsewhere. 7-Zip also works: extract into `datasets\UCSD_Ped2\`.)
3. Check that these exist (an extra top-level folder such as `UCSD_Anomaly_Dataset.v1p2\` is fine):
   `...\UCSDped2\Train\Train001\` and `...\UCSDped2\Test\Test001\` and `...\UCSDped2\Test\UCSDped2.m`.

Then check:

```powershell
.venv\Scripts\python.exe main.py check-datasets
.venv\Scripts\python.exe main.py verify-dataset --dataset ucsd_ped2
```

`check-datasets` lists what is on disk. `verify-dataset` checks the Ped2 layout and labels.

> Optional: `main.py download-dataset --dataset ucsd_ped2` downloads the archive from the same official URL for you.
> It needs internet access. Use the manual route if you prefer to check the download yourself.

### 5.2 CUHK Avenue (optional)

1. Download `Avenue Dataset.zip` and `ground_truth_demo.zip` from the official page.
2. Extract both into `datasets\Avenue\`. The result must contain `training_videos\` (01.avi ...),
   `testing_videos\` (01.avi ...) and `testing_label_mask\` (for example `1_label.mat`).
3. Check: `.venv\Scripts\python.exe main.py check-datasets`

### 5.3 ShanghaiTech (only when you run the ShanghaiTech experiment)

See section 11. ShanghaiTech is large (the training set alone is hundreds of thousands of frames) and
is only needed for that experiment. You do not need it for the dashboard, the tests or Ped2.

## 6. Checkpoints and model weights

| Item | Where | How to get it |
|---|---|---|
| **Research checkpoint** `outputs\checkpoints\ucsd_ped2_appearance_motion.pkl` | git-ignored | Train it from Ped2 (below). It is not in Git. |
| ResNet-18 ImageNet and COCO detector weights | torch cache (`%USERPROFILE%\.cache\torch\hub\checkpoints\`) | downloaded automatically on first use (needs internet once) |
| S3D activity weights | torch cache | optional; **never downloaded by the app**; copy by hand if you want the activity lane |
| MediaPipe pose model `models\pose\pose_landmarker_lite.task` | git-ignored | optional; copy by hand; **never downloaded by the app** |

**Train the research checkpoint** (after Ped2 is in place, section 5.1):

```powershell
.venv\Scripts\python.exe main.py train --dataset ucsd_ped2 --feature-set appearance_motion
```

This extracts features (about 7 minutes on a laptop CPU for Ped2, longer on a slower machine) and writes
`outputs\checkpoints\ucsd_ped2_appearance_motion.pkl`. Running it again reuses the file unless you pass `--force`.

Verify the model files:

```powershell
.venv\Scripts\python.exe -m app.model_files
```

* `[ok]` for each torchvision file means it is in the cache and matches.
* A checkpoint you **trained yourself** will show `hash mismatch`. That is expected: the file was written on your
  machine and is not byte-identical to the owner's. The dashboard loads it without a hash check, so it works.
  Record the new hash if you need one.
* `[missing]` for the checkpoint means the training step has not been run yet.

## 7. Database: nothing to set up

The dashboard keeps its data in `app_data\app.db` (SQLite). **You do not create it by hand.** The first time the
dashboard starts, it creates `app_data\app.db` at schema version **2**. The folder `app_data\` is git-ignored and
is yours alone.

Check the database at any time (read-only preview):

```powershell
.venv\Scripts\python.exe -m app.db_migrate --db app_data\app.db
```

If the file does not exist yet, the command says "No database at ... Nothing to do." Start the dashboard once (section 8)
and run the command again: it should report the schema as up to date. Only if you have an **older** database (for example
one copied from another machine) should you upgrade it. The upgrade makes a verified backup first and never deletes rows:

```powershell
.venv\Scripts\python.exe -m app.db_migrate --db app_data\app.db --apply
```

By default the server refuses to start on an older database and tells you these commands. Do not copy the owner's
database; it is not part of this project.

## 8. Start the dashboard

```powershell
.venv\Scripts\python.exe -m app
```

Open **http://127.0.0.1:8000** in your browser. The server listens only on your own computer.

* Stop it with **Ctrl+C** in the PowerShell window.
* If port 8000 is busy: `.venv\Scripts\python.exe -m app --port 8010`, then open http://127.0.0.1:8010.
* Without the research checkpoint (section 6), **image** analysis works but its anomaly reference is shown as an error,
  and **video** analysis ends with a failed job whose message names the missing file, `ucsd_ped2_appearance_motion.pkl`. Train the checkpoint to fix this.
* To try the dashboard on a scratch database without touching `app_data\`, set a new data folder first:

  ```powershell
  $env:HAD_APP_DATA_DIR = "$HOME\had_scratch_data"
  .venv\Scripts\python.exe -m app
  ```

## 9. Analyse your first file

1. In the dashboard, choose an image or a video and start the analysis.
2. Progress appears while it runs. You can cancel a running job.
3. When it finishes, open the result. Read an anomaly as a **potential** anomaly to review, not as a confirmed event.
4. Reports are available as HTML and CSV from the result page and the history.

## 10. Optional experimental lanes

| Lane | Needs | If it is missing |
|---|---|---|
| Activity recognition (S3D) | S3D weights in the torch cache | the lane reports that the weights are missing; the rest of the analysis runs |
| Sitting / standing / walking (pose) | a separate `.pose-venv` with MediaPipe (see [app/README.md](app/README.md), "Pose environment") and `models\pose\pose_landmarker_lite.task` | reports an error; the rest runs |

The pose environment must **not** be installed into `.venv`. Its setup steps and the expected folder are in
[app/README.md](app/README.md) and `requirements-pose.txt`.

## 11. The ShanghaiTech per-scene experiment (not yet run)

This experiment asks whether a normal reference clip from each camera scene improves the anomaly rule. Its
design and acceptance criteria were **written before any data was seen** and are in
`outputs\shanghaitech_scene_reference_2026-12-19\acceptance_criteria.md`. Do not change the design constants
in `experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py` (frame stride, seeds, reference size,
thresholds). Those are fixed by the pre-registration.

### 11.1 Get the dataset

1. Read the official terms on https://svip-lab.github.io/dataset/campus_dataset.html and download
   `shanghaitech.tar.gz` yourself. Only do this if you have decided to run the experiment.
2. Extract it into `datasets\ShanghaiTech\` so that these exist:
   * `datasets\ShanghaiTech\training\videos\` (or `training\frames\`), for example `01_001.avi`
   * `datasets\ShanghaiTech\testing\frames\`, for example `01_0014\000.jpg`
   * `datasets\ShanghaiTech\testing\test_frame_mask\`, for example `01_0014.npy`

   If your download does not contain these, stop and tell the project owner. Do not rename or regenerate files to make them fit.

### 11.2 Check and run

```powershell
.venv\Scripts\python.exe experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py --help
.venv\Scripts\python.exe experiments\shanghaitech_scene_reference\run_shanghaitech_scene.py
```

* **Dataset missing:** the script prints where it looked and the download and extraction steps, exits with code 1,
  and writes **nothing**. This is the expected behaviour if you have not downloaded the dataset.
* **Dataset present:** it writes `outputs\shanghaitech_scene_reference_2026-12-19\results.json` and `report.md`.
  An existing `results.json` is **never** overwritten. The run takes a few hours at frame stride 4 (feature
  extraction is the slow part and is cached).
* Use `--root DIR` if the dataset is in another folder, or `--out DIR` to write somewhere else.

## 12. What is not in the repository, and how to get it

| Not in Git | Why | How to get it |
|---|---|---|
| `datasets\` (except README files) | large and licensed | section 5 |
| `outputs\checkpoints\*.pkl`, feature caches | regenerated from the data | section 6 |
| `app_data\` (database, uploads, backups) | personal and local | created on first run (section 7) |
| `.venv\`, `.pose-venv\`, `__pycache__\`, `.pytest_cache\` | local environments and caches | sections 3 and 10 |
| S3D weights, MediaPipe model | not redistributed by the app; licence for the MediaPipe model not clearly established | optional, section 6 |
| Packaged Colab bundles (`*.zip` at the top and in `experiments\`) | rebuilt from the folders they contain | not needed; the folders are in Git |
| The coursework report PDF and internal planning notes | not part of the code | ask the owner if you need them |

## 13. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `py` or `python` is not recognised | Python not installed or not on PATH | install Python 3.12 (section 1); open a new PowerShell window |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell execution policy | do not activate; use `.venv\Scripts\python.exe` as in this guide |
| `No module named torch` (or any package) | you used a Python that is not the `.venv` one | always start commands with `.venv\Scripts\python.exe` |
| `pip` tries to download a huge CUDA build or fails on `torch` | the CPU index was not used | use `requirements.txt` as is, or add `--extra-index-url https://download.pytorch.org/whl/cpu` |
| A video analysis fails and the message names `ucsd_ped2_appearance_motion.pkl` | section 6 not done yet | train the checkpoint (needs Ped2) |
| `database schema is version N, expected 2` | an older `app_data\app.db` | run `app.db_migrate` (preview), then with `--apply` (section 7) |
| Port 8000 already in use | another program or a second dashboard | `-m app --port 8010` |
| `check-datasets` shows a dataset as missing | folder layout differs from section 5 | compare with [datasets/README.md](datasets/README.md); the folder can have an extra top-level folder |
| ShanghaiTech experiment says "dataset not found" | not extracted, or extracted to the wrong folder | section 11.1 |
| `git` warns "LF will be replaced by CRLF" | Windows line-ending setting | harmless; ignore |
| A test is **skipped** | an optional item is not present | see [README.md](README.md), section 16 |
| A test **fails** | a real problem, or your environment differs | send the full pytest output to the project owner; do not edit tests to pass |

## 14. Updating your copy

```powershell
git pull
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```

Your `datasets\`, `app_data\` and `outputs\checkpoints\` are not touched by `git pull`.
