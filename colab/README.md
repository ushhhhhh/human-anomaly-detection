# Google Colab workflow (datasets and training off the laptop)

This runs the existing research pipeline (Objectives 1-3) on Google Colab. Datasets and results live in
**your** Google Drive. Code stays in the project. The laptop keeps the code and no full datasets are needed on it.

Nothing runs automatically. Every heavy step in the notebook is behind a `False` flag.

Local workflow is unchanged: `python main.py ...` with `configs/config.yaml`.

---

## 1. Files involved

| File | Role | Who changes it |
|---|---|---|
| `colab/HAD_research_colab.ipynb` | The Colab notebook (sections 1-10, flags start `False`) | Claude Code / you |
| `configs/colab.yaml` | Inherits `configs/config.yaml`; changes only dataset roots and output paths (`/content/...`) | Claude Code / you |
| `src/data/colab_stage.py` | Resumable copy from Drive, checksum, extraction marker, readiness check, save-to-Drive | Claude Code / you |
| `colab/build_code_bundle.py` | Builds the code-only zip for Drive (no data, results, checkpoints or images) | Claude Code / you |
| `configs/config.yaml`, `src/`, `experiments/objective_*/` | Research code and settings, unchanged by this workflow | — |

The research code, model parameters, thresholds and evaluation are the same as on the laptop. Only file locations change.

---

## 2. Google Drive folder structure (create this yourself)

Create this in **your** Google Drive (My Drive). The notebook reads and writes only this folder.

```
MyDrive/
└── HAD_anomaly/
    ├── code/
    │   └── had_code.zip                      <- built on the laptop (section 3), uploaded by you
    ├── datasets/
    │   ├── UCSD_Anomaly_Dataset.tar.gz       <- 740 MB, from datasets/UCSD_Ped2/_download/
    │   ├── UCSD_Anomaly_Dataset.tar.gz.sha256<- from datasets/UCSD_Ped2/_download/
    │   ├── Avenue_Dataset.zip                <- 813 MB, from datasets/Avenue/_download/
    │   ├── ground_truth_demo.zip             <- 0.9 MB, Avenue frame labels, from datasets/Avenue/_download/
    │   └── SHA256SUMS                        <- from datasets/Avenue/_download/ (lists both Avenue archives)
    └── runs/                                 <- created by the notebook; one new folder per run
```

Upload the five dataset files from the laptop's `datasets/UCSD_Ped2/_download/` and `datasets/Avenue/_download/` folders
(these are the original archives, so nothing is downloaded again). Keep the file names as they are: the checksum files match them.
The Avenue frame labels are in `ground_truth_demo.zip`, not in `Avenue_Dataset.zip`. Without it, Section 7 reports Avenue as not ready.

Notes:
- The UCSD archive also contains Ped1. Only the Ped2 folder is extracted on Colab.
- Drive storage needed: about 1.6 GB for the datasets, plus a few hundred MB for `runs/`. Check your free space in Drive first.
- The `datasets/` files are never modified by the notebook. They are only read.
- If you prefer, you can upload the extracted folders instead of the archives. The notebook needs archives, so re-zip them first. Archives are faster to read.

---

## 3. Build and upload the code bundle (laptop, Claude Code)

From the project folder:

```
.venv\Scripts\python.exe colab\build_code_bundle.py
```

This writes `colab\build\had_code.zip` (inside the project; the folder is git-ignored). It contains only code and configs:
`main.py`, `requirements.txt`, `src/`, `experiments/common.py`, `experiments/objective_1|2|3/`, `configs/config.yaml`,
`configs/colab.yaml`, and the notebook. It holds no datasets, results, checkpoints, images, videos, app database or virtual environments.
`BUNDLE_MANIFEST.json` inside the zip lists every file with its SHA-256.

Upload `had_code.zip` to `MyDrive/HAD_anomaly/code/`. Rebuild and upload it again after any code change.

---

## 4. Open and run the notebook in Google Colab

1. In Drive, open `MyDrive/HAD_anomaly/`. Upload `colab/HAD_research_colab.ipynb` into that folder (or into any folder).
   Double-click the file, or right-click > Open with > Google Colaboratory.
2. **Choose the runtime:** Runtime > Change runtime type > Hardware accelerator:
   - **GPU** (T4, when offered): faster feature extraction. Recommended.
   - **None** (CPU): works, but slower. Use this if no GPU is available.
   After changing the runtime, restart it and run from the top.
3. **Section 2:** run the Drive cell. Approve the Google sign-in prompt if it appears. Choose **your own Google account**, the one that owns `MyDrive/HAD_anomaly`. The printed line `Drive folder found: True` confirms it is the right account. If it says `False`, Colab used a different account: restart the session (Runtime > Restart session), run the cell again and choose your account in the sign-in window.
   This sign-in is separate from Claude Code's login. Claude Code does not need, store or use your Google credentials, and the notebook never asks for your password.
4. **Section 3 (settings):** all flags are `False`. Leave them until you are ready for each step.
5. **Section 4:** loads the code bundle from Drive. Check the printed file count and build time.
6. **Section 5:** shows which Drive inputs were found. Fix any `[MISSING]` line before continuing.
7. **Section 6 (staging):** set `STAGE_DATASETS = True`, run the cell, then set it back to `False`.
   Copies the archives (about 1.5 GB), extracts them, and extracts the Avenue labels (`testing_label_mask/`) from `ground_truth_demo.zip`. Takes several minutes. If the runtime resets, run it again; completed stages are skipped.
8. **Section 7:** verifies the datasets. Both must show `ready=True` (UCSD Ped2 16 training / 12 test; Avenue 16 training / 21 test).
9. **Section 8 (training and evaluation):** set `RUN_OBJECTIVES = True`, run the cell, then set it back to `False`.
   Output goes to `/content/had_outputs` (lost when the runtime resets). Run section 9 soon after.
10. **Section 9 (save):** set `SAVE_TO_DRIVE = True`, run the cell, then set it back to `False`. Results go to `MyDrive/HAD_anomaly/runs/run_<time>/`.
11. **Section 10:** prints the start of `RESULTS.md`.

**Do not use Runtime > Run all** while a flag is `True` you did not intend. With the flags as delivered, Run all only prints the status.

**Switching GPU and CPU:** change the hardware accelerator, restart, run from section 1. The notebook prints the device the pipeline
uses (`device used by the pipeline: cuda` or `cpu`). Results from different devices can differ slightly in the last decimal places
of floating-point numbers. Compare runs on the same device when you check reproducibility.

---

## 5. How Claude Code and Colab work together

| Step | Who | Where |
|---|---|---|
| Edit research code, notebook, configs and this README | Claude Code | the project folder (laptop) |
| Check changes (tests) | Claude Code | the project folder |
| Build `had_code.zip` | Claude Code (script) | the project folder |
| Upload `had_code.zip` and any changed notebook to Drive | you | Google Drive |
| Run the notebook, approve sign-in, set flags | you | Google Colab |
| Save results into `runs/` | notebook (flag `SAVE_TO_DRIVE`) | Google Drive |
| Copy a run folder back to the project for review | you (download the small folders you need) | Google Drive -> `outputs/colab_runs/` |

Claude Code does not have access to your Google Drive or Colab. Claude Code can only see files that you place in the project.
For review, copy the small files of a run (`RESULTS.md`, `metrics/`, `graphs/`, `run.log`) from `runs/run_<time>/`
into a new folder such as `outputs/colab_runs/<time>/`. Do not copy checkpoints into the project unless you need them.

GitHub: code and this documentation are committed in the project. Datasets, results and checkpoints are not in GitHub
(they are git-ignored). Nothing is committed or pushed by this workflow without your instruction.

---

## 6. Limitations and manual steps

- **Manual:** placing the four dataset files in Drive; uploading the code bundle; signing in to Drive; setting the flags.
- **Colab runtime** resets after inactivity. Results not yet saved to Drive are lost. Run section 9 after every run.
- **Feature cache** (`/content/had_outputs/cache`) is regenerated after a reset. It is not saved to Drive, because it has thousands of small files.
- **Checkpoints from Colab differ from laptop checkpoints by design**: the dataset path is part of the checkpoint fingerprint.
  A Colab run therefore trains its own checkpoint instead of reusing the laptop's. This is the safe choice; it does not change any result.
- **Colab free tier** has usage limits and may not offer a GPU at all times.
- **Not verified here:** this workflow was built and tested on the laptop (unit tests, a built and extracted bundle, and the notebook's code cells
  parsed). It has **not** been run inside Google Colab. The first Colab run is the real test. Check the printed outputs of each section.
- **Other notebooks** (`experiments/fight_colab/`, `experiments/firearm_colab/`) are separate experiments and are not changed by this workflow.

---

## 7. Verification checklist (what the laptop does and does not store)

- [ ] `datasets/` on the laptop is not needed for Colab runs. The archives are read from Drive (`datasets/` is only read to upload them).
- [ ] `colab/build/had_code.zip` contains no `datasets/`, `outputs/`, `app_data/`, `.venv/`, `.git/`, checkpoints, images or videos
      (`BUNDLE_MANIFEST.json` lists every entry; `colab/build_code_bundle.py` refuses forbidden folders).
- [ ] The notebook's flags all start `False`.
- [ ] The notebook never asks for a password or token, and contains no account email.
- [ ] Results are written to a new `runs/run_<time>/` folder; existing run folders are never overwritten.
- [ ] Local tests pass: `.venv\Scripts\python.exe -m pytest -q` (includes `tests/test_colab_workflow.py`).
