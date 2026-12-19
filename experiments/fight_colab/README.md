# Fight / non-fight classifier: Google Colab workflow

Separate from the general anomaly detector and from Objectives 1-3. Output is a review prompt:
**"Potential Fight Detected - Review Required"**. It is not a finding that a fight occurred.

**Status: not run yet.** Last review: see the checklist in the chat summary. The notebook has never been executed in Colab, and no dataset has been downloaded.
The pipeline functions are tested locally on synthetic data (`tests/test_fight_pipeline.py`, 29 tests).

## Files

| File | Purpose |
|---|---|
| `fight_pipeline.py` | Label mapping, source-grouped splits, clip checks, frame sampling, metrics, temporal head, checkpoints, export. No downloads when imported. |
| `fight_training.ipynb` | The Colab notebook. Gated: no download or training until you approve. |
| `README.md` | This file. |

## One-time setup (on your laptop, no large files)

1. In Google Drive, create `MyDrive/HAD_fight/code/`.
2. Upload `experiments/fight_colab/fight_pipeline.py` into `MyDrive/HAD_fight/code/`.
3. Upload `experiments/fight_colab/fight_training.ipynb` to Google Drive and open it with Google Colab
   (right-click the file > Open with > Google Colaboratory).
4. In Colab: Runtime > Change runtime type > **T4 GPU** (free tier, if offered). CPU also works, but slower.

## Running it

| Step | Cell | What it does | Needs your action |
|---|---|---|---|
| 1 | Runtime check | Reports GPU or CPU | none |
| 2 | Drive | Mounts Google Drive, creates `MyDrive/HAD_fight/` | Approve the Google sign-in prompt |
| 3 | Pipeline | Loads `fight_pipeline.py` from Drive | none |
| 4 | Gates | `APPROVED` flags, download URL, data settings | Leave `False` until approved |
| 5 | Download | Only if approved: downloads to Colab's temporary disk | Approve first |
| 6 | Manifest | Finds clips, checks each one, hashes for duplicates, writes `data_manifest/manifest.csv` | none |
| 7 | Split | Source-grouped split; refuses to continue if a source is in two splits; checks class counts | Optional: `groups.csv` (see below) |
| 8 | Features | Frozen ResNet-18 features per clip (16 frames), cached to `features/` | none |
| 9 | Train | Temporal head with early stopping; checkpoints to `checkpoints/` | none |
| 10 | Evaluate | Test split once; optional own labelled clips in `own_clips/` | Optional |
| 11 | Export | Writes `export/run_<time>/`: model, config, class map, metrics, per-video predictions, report | none |

**Run order:** run cells top to bottom. Cells 5 and 9 are gated. Cell 9 stops with a message if the data check fails.

## Datasets: access status

- **RWF-2000** (official repository: `mchengny/RWF2000-Video-Database-for-Violence-Detection` on GitHub, as cited by the paper):
  - The repository's licence section says modification and redistribution need approval from the SMIIP Lab, and so does commercial use.
    This project is non-commercial academic work, but the owners' permission for our use is still unconfirmed. Ask them before use.
  - A cached copy of the repository page said the video files were not available on the website for privacy reasons, and a
    third-party project said you must sign their agreement to get the download link. **The current repository page must be checked
    before any download.** The notebook does not assume a direct download link exists.
  - Once you have it legitimately, either set `APPROVED["rwf2000"] = True` and paste the official link into `RWF_DOWNLOAD_URL`
    (the notebook downloads to Colab's disk), or upload the extracted folder to `MyDrive/HAD_fight/data/rwf2000/`
    and set `APPROVED["rwf2000"] = True`.
  - Do not use the Roboflow copy: its owner asked that the dataset not be redistributed.
- **NTU CCTV-Fights:** requires your own registration and request through the ROSE Lab, and acceptance of its Release Agreement.
  Once you have access, put the extracted folder in `MyDrive/HAD_fight/data/ntu_cctvfights/`, then set
  `APPROVED["ntu_cctvfights"] = True`. The notebook does not bypass registration or approval.
- **Other sources** (Kaggle Real-Life Violence, the GitHub surveillance fight set): not used until their licences are confirmed.

## Optional: source groups (prevents leakage)

Create `MyDrive/HAD_fight/groups.csv` with two columns:

```
relative_path,source_group
rwf2000/Fight/example.avi,camera-07
```

Clips from the same person, camera or upload should share a `source_group`. Without this file each clip is its own group,
and the report says so, because the same person may then appear in train and test.

## Your own clips (optional, not part of the benchmark)

Put labelled clips in `MyDrive/HAD_fight/own_clips/normal/` (walking, standing, ordinary activity) and
`MyDrive/HAD_fight/own_clips/fight/`. They are scored only after training and reported separately as
"own clips (not benchmark)", so they do not change the benchmark numbers. Use them to measure false positives on walking.

## Outputs (all on Drive; survives runtime resets)

- `checkpoints/fight_head_ckpt.pt`: resumable training state (weights, optimiser, history).
- `export/run_<time>/`: `fight_head.pt` (small), `config.json`, `class_map.json`, `metrics.json`, `per_video_predictions.csv`, `report.md`.

Videos and feature caches are not exported.

## Limits

- Results apply only to the datasets used. The report lists them and the split method.
- The test split may be small, so intervals are wide. Read the confusion matrix, not just F1.
- Folder names are provisional labels. Check them against each dataset's own annotations before training.
- Output means "review this clip". It is not a judgement about the people in it.
