# Firearm image detector: experiment (Image Analysis only)

Status: **stage 1 (dataset verification) done; visual inspection and training NOT started.**

## What this is
A separate firearm detector for Image Analysis. Architecture: torchvision Faster R-CNN
MobileNetV3-Large FPN (the same family as the existing COCO detector), COCO-pretrained, fine-tuned
on Open Images with two classes: background and `firearm` (Handgun + Rifle merged).
The existing COCO detector is not changed. Shotguns are out of scope.

## Data (Open Images, official metadata)
| Split | Role | Images in manifest | Handgun / Rifle boxes |
|---|---|---|---|
| train | training | 2,112 | 567 / 2,413 |
| validation | threshold and epoch selection only | 95 | 21 / 122 |
| test | held-out, run once | 334 | 75 / 389 |
| negative_test | non-firearm images for false positives (test split, no weapon labels) | 360 candidates | none |

- Licence: every candidate image is listed as CC BY 2.0 in the official metadata. Each image must
  still show CC BY 2.0 on its live landing page; the download stage checks that and records it.
- Attribution (author, landing page, original URL, licence) is kept per image in `meta/manifest_all.csv`.
- Depiction boxes (drawings, toys) were excluded. Group boxes are kept and flagged.
- See `meta/DATASET_VERIFICATION.md` for the counts and the reachability estimate
  (16/20 sampled URLs reachable; the true usable count is known only after download).

## Procedure (Colab, free tier only)
Open `firearm_colab.ipynb` in Colab (Runtime, GPU). The notebook runs every stage below in order.
1. Stage 1 `download_all`: downloads inside the Colab session, not on the local machine. Records
   success, HTTP status, sha256, size, and live landing-page licence check to `download_log.csv`.
2. Visual inspection gate (see `review/README.md`). Training stops unless the sign-off files exist.
3. Training on TRAIN only. Epoch and score threshold are chosen on VALIDATION only.
4. Held-out TEST scored once at the validation-chosen threshold. Test labels were corrected only
   through the recorded `review/test_label_corrections.csv`.
5. Output: model weights, `metrics.json` (P/R/F1, false positives, missed boxes, CPU ms per image).

## Not yet done (blocking)
- **Visual inspection** of all 334 test images (label corrections) and of the 360 negative candidates
  (exclude ambiguous or firearm-visible images). This needs someone to view the images. I cannot view
  them without downloading them locally, which the approval does not allow.
- Live landing-page licence check and actual download (Colab).
- Training, evaluation, CPU timing on the deployment machine.
- Integration into Image Analysis (display-only, separate result block).

## Limitations (to be stated with any result)
- Trained on a small public dataset with unknown real-world coverage; results apply only to the test
  split used here.
- COCO-style detector with a firearm class: may fire on toy guns, tools or tripods; may miss small,
  occluded or dark firearms.
- A "no firearm detected" result does not establish that no firearm is present.
- Labels in Open Images are human-verified but not exhaustive; negatives are spot-checked, not guaranteed.
- Firearm detection is display-only: it does not change any anomaly score, decision, alert or video result.
