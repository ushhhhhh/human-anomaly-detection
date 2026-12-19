# Firearm dataset verification (stage 1) — Open Images V4/V5 metadata, Handgun + Rifle

Source: Open Images (Google), official metadata at storage.googleapis.com/openimages (2018_04 and v5 files).
Classes: Handgun = /m/0gxl3, Rifle = /m/06c54. Shotgun (/m/06nrc) exists but is NOT used (not requested).
Filter: only box rows with IsDepiction = 0 (drawings/toys excluded). IsGroupOf rows kept (flagged in data).

## Annotation counts (non-depiction boxes)
| Split | Role | Images (any firearm) | Handgun boxes | Rifle boxes | Handgun images | Rifle images |
|---|---|---|---|---|---|---|
| train | training | 2,112 | 567 | 2,413 | — | — |
| validation | tuning / early stopping | 95 | 21 | 122 | 17 | 86 |
| test | held-out evaluation | 334 | 75 | 389 | 66 | 284 |

Human-verified boxes in validation/test (annotated by Open Images annotators, not by the training pipeline).

## Licences (from the official image-metadata License column)
- All 2,112 train, 95 validation and 334 test firearm images: https://creativecommons.org/licenses/by/2.0/ (CC BY 2.0).
- Each has Author, OriginalLandingURL and OriginalURL in the metadata (checked for validation and test: 429/429 have author and landing URL).
- CAVEAT: the licence is the value recorded in the metadata snapshot. It has not been re-checked on each live Flickr landing page. A sampled landing-page check is part of the download stage.
- CC BY 2.0 requires attribution. Attribution (author, landing URL, licence) must be kept in the training manifest and in any published material.

## Availability (reachability of original URLs)
- Sample of 20 original URLs (12 train, 8 validation/test): 16 returned HTTP 200/206; 4 returned 404/410.
- Estimated ~80% reachable; expect roughly 1,600–1,750 of the 2,112 train images to be retrievable. This is an estimate from a 20-URL sample, not a full check.

## Proposed split
- TRAIN: Open Images train firearm images that download successfully and whose licence still reads CC BY 2.0 at download time. Expected ~1,700 images.
- VALIDATION (tuning only): Open Images validation firearm images, 95 images (disjoint from train by Open Images design).
- HELD-OUT TEST (reported once, never used for tuning): Open Images test firearm images, 334 images.
- NEGATIVES (non-firearm, needed to measure false positives): to be selected from Open Images validation/test images with NO firearm label; these labels are not exhaustive, so negatives must be spot-checked visually before use. Count not yet fixed.

## Still to verify before training
1. Full reachability and licence check of the chosen images (download stage, in Colab).
2. Negative image selection and visual spot-check.
3. Confirmation that the Colab account is used (free tier only).
