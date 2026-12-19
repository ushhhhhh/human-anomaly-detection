# Visual-inspection sign-off (required before any download or training)

Do not create these files by hand. The notebook (`../firearm_colab.ipynb`) writes them, after you
have looked at every contact sheet. The validator refuses anything inconsistent and never
auto-approves an image.

| File | Written by | Format |
|---|---|---|
| `viewed_log.csv` | contact-sheet cells | `sheet,image_id`: which images were shown |
| `unavailable.csv` | fetch cell | `image_id,reason`: source URL did not return a JPEG (never used) |
| `negatives_approved.txt` | negative sign-off cell | one `image_id` per line (every candidate not excluded) |
| `negatives_excluded.csv` | negative sign-off cell | header `image_id,reason`; every exclusion has a reason |
| `negative_review_complete.txt` | negative sign-off cell | first line `YES` |
| `test_label_corrections.csv` | test sign-off cell | header `image_id,action,class,xmin,xmax,ymin,ymax,reason`; `action` is add or remove; `class` is `firearm`; coordinates normalised 0 to 1, order xmin, xmax, ymin, ymax |
| `test_review_complete.txt` | test sign-off cell | first line `YES` |

Rules the validator enforces:
- Every negative candidate is either approved or excluded (not both, none missing).
  Candidates whose URL failed are excluded automatically with the reason `unavailable`.
- Approved negatives must be within the agreed range (250 to 360; target about 300).
- Corrections refer only to held-out TEST images. A `remove` must match an original box. An `add` must not duplicate one.
- Shotguns and any class other than `firearm` are rejected.
- Original Open Images test boxes (`../meta/boxes_test.csv`) are never edited. Corrections are applied to a copy,
  and the audit (`outputs/test_corrections_audit.csv`) lists every change. Checksums of the originals,
  corrections and approved list are stored in `outputs/metrics.json`.
