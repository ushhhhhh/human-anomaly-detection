"""Fixed split for the Avenue per-person experiment.

Decided before any result was seen (see BATCH3_AVENUE_COLAB_PLAN_2026-12-14.md).

Clip keys are "<split>/<video id>", so training clip 06 and testing clip 06 are never confused.

Calibration clips are the four normal training clips that Objective 3 used for its target
validation split (src/evaluation/cross_scene.py with split_train_val(seed=42, n_val=4); verified
locally: the seeded selection returns 06, 07, 08, 10). The other twelve training clips fit the
in-domain normality models. All 21 testing clips are the test set.
"""
from __future__ import annotations

TRAIN_IDS = tuple(f"{i:02d}" for i in range(1, 17))
TEST_IDS = tuple(f"{i:02d}" for i in range(1, 22))
CALIBRATION_IDS = ("06", "07", "08", "10")


def clip_key(split: str, video_id: str) -> str:
    if split not in ("train", "test"):
        raise ValueError(f"unknown split {split!r}")
    return f"{split}/{video_id}"


TRAIN_KEYS = tuple(clip_key("train", v) for v in TRAIN_IDS)
TEST_KEYS = tuple(clip_key("test", v) for v in TEST_IDS)
CALIBRATION_KEYS = tuple(clip_key("train", v) for v in CALIBRATION_IDS)
FIT_KEYS = tuple(clip_key("train", v) for v in TRAIN_IDS if v not in CALIBRATION_IDS)


def validate_split(fit=FIT_KEYS, calibration=CALIBRATION_KEYS, test=TEST_KEYS) -> None:
    """Raise if the split is not the approved one. Called before every stage."""
    if len(fit) != 12 or len(calibration) != 4 or len(test) != 21:
        raise ValueError(f"split sizes must be 12/4/21, got {len(fit)}/{len(calibration)}/{len(test)}")
    fit_s, cal_s, test_s = set(fit), set(calibration), set(test)
    if fit_s & cal_s:
        raise ValueError("fit and calibration clips overlap")
    if fit_s | cal_s != set(TRAIN_KEYS):
        raise ValueError("fit + calibration must be exactly the training clips")
    if not test_s <= set(TEST_KEYS) or cal_s & test_s:
        raise ValueError("test clips must be testing-split clips and never calibration clips")
