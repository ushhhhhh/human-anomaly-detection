"""Objective 1 unit tests: smoothing, thresholding, event grouping, tIoU, matching."""
import numpy as np
import pytest

from src.evaluation.event_detection import detect_events, merge_close_events, remove_short_events
from src.evaluation.event_metrics import evaluate_events, match_events, tiou
from src.evaluation.frame_metrics import binary_metrics, frame_auc
from src.models.anomaly_scorer import calibrate_threshold, smooth_scores


def test_tiou_values():
    assert tiou((0, 9), (0, 9)) == 1.0
    assert tiou((0, 9), (10, 19)) == 0.0
    assert tiou((0, 9), (5, 14)) == pytest.approx(5 / 15)
    assert tiou((0, 0), (0, 0)) == 1.0          # inclusive single-frame events


def test_detect_events_merge_and_min_length():
    s = np.zeros(40)
    s[5:10] = 1; s[12:20] = 1; s[30] = 1         # gap of 2 frames, then a 1-frame spike
    assert detect_events(s, 0.5) == [(5, 9), (12, 19), (30, 30)]
    assert detect_events(s, 0.5, min_event_length=1, merge_gap=3) == [(5, 19), (30, 30)]
    assert detect_events(s, 0.5, min_event_length=3, merge_gap=3) == [(5, 19)]
    assert merge_close_events([], 5) == [] and remove_short_events([(1, 1)], 2) == []


def test_smoothing_reduces_spikes_and_keeps_length():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 1, 500)
    for m in ("gaussian", "moving_average"):
        out = smooth_scores(s, m, 15)
        assert len(out) == len(s) and out.std() < s.std() / 2
    assert np.array_equal(smooth_scores(s, "none", 15), s)
    with pytest.raises(ValueError):
        smooth_scores(s, "median", 5)


def test_matching_is_one_to_one_and_greedy_by_tiou():
    gt = [(10, 30)]
    pred = [(10, 29), (12, 30)]           # both overlap the single GT event
    matches, up, ug = match_events(pred, gt, 0.5)
    assert len(matches) == 1 and matches[0][0] == 0 and up == [1] and ug == []


def test_event_counts_precision_recall_and_false_alarms():
    per_video = [
        ("a", [(10, 30), (50, 52)], [(10, 30), (70, 90)]),   # TP, FP (no overlap), FN
        ("b", [(0, 100)], [(40, 45)]),                       # overlaps, tIoU tiny -> FP + FN
        ("c", [], []),                                       # normal video, nothing detected
    ]
    m, rows = evaluate_events(per_video, 0.5)
    assert (m["event_tp"], m["event_fp"], m["event_fn"]) == (1, 2, 2)
    assert m["false_alarms"] == 1                            # only (50,52) overlaps nothing
    assert m["event_precision"] == pytest.approx(1 / 3)
    assert m["event_recall"] == pytest.approx(1 / 3)
    assert {r["type"] for r in rows} == {"TP", "FP", "FN"}
    m01, _ = evaluate_events(per_video, 0.05)                # looser tIoU matches video b
    assert m01["event_tp"] == 2


def test_no_predictions_gives_zero_not_crash():
    m, _ = evaluate_events([("a", [], [(1, 5)])], 0.5)
    assert m["event_precision"] == 0.0 and m["event_recall"] == 0.0 and m["event_f1"] == 0.0


def test_frame_metrics():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1) and m["fpr"] == 0.5
    assert frame_auc([np.array([0.1, 0.9])], [np.array([0, 1])]) == 1.0
    assert np.isnan(frame_auc([np.array([0.1, 0.9])], [np.array([0, 0])]))


def test_threshold_calibration_uses_percentile_of_validation_scores():
    post = {"smoothing": "none", "smoothing_window": 1, "threshold_mode": "val_percentile",
            "threshold_percentile": 90.0, "fixed_threshold": None}
    val = [np.arange(100, dtype=float)]
    assert calibrate_threshold(val, post) == pytest.approx(np.percentile(np.arange(100), 90))
    assert calibrate_threshold(val, post, percentile=50) == pytest.approx(49.5)
    post_fixed = dict(post, threshold_mode="fixed", fixed_threshold=3.0)
    assert calibrate_threshold(val, post_fixed) == 3.0
