"""Evaluation protocol checks: AUC variants, constant-predictor baselines, label guards and
reproducibility. Synthetic data only; the real UCSD Ped2 ground-truth checks are in
test_ucsd_ped2_ground_truth.py."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.data.dataset_loader import LABEL_FRAME_TOLERANCE, VideoRecord
from src.evaluation.evaluate import evaluate_scores
from src.evaluation.frame_metrics import (binary_metrics, frame_auc, frame_auc_per_video_normalised,
                                          trivial_baselines)
from src.models.anomaly_scorer import VideoScores
from pathlib import Path

from src.utils import load_config

ROOT = Path(__file__).resolve().parent.parent


def _rec(vid, labels):
    return VideoRecord("ds", "test", vid, None, annotation_type="frame", frame_labels=labels)


# ---------------------------------------------------------------- AUC variants
def test_pooled_auc_matches_sklearn_on_all_frames():
    rng = np.random.default_rng(0)
    labels = [rng.integers(0, 2, 50), rng.integers(0, 2, 70)]
    scores = [rng.normal(size=50) + labels[0], rng.normal(size=70) + labels[1]]
    expected = roc_auc_score(np.concatenate(labels), np.concatenate(scores))
    assert frame_auc(scores, labels) == pytest.approx(expected)


def test_per_video_normalised_auc_ignores_a_per_video_offset():
    # Shifting one video's scores by a constant changes the pooled AUC but not the per-video
    # normalised AUC, which is the property that makes it a video-independent comparison figure.
    rng = np.random.default_rng(1)
    labels = [np.r_[np.zeros(30), np.ones(30)], np.r_[np.zeros(30), np.ones(30)]]
    scores = [rng.normal(size=60) + 2 * l for l in labels]
    shifted = [scores[0] + 100.0, scores[1]]
    assert frame_auc_per_video_normalised(scores, labels) == pytest.approx(
        frame_auc_per_video_normalised(shifted, labels))
    assert frame_auc(scores, labels) != pytest.approx(frame_auc(shifted, labels))


def test_per_video_normalised_auc_is_one_for_perfectly_separated_scores():
    labels = [np.r_[np.zeros(5), np.ones(5)]]
    scores = [np.r_[np.arange(5), 10 + np.arange(5)].astype(float)]
    assert frame_auc_per_video_normalised(scores, labels) == pytest.approx(1.0)


def test_constant_video_does_not_break_normalisation():
    labels = [np.zeros(4), np.r_[0, 1, 1, 0]]
    scores = [np.full(4, 3.0), np.array([0.0, 1.0, 2.0, 0.5])]
    assert np.isfinite(frame_auc_per_video_normalised(scores, labels))


# ---------------------------------------------------------------- constant predictors
def test_flag_all_frame_f1_follows_its_formula():
    # With anomalous share p, flag-all has precision p and recall 1, so F1 = 2p / (1 + p).
    labels = [np.r_[np.zeros(20), np.ones(80)]]           # p = 0.8
    base = trivial_baselines(labels)
    assert base["anomalous_share"] == pytest.approx(0.8)
    assert base["flag_all"]["f1"] == pytest.approx(2 * 0.8 / 1.8)
    assert base["flag_all"]["fpr"] == pytest.approx(1.0)
    assert base["flag_none"]["f1"] == 0.0 and base["flag_none"]["fpr"] == 0.0


def test_baselines_skip_videos_without_frame_labels():
    labels = [None, np.array([0, 1, 1, 0])]
    base = trivial_baselines(labels)
    assert base["anomalous_share"] == pytest.approx(0.5)
    assert trivial_baselines([None, None]) == {}


def test_binary_metrics_reports_accuracy():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1]))
    assert m["accuracy"] == pytest.approx(0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)


# ---------------------------------------------------------------- evaluate_scores end to end (synthetic)
@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "config.yaml")


def _scores(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(3):
        labels = np.zeros(60, dtype=np.int8)
        labels[20 + 5 * k:45 + 5 * k] = 1
        raw = rng.normal(0, 1, 60) + 3 * labels
        out.append(VideoScores(_rec(f"v{k}", labels), raw, labels))
    return out


def test_evaluate_scores_keeps_existing_keys_and_adds_protocol_fields(cfg):
    res = evaluate_scores(_scores(), cfg, threshold=1.5)
    m = res.metrics
    for key in ("frame_auc", "frame_f1", "event_f1", "false_alarms", "threshold", "smoothing"):
        assert key in m
    assert 0.0 <= m["frame_accuracy"] <= 1.0
    assert 0.5 < m["frame_auc_per_video_normalised"] <= 1.0
    b = m["baselines"]
    assert b["flag_all"]["recall"] == pytest.approx(1.0)
    assert b["flag_none"]["recall"] == 0.0
    # Each synthetic GT event covers 25 of 60 frames, so the whole-video prediction has tIoU 25/60 = 0.42:
    # it is NOT a match at the 0.5 threshold, but it IS a match at 0.3. The protocol rule is what is tested.
    assert b["flag_all"]["event_f1"] == pytest.approx(0.0)
    low = evaluate_scores(_scores(), cfg, threshold=1.5, tiou_threshold=0.3).metrics["baselines"]["flag_all"]
    assert low["event_f1"] == pytest.approx(1.0)


def test_evaluate_scores_is_reproducible(cfg):
    a = evaluate_scores(_scores(seed=3), cfg, threshold=1.5).metrics
    b = evaluate_scores(_scores(seed=3), cfg, threshold=1.5).metrics
    assert a == b


def test_evaluate_scores_without_labels_raises(cfg):
    s = [VideoScores(VideoRecord("ds", "test", "v", None, annotation_type="none"), np.zeros(10), None)]
    with pytest.raises(ValueError, match="No test videos with frame-level labels"):
        evaluate_scores(s, cfg, threshold=1.0)


# ---------------------------------------------------------------- label length guards
def test_small_frame_count_difference_is_padded_or_trimmed():
    rec = _rec("v", np.array([0, 1, 1, 0, 0, 0, 0, 0, 0, 0]))           # 10 labels
    assert len(rec.labels(10 + LABEL_FRAME_TOLERANCE)) == 10 + LABEL_FRAME_TOLERANCE
    assert len(rec.labels(10 - LABEL_FRAME_TOLERANCE)) == 10 - LABEL_FRAME_TOLERANCE


def test_large_frame_count_difference_raises():
    rec = _rec("v", np.zeros(10, dtype=np.int8))
    with pytest.raises(ValueError, match="10 ground-truth labels but 40 decoded frames"):
        rec.labels(40)


def test_interval_ground_truth_beyond_the_video_raises():
    rec = VideoRecord("ds", "test", "v", None, annotation_type="interval", gt_intervals=[(0, 50)])
    with pytest.raises(ValueError, match="ends at frame 50"):
        rec.labels(20)
    ok = VideoRecord("ds", "test", "v", None, annotation_type="interval", gt_intervals=[(5, 19)])
    assert ok.labels(20)[5:].sum() == 15
