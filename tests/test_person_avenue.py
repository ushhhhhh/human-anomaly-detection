"""EXPERIMENTAL Avenue per-person experiment: synthetic tests only.

No dataset, no model weights and no network access. Real Avenue files are never opened here.
The tests check the protocol, the leakage safeguards, the parity of the copied app code, and the
mask and box geometry.
"""
import copy
import inspect
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from app.anomaly import AnomalyScorer
from app.detection import Detection as AppDetection, SimpleTracker as AppTracker
from experiments.person_avenue import app_rule, evaluate, features, masks, persons, protocol
from experiments.person_avenue.evaluate import LeakageError, RunGate, EvalClip
from src.data.dataset_loader import VideoRecord
from src.data.annotations import labels_to_intervals
from src.evaluation.event_detection import detect_events
from src.utils import PROJECT_ROOT, load_config

EXP_DIR = PROJECT_ROOT / "experiments" / "person_avenue"
CFG = load_config("configs/person_avenue.yaml")
APP = load_config("configs/app.yaml")


# ------------------------------------------------------------------ protocol
def test_split_is_the_approved_one():
    protocol.validate_split()
    assert len(protocol.FIT_KEYS) == 12 and len(protocol.CALIBRATION_KEYS) == 4 and len(protocol.TEST_KEYS) == 21
    assert protocol.CALIBRATION_KEYS == ("train/06", "train/07", "train/08", "train/10")


def test_calibration_clips_are_the_objective3_selection():
    from src.data.dataset_loader import split_train_val
    recs = [VideoRecord("avenue", "train", v, Path(v + ".avi")) for v in protocol.TRAIN_IDS]
    _, val = split_train_val(recs, 0.0, CFG["project"]["seed"], n_val=4)
    assert tuple(sorted(r.video_id for r in val)) == protocol.CALIBRATION_IDS


def test_validate_split_rejects_overlap_and_wrong_sizes():
    fit = protocol.FIT_KEYS[:-1] + protocol.CALIBRATION_KEYS[:1]     # calibration clip inside fit
    with pytest.raises(ValueError):
        protocol.validate_split(fit=fit)
    with pytest.raises(ValueError):
        protocol.validate_split(test=protocol.TEST_KEYS[:20])


# ------------------------------------------------------------------ copied settings match the app
def test_copied_values_match_the_application_config():
    p, d, t, a = CFG["person_avenue"], APP["detector"], APP["tracking"], APP["video"]
    an = APP["anomaly"]
    assert p["detector"]["min_size"] == d["min_size"]
    assert p["detector"]["person_score"] == d["person_score"]
    assert p["tracker"]["max_gap_s"] == t["max_gap_s"]
    assert p["tracker"]["max_speed"] == t["max_speed"]
    assert p["min_box_height_px"] == t["min_box_height"]
    assert p["app_rule"]["anomaly_fps"] == a["anomaly_fps"]
    assert p["app_rule"]["motion_offset_s"] == a["motion_offset_s"]
    assert p["app_rule"]["smoothing_s"] == an["smoothing_s"]
    assert p["app_rule"]["z_threshold"] == an["z_threshold"]
    assert p["app_rule"]["min_event_s"] == an["min_event_s"]
    assert p["app_rule"]["merge_gap_s"] == an["merge_gap_s"]


def test_tracker_slack_default_matches_the_app():
    default_slack = inspect.signature(AppTracker.__init__).parameters["slack"].default
    assert CFG["person_avenue"]["tracker"]["slack"] == default_slack


def test_experiment_inherits_research_settings_unchanged():
    base = load_config("configs/config.yaml")
    for key in ("preprocessing", "motion", "model", "postprocessing", "appearance"):
        assert CFG[key] == base[key], key


# ------------------------------------------------------------------ masks and coverage
def _write_mask_file(path: Path, frames: list[np.ndarray]) -> None:
    vol = np.empty((1, len(frames)), dtype=object)
    for i, m in enumerate(frames):
        vol[0, i] = m
    savemat(str(path), {"volLabel": vol})


def test_mask_stack_and_frame_flags_follow_the_avenue_format(tmp_path):
    a = np.zeros((6, 8), np.uint8)
    b = a.copy()
    b[2, 3] = 1
    path = tmp_path / "1_label.mat"
    _write_mask_file(path, [a, b, a])
    stack = masks.load_mask_stack(path)
    assert stack.shape == (3, 6, 8) and stack.dtype == bool
    assert masks.frame_flags(stack).tolist() == [0, 1, 0]


def test_mask_stack_rejects_shape_changes(tmp_path):
    path = tmp_path / "bad_label.mat"
    _write_mask_file(path, [np.zeros((6, 8), np.uint8), np.zeros((6, 7), np.uint8)])
    with pytest.raises(ValueError, match="expected"):
        masks.load_mask_stack(path)


def test_box_coverage_is_the_share_of_anomaly_pixels_inside_the_box():
    mask = np.zeros((10, 10), bool)
    mask[0, :10] = True                                   # ten anomaly pixels
    assert masks.box_coverage(mask, (0, 0, 5, 1)) == pytest.approx(0.5)   # left half
    assert masks.box_coverage(mask, (0, 0, 4, 1)) == pytest.approx(0.4)   # 4 of 10: a miss
    assert masks.box_coverage(mask, (0, 0, 4.9, 1)) == pytest.approx(0.5) # end is ceiled, so 5 columns
    assert masks.box_coverage(mask, (0, 1, 10, 5)) == 0.0                 # below the anomaly row
    assert np.isnan(masks.box_coverage(np.zeros((10, 10), bool), (0, 0, 5, 5)))


def test_box_outside_the_frame_is_clipped_not_an_error():
    mask = np.zeros((10, 10), bool)
    mask[9, 9] = True
    assert masks.box_coverage(mask, (8, 8, 50, 50)) == pytest.approx(1.0)
    assert masks.box_coverage(mask, (-20, -20, -5, -5)) == 0.0


def test_coverage_rows_follow_each_frame(tmp_path):
    stack = np.zeros((2, 10, 10), bool)
    stack[1, 0, :4] = True
    cov = masks.coverage_for_rows(stack, np.array([0, 1]), np.array([[0, 0, 10, 10], [0, 0, 2, 1]], float))
    assert np.isnan(cov[0]) and cov[1] == pytest.approx(0.5)


# ------------------------------------------------------------------ persons: geometry, detector flags, tracker parity
def test_crop_box_adds_margin_and_clips_to_the_frame():
    assert persons.crop_box((10, 10, 20, 30), (100, 100), 0.1) == (9, 8, 21, 32)
    assert persons.crop_box((-5, -5, 3, 3), (100, 100), 0.0) == (0, 0, 3, 3)
    x1, y1, x2, y2 = persons.crop_box((50, 50, 50, 50), (100, 100), 0.1)
    assert x2 > x1 and y2 > y1                                   # never empty


def test_measurable_needs_confidence_and_height():
    assert persons.is_measurable(persons.Det(0.7, (0, 0, 10, 50)), 0.6, 40)
    assert not persons.is_measurable(persons.Det(0.5, (0, 0, 10, 50)), 0.6, 40)
    assert not persons.is_measurable(persons.Det(0.9, (0, 0, 10, 30)), 0.6, 40)


def test_tracker_copy_gives_the_same_ids_as_the_app_tracker():
    rng = np.random.default_rng(3)
    ours = persons.Tracker(1.5, 4.0)
    theirs = AppTracker(1.5, 4.0)
    centres = np.array([[40.0, 60.0], [200.0, 90.0], [320.0, 140.0]])
    for k in range(60):
        t = k * 0.2
        people_a, people_b = [], []
        for j, c in enumerate(centres):
            if rng.random() < 0.15:          # missed detection
                continue
            c = c + np.array([k * 1.5, 0.0]) + rng.normal(0, 1.0, 2)
            h = 60 + rng.normal(0, 1.0)
            box = (c[0] - 12, c[1] - h / 2, c[0] + 12, c[1] + h / 2)
            score = 0.9
            people_a.append(AppDetection("person", score, box))
            people_b.append(persons.Det(score, box))
        assert ours.update(t, people_b) == theirs.update(t, people_a), f"frame {k}"


# ------------------------------------------------------------------ per-person extraction on a synthetic clip
class _FakeDetector:
    def __call__(self, bgr):
        cols = np.where(bgr[..., 0].max(axis=0) > 100)[0]
        if cols.size == 0:
            return []
        return [persons.Det(0.9, (float(cols[0]), 30.0, float(cols[-1] + 1), 80.0))]


class _FakeEmbed:
    dim = 512

    def __call__(self, x):
        return np.repeat(x.reshape(len(x), -1).mean(axis=1)[:, None], 512, axis=1).astype(np.float32)


def _write_clip(path: Path, n: int = 20, w: int = 160, h: int = 120) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (w, h))
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[30:80, 20 + i:70 + i] = (200, 200, 200)
        vw.write(f)
    vw.release()


def test_person_records_are_sampled_tracked_and_measurable(tmp_path):
    clip = tmp_path / "clip.avi"
    _write_clip(clip)
    out = features.extract_person_records(clip, CFG, detector=_FakeDetector(), embed=_FakeEmbed())
    assert out["n_frames"] == 20 and out["height"] == 120 and out["width"] == 160
    assert out["sample_frames"].tolist() == [0, 5, 10, 15]
    assert out["frame"].tolist() == [0, 5, 10, 15]
    assert set(out["track"].tolist()) == {1}                       # one person, one track
    assert out["appearance"].shape == (4, 512) and out["motion"].shape == (4, 20)
    assert np.all(out["motion"][0] == 0)                           # first frame has no predecessor


def test_low_confidence_or_short_people_are_not_kept(tmp_path):
    clip = tmp_path / "clip.avi"
    _write_clip(clip)

    class _Weak(_FakeDetector):
        def __call__(self, bgr):
            return [persons.Det(0.4, (10.0, 30.0, 60.0, 80.0))]

    class _Short(_FakeDetector):
        def __call__(self, bgr):
            return [persons.Det(0.9, (10.0, 30.0, 60.0, 50.0))]

    for det in (_Weak(), _Short()):
        out = features.extract_person_records(clip, CFG, detector=det, embed=_FakeEmbed())
        assert len(out["frame"]) == 0 and out["appearance"].shape == (0, 512)


# ------------------------------------------------------------------ person series
def _pf(frames, tracks, raw_boxes, sample_frames, fps=25.0):
    return {"frame": np.asarray(frames), "track": np.asarray(tracks), "box": np.asarray(raw_boxes, float),
            "sample_frames": np.asarray(sample_frames), "fps": fps}


def test_track_smoothing_restarts_after_a_gap_in_sampling():
    pf = _pf([0, 5, 15], [1, 1, 1], [(0, 0, 10, 50)] * 3, [0, 5, 10, 15, 20])
    raw = np.array([1.0, 5.0, 9.0])
    s = evaluate.person_series(pf, raw, CFG)
    assert s.smooth[2] == 9.0                 # isolated after the gap: no smoothing across it
    assert s.smooth[0] != 1.0 or s.smooth[1] != 5.0   # the first two samples are smoothed together


def test_frame_max_and_top_person_per_sample():
    pf = _pf([5, 5, 10], [1, 2, 1], [(0, 0, 10, 50)] * 3, [0, 5, 10, 15, 20])
    s = evaluate.person_series(pf, np.array([2.0, 7.0, 3.0]), CFG)
    assert s.frame_max_raw[1] == 7.0 and s.top[1] == 1
    assert s.frame_max_raw[2] == 3.0
    assert s.frame_max_smooth[2] == s.smooth[2]          # track 1 is smoothed across frames 5 and 10
    assert np.isnan(s.frame_max_smooth[0]) and not s.has_person[0]
    assert s.members[1].tolist() == [0, 1]


def test_rows_off_the_sample_grid_are_refused():
    pf = _pf([3], [1], [(0, 0, 10, 50)], [0, 5, 10])
    with pytest.raises(ValueError, match="sample grid"):
        evaluate.person_series(pf, np.array([1.0]), CFG)


# ------------------------------------------------------------------ run gate and the freeze safeguards
def _cal_clips(scale=1.0):
    rng = np.random.default_rng(0)
    out = {}
    for k in protocol.CALIBRATION_KEYS:
        whole = {fs: rng.normal(size=300) * scale for fs in evaluate.FRAME_SETS}
        person = {fs: rng.normal(size=40) * scale for fs in evaluate.FRAME_SETS}
        out[k] = {"whole_raw": whole, "person_smooth": person}
    return out


def _thresholds(scale=1.0):
    th = evaluate.calibration_thresholds(_cal_clips(scale), CFG)
    # the fit stage always adds these Ped2 reference thresholds before freezing
    th["reference_ped2"] = {"appearance_motion": 1.578, "appearance": 1.0}
    return th


def test_thresholds_come_from_calibration_clips_only():
    bad = _cal_clips()
    bad["test/01"] = bad.pop("train/06")
    with pytest.raises(LeakageError):
        evaluate.calibration_thresholds(bad, CFG)
    partial = _cal_clips()
    partial.pop("train/06")
    with pytest.raises(LeakageError):
        evaluate.calibration_thresholds(partial, CFG)


def test_freeze_refuses_anything_but_the_calibration_set(tmp_path):
    gate = RunGate(tmp_path)
    with pytest.raises(LeakageError, match="exactly the calibration"):
        gate.freeze(list(protocol.CALIBRATION_KEYS[:3]) + ["test/01"], _thresholds())
    assert not gate.threshold_path.exists()


def test_freeze_writes_once_and_round_trips(tmp_path):
    gate = RunGate(tmp_path)
    th = _thresholds()
    gate.freeze(protocol.CALIBRATION_KEYS, th)
    frozen = gate.load_frozen()
    assert frozen["thresholds"] == json.loads(json.dumps(th))
    with pytest.raises(FileExistsError):
        gate.freeze(protocol.CALIBRATION_KEYS, th)


def test_freeze_refuses_after_test_labels_were_read(tmp_path):
    gate = RunGate(tmp_path)
    gate.log("test_labels_read", clips=["test/01"])          # as if labels had been read in this run
    with pytest.raises(LeakageError, match="already read"):
        gate.freeze(protocol.CALIBRATION_KEYS, _thresholds())
    assert not gate.threshold_path.exists()


def test_test_labels_cannot_be_read_without_a_frozen_file(tmp_path):
    gate = RunGate(tmp_path)
    called = []
    with pytest.raises(LeakageError, match="freeze"):
        gate.open_test_labels(["test/01"], lambda k: called.append(k))
    assert called == []


def test_test_labels_are_logged_before_they_are_read(tmp_path):
    gate = RunGate(tmp_path)
    gate.freeze(protocol.CALIBRATION_KEYS, _thresholds())
    seen = {}

    def reader(key):
        seen["logged_before_read"] = any(e["event"] == "test_labels_read" for e in gate.entries())
        return key

    out = gate.open_test_labels(["test/01"], reader)
    assert out == {"test/01": "test/01"} and seen["logged_before_read"]


def test_only_testing_split_keys_can_be_read(tmp_path):
    gate = RunGate(tmp_path)
    gate.freeze(protocol.CALIBRATION_KEYS, _thresholds())
    with pytest.raises(LeakageError):
        gate.open_test_labels(["train/06"], lambda k: k)


def test_edited_thresholds_are_detected(tmp_path):
    gate = RunGate(tmp_path)
    gate.freeze(protocol.CALIBRATION_KEYS, _thresholds())
    body = json.loads(gate.threshold_path.read_text(encoding="utf-8"))
    body["thresholds"]["per_person"]["appearance"]["99"] = 0.0
    gate.threshold_path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(LeakageError, match="digest"):
        gate.load_frozen()


def _full_clip(key="test/01", n=100, seed=0):
    """A complete synthetic test clip: every field evaluate_test needs, with a clear anomaly in frames 40-59."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(n, np.int8)
    labels[40:60] = 1
    grid = np.arange(0, n, 5)
    whole = {fs: rng.normal(size=n) + 2.0 * labels for fs in evaluate.FRAME_SETS}
    whole["ped2_appearance_motion"] = rng.normal(size=n)
    whole["ped2_appearance"] = rng.normal(size=n)
    pf = {"frame": grid.copy(), "track": np.ones(len(grid), np.int64),
          "box": np.tile(np.array([[0.0, 0.0, 10.0, 50.0]]), (len(grid), 1)),
          "sample_frames": grid, "fps": 25.0}
    cov = np.where(labels[grid] == 1, 1.0, np.nan)
    person = {}
    for fs in evaluate.FRAME_SETS:
        raw = rng.normal(size=len(grid)) + 3.0 * labels[grid]
        person[fs] = evaluate.fill_coverage(evaluate.person_series(pf, raw, CFG), cov)
    z = rng.normal(size=n)
    return EvalClip(key=key, n_frames=n, fps=25.0, labels=labels, whole_raw=whole, person=person, grid=grid,
                    stride=5, app_z=z, app_events=[(40, 59)])


def test_test_scoring_takes_no_calibration_inputs_and_never_changes_thresholds(tmp_path):
    params = list(inspect.signature(evaluate.evaluate_test).parameters)
    assert params == ["frozen", "clips", "cfg"]
    assert not any("calib" in p for p in params)
    gate = RunGate(tmp_path)
    gate.freeze(protocol.CALIBRATION_KEYS, _thresholds())
    frozen = gate.load_frozen()
    before = copy.deepcopy(frozen)
    out = evaluate.evaluate_test(frozen, [_full_clip()], CFG)
    assert frozen == before
    assert {"table_a", "table_b", "table_c", "association"} <= set(out)
    flag = next(r for r in out["table_a"] if r["variant"].startswith("Flag every frame"))
    assert flag["frame_recall"] == 1.0 and flag["frame_auc"] is None


def test_reproduction_mismatch_stops_the_run(tmp_path):
    frozen = {"thresholds": {"reference_ped2": {"appearance_motion": 1.578, "appearance": 1.0}}}
    with pytest.raises(evaluate.ReproductionError, match="does not match"):
        evaluate.check_reproduction(frozen, [_full_clip()], CFG)


# ------------------------------------------------------------------ metrics on synthetic clips
def _synthetic_test_clip(key, n, anomaly):
    labels = np.zeros(n, np.int8)
    labels[list(anomaly)] = 1
    grid = np.arange(0, n, 5)
    return EvalClip(key=key, n_frames=n, fps=25.0, labels=labels, whole_raw={}, person={}, grid=grid,
                    stride=5)


def test_flag_every_frame_f1_is_2p_over_1_plus_p():
    clip = _synthetic_test_clip("test/01", n=200, anomaly=range(20, 80))   # share p = 0.3
    row = evaluate.full_variant("flag", [clip], lambda c: np.zeros(c.n_frames), -np.inf, CFG["postprocessing"],
                                [0.5], auc=False)
    p = 60 / 200
    assert row["frame_recall"] == 1.0
    assert row["frame_f1"] == pytest.approx(2 * p / (1 + p), abs=1e-3)
    assert row["frame_auc"] is None


def test_events_on_grid_is_the_research_rule_at_stride_one():
    pp = CFG["postprocessing"]
    rng = np.random.default_rng(5)
    sm = rng.normal(size=300)
    sm[50:70] += 5
    sm[100:103] += 5
    ev = evaluate.events_on_grid(sm, np.arange(300), 2.0, 1, pp, 300)
    expected = detect_events(sm, 2.0, int(pp["min_event_length"]), int(pp["merge_gap"]))
    assert ev == expected


def test_association_counts_top_person_and_the_random_expectation():
    pf = _pf([5, 5], [1, 2], [(0, 0, 10, 50), (0, 0, 10, 50)], [0, 5, 10])
    series = evaluate.person_series(pf, np.array([1.0, 3.0]), CFG)
    series = evaluate.fill_coverage(series, np.array([1.0, 0.0]))     # row 0 covers the anomaly, row 1 (top) does not
    labels = np.zeros(20, np.int8)
    labels[5] = 1
    clip = EvalClip(key="test/01", n_frames=20, fps=25.0, labels=labels, whole_raw={},
                    person={fs: series for fs in evaluate.FRAME_SETS}, grid=np.array([0, 5, 10, 15]), stride=5)
    res = evaluate.association([clip], "appearance", thr=0.0, cover=0.5)
    assert res["with_measurable_person"] == 1
    assert res["top_person_covers_anomaly"] == 0.0
    assert res["random_person_covers_anomaly_expected"] == 0.5


def test_association_refuses_to_run_without_labels_being_attached():
    pf = _pf([5], [1], [(0, 0, 10, 50)], [0, 5])
    series = evaluate.person_series(pf, np.array([1.0]), CFG)
    clip = EvalClip(key="test/01", n_frames=10, fps=25.0, labels=np.zeros(10, np.int8), whole_raw={},
                    person={fs: series for fs in evaluate.FRAME_SETS}, grid=np.array([0, 5]), stride=5)
    with pytest.raises(LeakageError):
        evaluate.association([clip], "appearance", thr=0.0, cover=0.5)


# ------------------------------------------------------------------ application rule
def test_app_calibration_is_identical_to_the_application():
    scorer = AnomalyScorer.__new__(AnomalyScorer)
    scorer.cfg = APP["anomaly"]
    scorer.c = {"ped2_val_median": 1.0}
    rng = np.random.default_rng(11)
    raw = rng.normal(1.0, 0.05, 240)
    raw[100:125] += 1.0                                    # a clear unusual segment
    times = np.arange(240) / 5.0
    ours = app_rule.app_calibrate(times, raw, 5.0, CFG["person_avenue"]["app_rule"])
    theirs = scorer.calibrate(times, raw, 5.0)
    np.testing.assert_allclose(ours["z"], theirs["z"], rtol=0, atol=1e-12)
    their_events = [(e["start_s"], e["end_s"]) for e in theirs["events"]]
    our_events = [(round(float(times[s]), 2), round(float(times[e]), 2)) for s, e in ours["events"]]
    assert our_events == their_events and len(their_events) >= 1


def test_app_sampling_matches_the_application_expressions():
    assert app_rule.app_stride(25.0, 5.0) == 5
    assert app_rule.app_motion_offset(25.0, 0.1) == 2          # round(2.5) == 2, as in app/pipeline.py


def test_app_frame_outputs_hold_each_sample_and_map_events_to_frames():
    sampled = {"idx": np.array([0, 5, 10])}
    cal = {"z": np.array([0.0, 5.0, 0.0]), "events": [(1, 1)]}
    z_frames, events = app_rule.app_frame_outputs(sampled, cal, 12, 5)
    assert z_frames.tolist() == [0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 0, 0]
    assert events == [(5, 9)]


# ------------------------------------------------------------------ separation and privacy
def _experiment_sources():
    return [p for p in EXP_DIR.glob("*.py")]


def test_app_and_src_never_import_the_experiment():
    for root in (PROJECT_ROOT / "app", PROJECT_ROOT / "src"):
        for p in root.rglob("*.py"):
            assert "person_avenue" not in p.read_text(encoding="utf-8", errors="ignore"), p


def test_experiment_modules_do_not_import_app_at_module_level():
    pattern = re.compile(r"^(from|import)\s+app\b", re.M)
    for p in _experiment_sources():
        assert not pattern.search(p.read_text(encoding="utf-8")), f"{p.name} imports app/ (the Colab bundle excludes it)"


def test_notebook_switches_start_disabled_and_it_parses():
    import ast
    nb = json.loads((EXP_DIR / "avenue_person_experiment.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    text = "\n".join(code)
    switches = ("MOUNT_DRIVE", "INSTALL_DEPS", "SETUP_ENVIRONMENT", "DOWNLOAD_WEIGHTS", "RUN_PRECHECK",
                "RUN_FEATURES", "RUN_FIT_FREEZE", "RUN_TEST", "SAVE_TO_DRIVE")
    for flag in switches:
        assert re.findall(rf"^{flag}\s*=\s*(\w+)", text, flags=re.M) == ["False"], flag


def test_notebook_runs_the_stages_in_the_approved_order():
    nb = json.loads((EXP_DIR / "avenue_person_experiment.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    text = "\n".join(code_cells)
    order = [text.index(f'main(["{s}"') for s in ("precheck", "features", "fit-freeze", "test")]
    assert order == sorted(order)
    # the Drive mount, the code restore, the checkpoints and the dataset are set up before any stage
    assert text.index("restore_checkpoints") < order[0]
    assert text.index("restore_avenue") < order[0]
    # saving comes last
    assert text.index("save_run_to_drive") > order[-1]
    # the weights download is its own switch, and it is not part of any stage
    weight_cells = [c for c in code_cells if "if DOWNLOAD_WEIGHTS:" in c]
    assert len(weight_cells) == 1 and "run_avenue" not in weight_cells[0]


# ------------------------------------------------------------------ weights, graphs, precheck, CLI

def test_weight_registry_matches_the_installed_torchvision():
    from torchvision.models import ResNet18_Weights
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights
    from experiments.person_avenue import weights as W
    by_enum = {"ResNet18_Weights.IMAGENET1K_V1": ResNet18_Weights.IMAGENET1K_V1,
               "FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1": FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1}
    assert len(W.WEIGHTS) == 2
    for e in W.WEIGHTS:
        assert by_enum[e["torchvision_enum"]].url == e["url"]
        assert e["url"].startswith("https://download.pytorch.org/models/")
        assert e["file"] == e["url"].rsplit("/", 1)[-1]
        assert e["file"].rsplit("-", 1)[-1].split(".")[0] == e["sha256_prefix"]
        assert len(e["sha256_full_observed"]) == 64 and e["sha256_full_observed"].startswith(e["sha256_prefix"])


def test_weight_verify_checks_size_prefix_and_full_hash(tmp_path):
    import hashlib
    from experiments.person_avenue import weights as W
    data = b"stand-in bytes, not a real checkpoint"
    p = tmp_path / "w.pth"
    p.write_bytes(data)
    full = hashlib.sha256(data).hexdigest()
    entry = {"file": "w.pth", "bytes": len(data), "sha256_prefix": full[:8], "sha256_full_observed": full}
    good = W.verify(p, entry)
    assert good["ok"] and good["prefix_ok"] and good["bytes_match"] and good["matches_laptop_copy"]
    assert not W.verify(p, dict(entry, sha256_prefix="00000000"))["ok"]
    assert not W.verify(p, dict(entry, bytes=len(data) + 1))["bytes_match"]
    wrong_full = W.verify(p, dict(entry, sha256_full_observed="0" * 64))
    assert wrong_full["prefix_ok"] and not wrong_full["matches_laptop_copy"] and not wrong_full["ok"]
    assert W.verify(tmp_path / "absent.pth", entry) == {"file": "w.pth", "present": False, "ok": False}


def test_verify_cache_reports_both_weights_read_only(tmp_path):
    from experiments.person_avenue import weights as W
    reports = W.verify_cache(tmp_path)
    assert [r["file"] for r in reports] == [e["file"] for e in W.WEIGHTS]
    assert all(r["present"] is False and r["ok"] is False for r in reports)
    assert list(tmp_path.iterdir()) == []      # nothing written into the cache folder


def test_graphs_write_the_three_tables_and_a_timeline(tmp_path):
    from experiments.person_avenue import graphs
    results = {
        "table_a": [{"variant": "appearance_motion", "frame_f1": 0.39, "event_f1@0.5": 0.2},
                    {"variant": "motion", "frame_f1": 0.30, "event_f1@0.5": 0.1}],
        "table_b": [{"variant": "person_appearance_motion", "frame_f1": 0.40, "frame_auc": 0.80},
                    {"variant": "whole_appearance_motion", "frame_f1": 0.39, "frame_auc": 0.84}],
        "table_c": [{"variant": v, "percentile": p, "frame_f1": 0.2 + p / 1000, "frame_fpr": 0.5}
                    for v in ("appearance_motion", "motion") for p in (90, 99)],
    }
    files = graphs.table_graphs(tmp_path, results)
    assert [f.name for f in files] == ["table_a_frame_and_event_f1.png", "table_b_person_vs_whole.png",
                                       "table_c_sensitivity.png"]
    labels = np.zeros(200, bool)
    labels[50:80] = True
    whole = np.linspace(0, 1, 200)
    tl = graphs.timeline_graph(tmp_path, "test/01", labels, whole, np.arange(0, 200, 5), whole[::5], 0.5, 0.6)
    assert tl.name == "timeline_test_01.png"
    for f in files + [tl]:
        assert f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f.name


def test_precheck_reads_the_real_ped2_checkpoint_and_no_labels(tmp_path):
    from experiments.person_avenue import evaluate, run_avenue
    ckpt = PROJECT_ROOT / CFG["person_avenue"]["reference_checkpoints"]["appearance_motion"]
    if not ckpt.is_file():
        pytest.skip("Ped2 checkpoint is not on this machine")
    rep = run_avenue.stage_precheck(CFG, tmp_path)
    am = rep["checkpoints"]["appearance_motion"]
    assert rep["threshold_ok"] is True
    assert am["sha256"] == "44155f6a591cc93900df131a321cec7a16729baf9ddfb705b4eedc194ed30cb8"
    assert am["bytes"] == 858473
    assert len(am["validation_videos"]) == 3
    assert abs(am["validation_p99_threshold"] - 1.578) <= CFG["person_avenue"]["reproduction"]["threshold_tolerance"]
    events = [e["event"] for e in RunGate(tmp_path).entries()]
    assert events == ["stage_precheck_started", "stage_precheck_finished"]
    assert not RunGate(tmp_path).test_labels_already_read()
    assert (tmp_path / "precheck.json").is_file()

    bad = copy.deepcopy(CFG)
    bad["person_avenue"]["reproduction"]["threshold"] = 1.0
    with pytest.raises(evaluate.ReproductionError):
        run_avenue.stage_precheck(bad, tmp_path / "bad")


def test_cli_runs_precheck_before_features_and_refuses_unknown_stages(tmp_path, monkeypatch):
    from experiments.person_avenue import run_avenue
    calls = []
    monkeypatch.setattr(run_avenue, "stage_precheck", lambda cfg, d: calls.append("precheck") or {"threshold_ok": True})
    monkeypatch.setattr(run_avenue, "stage_features", lambda cfg, d: calls.append("features") or {})
    monkeypatch.setattr(run_avenue, "stage_fit_freeze",
                        lambda cfg, d: calls.append("fit-freeze") or {"frozen_at": "x", "sha256": "0" * 64})
    monkeypatch.setattr(run_avenue, "stage_test", lambda cfg, d: calls.append("test") or {})
    assert run_avenue.main(["precheck", "--run-dir", str(tmp_path)]) == 0
    assert calls == ["precheck"]
    calls.clear()
    assert run_avenue.main(["all", "--run-dir", str(tmp_path)]) == 0
    assert calls == ["precheck", "features", "fit-freeze", "test"]
    with pytest.raises(SystemExit):
        run_avenue.main(["download", "--run-dir", str(tmp_path)])


def test_no_downloads_or_credentials_in_the_experiment_files():
    email = re.compile(r"[\w.+-]+@[A-Za-z][\w-]*\.[A-Za-z]{2,}")   # a real address, not 'event_f1@0.1'
    secrets = re.compile(r"(api[_-]?key|secret|access[_-]?token|ya29\.|AKIA[0-9A-Z]{12})", re.I)
    downloads = ("wget ", "curl ", "urlretrieve", "requests.get", "gdown", "kaggle ")
    files = _experiment_sources() + [EXP_DIR / "README.md", EXP_DIR / "avenue_person_experiment.ipynb",
                                     PROJECT_ROOT / "configs" / "person_avenue.yaml"]
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not email.search(text), p.name
        assert not secrets.search(text), p.name
        for d in downloads:
            assert d not in text, (p.name, d)


# ------------------------------------------------------------------ the four stages on a synthetic Avenue tree
class _FakeCNN:
    """Stands in for ResNet-18 (no weight download). Deterministic, 512-d, uses the batch size the research code reads."""
    dim = 512
    batch_size = 32

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        m = x.reshape(len(x), 3, -1).mean(axis=2)
        feats = np.concatenate([m, m ** 2, np.sin(3 * m)], axis=1)
        return np.tile(feats, (1, 57))[:, :512].astype(np.float32)


def _build_fake_avenue(root: Path, n_frames: int = 60, h: int = 96, w: int = 128) -> None:
    for split, count in (("training", 16), ("testing", 21)):
        d = root / "Avenue Dataset" / f"{split}_videos"
        d.mkdir(parents=True)
        for i in range(1, count + 1):
            vw = cv2.VideoWriter(str(d / f"{i:02d}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (w, h))
            for k in range(n_frames):
                f = np.zeros((h, w, 3), np.uint8)
                x = 5 + (k * 3) % (w - 50)
                f[20:80, x:x + 40] = (200, 200, 200)
                vw.write(f)
            vw.release()
    mk = root / "testing_label_mask"
    mk.mkdir()
    for i in range(1, 22):
        frames = []
        for k in range(n_frames):
            m = np.zeros((h, w), np.uint8)
            if i % 3 == 0 and 30 <= k < 40:
                m[20:80, 10:60] = 1
            frames.append(m)
        _write_mask_file(mk / f"{i}_label.mat", frames)


@pytest.fixture
def fake_backbones(monkeypatch):
    import src.features.appearance as appearance
    import src.features.extract as extract
    from experiments.person_avenue import features as feats_mod
    monkeypatch.setattr(extract, "get_appearance_extractor", lambda cfg: _FakeCNN())
    monkeypatch.setattr(appearance, "get_appearance_extractor", lambda cfg: _FakeCNN())
    monkeypatch.setattr(feats_mod, "PersonDetector", lambda *a, **k: _FakeDetector())


@pytest.mark.skipif(not (PROJECT_ROOT / CFG["person_avenue"]["reference_checkpoints"]["appearance_motion"]).is_file(),
                    reason="Ped2 checkpoint is not on this machine (see TEAMMATE_SETUP.md, section 6)")
def test_stages_run_in_order_and_labels_wait_for_the_freeze(tmp_path, fake_backbones, monkeypatch):
    from experiments.person_avenue import run_avenue
    root = tmp_path / "avenue"
    _build_fake_avenue(root)
    cfg = copy.deepcopy(CFG)
    cfg["datasets"]["avenue"]["root"] = str(root)
    cfg["project"]["cache_dir"] = str(tmp_path / "cache")
    cfg["project"]["output_dir"] = str(tmp_path / "out")
    run = tmp_path / "run"
    gate = RunGate(run)

    info = run_avenue.stage_check(cfg)
    assert info["problems"] == [] and info["label_mask_files"] == 21

    run_avenue.stage_features(cfg, run)
    assert not gate.test_labels_already_read()
    with pytest.raises(LeakageError, match="freeze"):          # the test stage refuses before any freeze
        run_avenue.stage_test(cfg, run)

    body = run_avenue.stage_fit_freeze(cfg, run)
    assert body["calibration_clips"] == list(protocol.CALIBRATION_KEYS)

    # Step 0 gate: synthetic data does not reproduce Objective 3, so nothing is reported
    with pytest.raises(evaluate.ReproductionError):
        run_avenue.stage_test(cfg, run)
    assert not (run / "RESULTS.md").exists()

    # the table code path, with the Step 0 gate bypassed for this test only
    monkeypatch.setattr(evaluate, "check_reproduction",
                        lambda frozen, clips, cfg: {"row": {}, "threshold": 1.0, "expected": {}})
    run_avenue.stage_test(cfg, run)
    assert (run / "RESULTS.md").exists()
    for name in ("table_a.csv", "table_b.csv", "table_c.csv", "association.json", "manifest.json"):
        assert (run / name).exists(), name

    events = [e["event"] for e in gate.entries()]
    assert events.index("thresholds_frozen") < events.index("test_labels_read")
    assert gate.load_frozen()["sha256"] == body["sha256"]        # the frozen file was not changed by the test stage
