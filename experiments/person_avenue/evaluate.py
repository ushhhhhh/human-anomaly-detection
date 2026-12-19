"""Fitting, threshold freezing and test evaluation for the Avenue per-person experiment.

LEAKAGE SAFEGUARDS (the reason this module is written the way it is)
  1. calibration_thresholds() accepts only the four calibration clips. Any other clip key raises.
  2. RunGate.freeze() writes thresholds.json ONCE, with a SHA-256 digest of its contents. It refuses to
     run if the file exists, if the clip set is not exactly the calibration set, or if any test label has
     already been read in this run (access_log.jsonl).
  3. RunGate.open_test_labels() is the ONLY way test labels are read. It requires a valid frozen file,
     and it logs every read BEFORE reading.
  4. evaluate_test() takes the frozen thresholds, not calibration data. Its signature is checked in tests.
  5. load_frozen() recomputes the digest, so any edit to thresholds.json after freezing is detected.

Scores and metrics follow the research conventions used by experiments/app_anomaly/evaluate_app.py:
  * frame AUC is computed on the SMOOTHED score (the same score that is thresholded);
  * frame predictions are the frames covered by the final events (after minimum length and merge gap);
  * event matching is one-to-one, greedy, at each tIoU threshold (src/evaluation/event_metrics.py).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.data.annotations import labels_to_intervals
from src.evaluation.event_detection import detect_events
from src.evaluation.event_metrics import evaluate_events
from src.evaluation.frame_metrics import binary_metrics, frame_auc
from src.models.anomaly_scorer import calibrate_threshold, process, smooth_scores
from src.models.baseline import NormalityModel
from src.features.extract import expand_to_all_frames

from . import protocol

FRAME_SETS = ("appearance", "motion", "appearance_motion")
THRESHOLD_FILE = "thresholds.json"
ACCESS_LOG = "access_log.jsonl"


class LeakageError(RuntimeError):
    """A rule of the protocol would have been broken (thresholds from test data, late freeze, edited file)."""


class ReproductionError(RuntimeError):
    """The reproduction of the Objective 3 numbers did not match. Nothing downstream may be reported."""


def _pkey(p) -> str:
    return f"{float(p):g}"


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- run gate
class RunGate:
    """Owns one run folder's threshold file and its access log."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @property
    def threshold_path(self) -> Path:
        return self.run_dir / THRESHOLD_FILE

    @property
    def log_path(self) -> Path:
        return self.run_dir / ACCESS_LOG

    def log(self, event: str, **fields) -> None:
        entry = {"time": dt.datetime.now().isoformat(timespec="seconds"), "event": event, **fields}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def entries(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_labels_already_read(self) -> bool:
        return any(e["event"] == "test_labels_read" for e in self.entries())

    def freeze(self, calibration_keys, thresholds: dict) -> dict:
        keys = sorted(calibration_keys)
        if keys != sorted(protocol.CALIBRATION_KEYS):
            raise LeakageError(f"freeze needs exactly the calibration clips {sorted(protocol.CALIBRATION_KEYS)}, got {keys}")
        if self.test_labels_already_read():
            raise LeakageError("test labels were already read in this run, so thresholds can no longer be frozen. "
                               "Start a new run folder.")
        if self.threshold_path.exists():
            raise FileExistsError(f"{self.threshold_path} already exists; thresholds are never overwritten")
        body = {"schema": 1, "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
                "calibration_clips": keys, "thresholds": thresholds}
        body["sha256"] = _digest(body)
        self.threshold_path.write_text(json.dumps(body, indent=1), encoding="utf-8")
        self.log("thresholds_frozen", sha256=body["sha256"], calibration_clips=keys)
        return body

    def load_frozen(self) -> dict:
        if not self.threshold_path.exists():
            raise LeakageError("no frozen thresholds in this run: run the freeze step before any test label is read")
        body = json.loads(self.threshold_path.read_text(encoding="utf-8"))
        stored = body.pop("sha256", None)
        if stored is None or _digest(body) != stored:
            raise LeakageError("thresholds.json was changed after it was frozen (digest mismatch)")
        body["sha256"] = stored
        return body

    def open_test_labels(self, keys, reader) -> dict:
        """Read test labels for the given clip keys. Requires a valid frozen file; logs before reading."""
        self.load_frozen()
        keys = list(keys)
        if not all(k.startswith("test/") for k in keys):
            raise LeakageError("open_test_labels accepts testing-split clip keys only")
        self.log("test_labels_read", clips=keys)
        return {k: reader(k) for k in keys}


# ----------------------------------------------------------------------------- models
def fit_frame_models(fit_feats: list[dict], cfg: dict) -> dict[str, NormalityModel]:
    """In-domain whole-frame models, fitted on the fit clips only."""
    return {fs: NormalityModel.from_config(cfg, fs).fit(fit_feats) for fs in FRAME_SETS}


def fit_person_models(fit_person: list[dict], cfg: dict) -> dict[str, NormalityModel]:
    """In-domain per-person models, fitted on the measurable-person rows of the fit clips only."""
    usable = [p for p in fit_person if len(p["appearance"]) > 0]
    if not usable:
        raise ValueError("no measurable persons in the fit clips")
    return {fs: NormalityModel.from_config(cfg, fs).fit(usable) for fs in FRAME_SETS}


def whole_raw(model: NormalityModel, feats: dict) -> np.ndarray:
    return expand_to_all_frames(model.score(feats), feats["frame_indices"], int(feats["n_frames"])).astype(float)


def person_raw(model: NormalityModel, pf: dict) -> np.ndarray:
    if len(pf["appearance"]) == 0:
        return np.zeros(0)
    return model.score({"appearance": pf["appearance"], "motion": pf["motion"]}).astype(float)


# ----------------------------------------------------------------------------- per-person series
@dataclass
class PersonSeries:
    """Per-person scores on the sample grid. Rows are measurable persons; samples are sampled frames."""
    sample_frames: np.ndarray        # (S,) frame index of each sample
    frames: np.ndarray               # (M,) frame index of each row
    track: np.ndarray                # (M,)
    boxes: np.ndarray                # (M, 4)
    raw: np.ndarray                  # (M,) k-NN distance per row
    smooth: np.ndarray               # (M,) distance smoothed along each track segment
    pos: np.ndarray                  # (M,) sample index of each row
    frame_max_raw: np.ndarray        # (S,) max raw over persons, NaN when none
    frame_max_smooth: np.ndarray     # (S,) max smoothed over persons, NaN when none
    top: np.ndarray                  # (S,) row index of the top-scoring person, -1 when none
    members: list = field(default_factory=list)   # per sample: array of row indices
    coverage: np.ndarray | None = None            # (M,) anomaly-pixel coverage, filled only after labels are read

    @property
    def has_person(self) -> np.ndarray:
        return ~np.isnan(self.frame_max_smooth)

    def smooth_filled(self) -> np.ndarray:
        return np.where(np.isnan(self.frame_max_smooth), -np.inf, self.frame_max_smooth)


def person_series(pf: dict, raw: np.ndarray, cfg: dict) -> PersonSeries:
    exp = cfg["person_avenue"]
    every = int(exp["sample_every_frames"])
    sample_fps = float(pf["fps"]) / every
    sw = max(1, int(round(float(exp["person_smoothing_s"]) * sample_fps)))
    frames = np.asarray(pf["frame"], np.int64)
    tracks = np.asarray(pf["track"], np.int64)
    sample_frames = np.asarray(pf["sample_frames"], np.int64)
    raw = np.asarray(raw, float)
    M, S = len(frames), len(sample_frames)

    smooth = raw.copy()
    if M:
        order = np.lexsort((frames, tracks))
        start = 0
        for k in range(1, M + 1):
            boundary = (k == M or tracks[order[k]] != tracks[order[k - 1]]
                        or frames[order[k]] - frames[order[k - 1]] != every)
            if boundary:
                idx = order[start:k]
                smooth[idx] = smooth_scores(raw[idx], "gaussian", sw)
                start = k

    pos = np.searchsorted(sample_frames, frames).astype(np.int64) if M else np.zeros(0, np.int64)
    if M and not np.array_equal(sample_frames[pos], frames):
        raise ValueError("person rows do not lie on the sample grid")
    fmax_raw = np.full(S, np.nan)
    fmax_sm = np.full(S, np.nan)
    top = np.full(S, -1, np.int64)
    for k in range(M):
        p = pos[k]
        if np.isnan(fmax_raw[p]) or raw[k] > fmax_raw[p]:
            fmax_raw[p] = raw[k]
        if np.isnan(fmax_sm[p]) or smooth[k] > fmax_sm[p]:
            fmax_sm[p] = smooth[k]
            top[p] = k
    if M:
        srt = np.argsort(pos, kind="stable")
        groups = np.split(srt, np.cumsum(np.bincount(pos, minlength=S))[:-1])
    else:
        groups = [np.zeros(0, np.int64) for _ in range(S)]
    return PersonSeries(sample_frames=sample_frames, frames=frames, track=tracks,
                        boxes=np.asarray(pf["box"], float).reshape(-1, 4), raw=raw, smooth=smooth,
                        pos=pos, frame_max_raw=fmax_raw, frame_max_smooth=fmax_sm, top=top,
                        members=[np.asarray(g, np.int64) for g in groups])


def fill_coverage(series: PersonSeries, coverage: np.ndarray) -> PersonSeries:
    series.coverage = np.asarray(coverage, float)
    return series


# ----------------------------------------------------------------------------- thresholds
def calibration_thresholds(clips: dict[str, dict], cfg: dict) -> dict:
    """Thresholds from CALIBRATION clips only.

    clips: {clip_key: {"whole_raw": {fs: per-frame raw}, "person_smooth": {fs: per-sample max smoothed (NaN ok)}}}
    """
    bad = [k for k in clips if k not in protocol.CALIBRATION_KEYS]
    if bad:
        raise LeakageError(f"thresholds may use calibration clips only; got {bad}")
    if sorted(clips) != sorted(protocol.CALIBRATION_KEYS):
        raise LeakageError("thresholds need every calibration clip, and nothing else")
    post = cfg["postprocessing"]
    pcts = [float(p) for p in cfg["person_avenue"]["percentiles"]]
    keys = sorted(clips)
    out = {"whole_frame": {}, "per_person": {}}
    for fs in FRAME_SETS:
        raws = [clips[k]["whole_raw"][fs] for k in keys]
        out["whole_frame"][fs] = {_pkey(p): calibrate_threshold(raws, post, percentile=p) for p in pcts}
        pooled = np.concatenate([np.asarray(clips[k]["person_smooth"][fs], float) for k in keys])
        pooled = pooled[~np.isnan(pooled)]
        if pooled.size == 0:
            raise ValueError(f"no measurable persons in the calibration clips for {fs}")
        out["per_person"][fs] = {_pkey(p): float(np.percentile(pooled, p)) for p in pcts}
    return out


# ----------------------------------------------------------------------------- test data container
@dataclass
class EvalClip:
    key: str
    n_frames: int
    fps: float
    labels: np.ndarray                       # (N,) 0/1 per frame (read through the gate)
    whole_raw: dict                          # fs and reference names -> per-frame raw scores
    person: dict                             # fs -> PersonSeries on the sample grid
    grid: np.ndarray                         # sample frames
    stride: int
    app_z: np.ndarray | None = None
    app_events: list = field(default_factory=list)

    @property
    def has_person(self) -> np.ndarray:
        return self.person[FRAME_SETS[-1]].has_person

    @property
    def gt_events(self) -> list:
        return labels_to_intervals(self.labels)


# ----------------------------------------------------------------------------- metric helpers
@dataclass
class Part:
    key: str
    y: np.ndarray
    pred: np.ndarray
    score: np.ndarray | None
    events: list
    gt: list


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def events_on_grid(series: np.ndarray, grid: np.ndarray, thr: float, stride: int, pp: dict,
                   n_frames: int) -> list:
    """Events on a sample grid, returned as FRAME intervals. Min length and merge gap are given in frames
    (postprocessing) and converted to samples. For stride 1 this is exactly the research rule."""
    min_len = max(1, round(int(pp["min_event_length"]) / stride))
    gap = max(1, round(int(pp["merge_gap"]) / stride))
    segs = detect_events(series, thr, min_len, gap)
    return [(int(grid[s]), int(min(n_frames - 1, grid[e] + stride - 1))) for s, e in segs]


def events_mask(events: list, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for s, e in events:
        m[s:e + 1] = True
    return m


def metric_row(name: str, parts: list[Part], tious) -> dict:
    y = np.concatenate([p.y for p in parts]) if parts else np.zeros(0, int)
    pred = np.concatenate([p.pred for p in parts]) if parts else np.zeros(0, bool)
    fm = binary_metrics(pred, y)
    scored = [p for p in parts if p.score is not None]
    auc = frame_auc([p.score for p in scored], [p.y for p in scored]) if scored else float("nan")
    row = {"variant": name, "frame_auc": _r(auc), "frame_precision": _r(fm["precision"]),
           "frame_recall": _r(fm["recall"]), "frame_f1": _r(fm["f1"]), "frame_fpr": _r(fm["fpr"]),
           "frame_fp": fm["fp"], "frames": int(len(y)), "predicted_frame_share": _r(float(pred.mean()) if len(pred) else 0.0)}
    for t in tious:
        agg, _ = evaluate_events([(p.key, p.events, p.gt) for p in parts], float(t))
        row[f"event_precision@{_pkey(t)}"] = _r(agg["event_precision"])
        row[f"event_recall@{_pkey(t)}"] = _r(agg["event_recall"])
        row[f"event_f1@{_pkey(t)}"] = _r(agg["event_f1"])
        row[f"false_alarm_events@{_pkey(t)}"] = agg["false_alarms"]
    row["predicted_events"] = int(sum(len(p.events) for p in parts))
    return row


def full_variant(name, clips, sm_fn, thr, pp, tious, auc=True) -> dict:
    """Every frame of every clip. sm_fn(clip) returns the smoothed per-frame score."""
    parts = []
    for c in clips:
        sm = sm_fn(c)
        ev = events_on_grid(sm, np.arange(c.n_frames), thr, 1, pp, c.n_frames)
        pred = events_mask(ev, c.n_frames)
        parts.append(Part(c.key, c.labels, pred, sm if auc else None, ev, c.gt_events))
    return metric_row(name, parts, tious)


def grid_variant(name, clips, series_fn, thr, pp, tious, exp=None, auc=True) -> dict:
    """Sampled frames that contain at least one measurable person (the same frames for every variant).
    series_fn(clip) returns the smoothed score on the sample grid, with -inf where there is no person."""
    parts = []
    for c in clips:
        series = series_fn(c)
        has = c.has_person
        ev = events_on_grid(series, c.grid, thr, c.stride, pp, c.n_frames)
        pred_full = events_mask(ev, c.n_frames)
        parts.append(Part(c.key, c.labels[c.grid][has], pred_full[c.grid][has],
                          series[has] if auc else None, ev, c.gt_events))
    return metric_row(name, parts, tious)


def _false_alarm_rate(clips, row: dict, tious) -> float:
    """False-alarm events per hour of normal test footage (frames labelled 0)."""
    hours = sum(float((c.labels == 0).sum()) / c.fps for c in clips) / 3600.0
    return _r(row[f"false_alarm_events@{_pkey(0.5)}"] / hours, 2) if hours > 0 else None


# ----------------------------------------------------------------------------- association
def association(clips, fs: str, thr: float, cover: float) -> dict:
    """Anomaly-region overlap (NOT tracking accuracy). Among sampled frames that are anomalous and contain at
    least one measurable person: does the top-scoring person's box cover at least `cover` of the anomaly pixels?
    The random baseline is the exact expected rate for a person chosen uniformly among the measurable people."""
    n_anom = n_anom_person = hit_top = hit_top_flagged = 0
    random_expect = 0.0
    for c in clips:
        s = c.person[fs]
        if s.coverage is None:
            raise LeakageError("association needs coverage, which needs test labels (read through the gate)")
        for k, frame in enumerate(s.sample_frames):
            if c.labels[frame] == 0:
                continue
            n_anom += 1
            mem = s.members[k]
            if mem.size == 0:
                continue
            n_anom_person += 1
            cov = np.nan_to_num(s.coverage[mem], nan=0.0)
            top = int(s.top[k])
            top_cov = float(np.nan_to_num(s.coverage[top], nan=0.0)) if top >= 0 else 0.0
            hit = top_cov >= cover
            hit_top += int(hit)
            hit_top_flagged += int(hit and s.frame_max_smooth[k] >= thr)
            random_expect += float((cov >= cover).mean())
    if n_anom_person == 0:
        return {"anomalous_samples": n_anom, "with_measurable_person": 0}
    return {"anomalous_samples": n_anom, "with_measurable_person": n_anom_person,
            "top_person_covers_anomaly": _r(hit_top / n_anom_person),
            "top_person_covers_and_flagged": _r(hit_top_flagged / n_anom_person),
            "random_person_covers_anomaly_expected": _r(random_expect / n_anom_person)}


# ----------------------------------------------------------------------------- evaluation
def check_reproduction(frozen: dict, clips, cfg: dict) -> dict:
    """Step 0: the Ped2 checkpoint on Avenue must reproduce the Objective 3 numbers. Raises otherwise."""
    rep = cfg["person_avenue"]["reproduction"]
    post = cfg["postprocessing"]
    thr = float(frozen["thresholds"]["reference_ped2"]["appearance_motion"])
    row = full_variant("reproduction", clips, lambda c: process(c.whole_raw["ped2_appearance_motion"], post),
                       thr, post, [0.5])
    checks = {
        "frame_auc": (row["frame_auc"], float(rep["frame_auc"]), float(rep["tolerance"])),
        "frame_f1": (row["frame_f1"], float(rep["frame_f1"]), float(rep["tolerance"])),
        "frame_fpr": (row["frame_fpr"], float(rep["frame_fpr"]), float(rep["tolerance"])),
        "threshold": (round(thr, 3), float(rep["threshold"]), float(rep["threshold_tolerance"])),
    }
    failed = {k: {"got": g, "expected": e} for k, (g, e, tol) in checks.items()
              if g is None or abs(g - e) > tol}
    if failed:
        raise ReproductionError(f"Ped2 reproduction on Avenue does not match Objective 3: {failed}. "
                                f"Stop here: the new code path is wrong.")
    return {"row": row, "threshold": thr, "expected": {k: v[1] for k, v in checks.items()}}


def evaluate_test(frozen: dict, clips: list[EvalClip], cfg: dict) -> dict:
    """All tables for the test clips. Uses ONLY the frozen thresholds (never calibration data)."""
    exp, pp = cfg["person_avenue"], cfg["postprocessing"]
    thr = frozen["thresholds"]
    op = _pkey(exp["operating_percentile"])
    tious = [float(t) for t in exp["tiou_thresholds"]]
    cover = float(exp["anomaly_cover"])
    post_sm = lambda raw: process(raw, pp)

    # ---- Table A: whole frame, every frame
    table_a = []
    table_a.append(full_variant("Flag every frame (no model)", clips, lambda c: np.zeros(c.n_frames),
                                -np.inf, pp, tious, auc=False) | {"threshold": "none"})
    for name, key in (("Ped2 checkpoint, appearance + motion (reference)", "ped2_appearance_motion"),
                      ("Ped2 checkpoint, appearance only (reference)", "ped2_appearance")):
        t = thr["reference_ped2"][key.replace("ped2_", "")]
        table_a.append(full_variant(name, clips, lambda c, k=key: post_sm(c.whole_raw[k]), t, pp, tious)
                       | {"threshold": f"Ped2 validation p99 = {t:.3f}"})
    for fs in FRAME_SETS:
        t = thr["whole_frame"][fs][op]
        table_a.append(full_variant(f"In-domain Avenue, {fs.replace('_', ' + ')}", clips,
                                    lambda c, f=fs: post_sm(c.whole_raw[f]), t, pp, tious)
                       | {"threshold": f"Avenue calibration p{op} = {t:.3f}"})
    app_parts =[Part(c.key, c.labels, events_mask(c.app_events, c.n_frames), c.app_z, c.app_events, c.gt_events)
                 for c in clips]
    app_row = metric_row("Application rule (within-clip z >= 3.5)", app_parts, tious) | {"threshold": "none (labels not used)"}
    table_a.append(app_row)

    # ---- Table B: per person, sampled frames with at least one measurable person
    table_b = []
    for fs in FRAME_SETS:
        t = thr["per_person"][fs][op]
        table_b.append(grid_variant(f"Per-person, {fs.replace('_', ' + ')}", clips,
                                    lambda c, f=fs: c.person[f].smooth_filled(), t, pp, tious, exp)
                       | {"threshold": f"Avenue calibration p{op} = {t:.3f}"})
    for fs in FRAME_SETS:
        t = thr["whole_frame"][fs][op]
        table_b.append(grid_variant(f"Whole-frame, {fs.replace('_', ' + ')} (same frames)", clips,
                                    lambda c, f=fs: post_sm(c.whole_raw[f])[c.grid], t, pp, tious, exp)
                       | {"threshold": f"Avenue calibration p{op} = {t:.3f}"})
    table_b.append(grid_variant("Flag every frame (same frames)", clips, lambda c: np.zeros(len(c.grid)),
                                -np.inf, pp, tious, exp, auc=False) | {"threshold": "none"})

    # ---- association (anomaly-region overlap)
    assoc = {fs: association(clips, fs, thr["per_person"][fs][op], cover) for fs in FRAME_SETS}

    # ---- Table C: threshold sensitivity
    table_c = []
    pcts = [_pkey(p) for p in exp["percentiles"]]
    for fs in FRAME_SETS:
        for p in pcts:
            t = thr["whole_frame"][fs][p]
            row = full_variant(f"Whole-frame, {fs.replace('_', ' + ')}", clips,
                               lambda c, f=fs: post_sm(c.whole_raw[f]), t, pp, tious)
            table_c.append({**row, "percentile": p, "threshold": round(t, 4),
                            "false_alarms_per_normal_hour": _false_alarm_rate(clips, row, tious)})
    for fs in FRAME_SETS:
        for p in pcts:
            t = thr["per_person"][fs][p]
            row = grid_variant(f"Per-person, {fs.replace('_', ' + ')}", clips,
                               lambda c, f=fs: c.person[f].smooth_filled(), t, pp, tious, exp)
            table_c.append({**row, "percentile": p, "threshold": round(t, 4),
                            "false_alarms_per_normal_hour": _false_alarm_rate(clips, row, tious)})

    return {"table_a": table_a, "table_b": table_b, "association": assoc, "table_c": table_c}
