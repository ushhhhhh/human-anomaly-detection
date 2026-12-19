"""Posture rules for sitting, standing and walking (EXPERIMENTAL, not validated).

This module does NOT run a pose model. It takes per-person landmark features
(produced from MediaPipe Pose landmarks, or from any other pose source) and
turns them into labelled windows and segments. A pose backend is not
installed in the application yet (see app/README.md), so the pipeline reports
"pose backend not installed" and produces no posture labels.

Rules
- Lower body not visible (knees or ankles not measurable) -> "not_measurable".
  A seated or cropped person is never assumed to be standing.
- Standing / sitting come from the knee-to-hip height ratio in torso lengths.
  Being stationary is NOT evidence of sitting.
- Walking needs sustained hip movement AND visible ankles. A stationary person
  is never labelled walking.
- Labels are decided per window (default 2 s), so they do not flicker frame by
  frame. Consecutive windows with the same label form a segment; segments
  shorter than `min_segment_s` are dropped.

Thresholds are PROVISIONAL defaults. They have not been fitted or validated on
labelled clips, so no accuracy is claimed. Raw ratios on sample footage were
not used to choose them (that would be tuning without labels).
"""
from __future__ import annotations

from statistics import median

DEFAULTS = {
    "standing_min_ratio": 1.0,    # knee-hip ratio (torso lengths) at or above: standing candidate
    "sitting_max_ratio": 0.5,     # at or below: sitting candidate; in between: uncertain
    "walk_min_speed": 0.5,        # hip speed, torso lengths per second (median over the window)
    "min_ankle_share": 0.5,       # walking needs ankles visible in at least this share of samples
    "min_valid_share": 0.5,       # window needs this share of samples with usable knees
    "min_vote_share": 0.6,        # majority needed for a standing / sitting label
    "window_s": 2.0,
    "min_samples": 3,
    "min_segment_s": 2.0,
    "max_sample_gap_s": 1.0,      # a longer gap breaks the speed estimate
}

LABELS = ("standing", "sitting", "walking", "uncertain", "not_measurable")


def _cfg(cfg: dict | None) -> dict:
    return {**DEFAULTS, **(cfg or {})}


def hip_speeds(samples: list[dict], max_gap_s: float) -> list[float | None]:
    """Hip-centre speed in torso lengths per second, per sample of one person.

    `samples` are sorted by time; each has t, hip_x, hip_y, torso_px.
    The first sample, or one after a long gap, has no speed."""
    out: list[float | None] = [None]
    for a, b in zip(samples, samples[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0 or dt > max_gap_s:
            out.append(None)
            continue
        torso = max(1.0, (a["torso_px"] + b["torso_px"]) / 2)
        dist = ((b["hip_x"] - a["hip_x"]) ** 2 + (b["hip_y"] - a["hip_y"]) ** 2) ** 0.5
        out.append(dist / torso / dt)
    return out


def classify_window(samples: list[dict], c: dict) -> str:
    """Label one window of one person. `samples` carry knee_ratio (or None),
    knee_visible, ankle_visible and speed (or None)."""
    n = len(samples)
    if n < c["min_samples"]:
        return "not_measurable"
    valid = [s for s in samples if s["knee_visible"] and s["knee_ratio"] is not None]
    if len(valid) / n < c["min_valid_share"]:
        return "not_measurable"

    speeds = [s["speed"] for s in samples if s.get("speed") is not None]
    ankles = sum(1 for s in samples if s["ankle_visible"]) / n
    if speeds and median(speeds) >= c["walk_min_speed"] and ankles >= c["min_ankle_share"]:
        return "walking"

    votes = {"standing": 0, "sitting": 0, "uncertain": 0}
    for s in valid:
        r = s["knee_ratio"]
        if r >= c["standing_min_ratio"]:
            votes["standing"] += 1
        elif r <= c["sitting_max_ratio"]:
            votes["sitting"] += 1
        else:
            votes["uncertain"] += 1
    best = max(votes, key=votes.get)
    if best != "uncertain" and votes[best] / len(valid) >= c["min_vote_share"]:
        return best
    return "uncertain"


def analyse_track(samples: list[dict], cfg: dict | None = None) -> list[dict]:
    """Segments for one tracked person. `samples`: dicts with t, hip_x, hip_y,
    torso_px, knee_visible, ankle_visible, knee_ratio (or None)."""
    c = _cfg(cfg)
    if not samples:
        return []
    samples = sorted(samples, key=lambda s: s["t"])
    sp = hip_speeds(samples, c["max_sample_gap_s"])
    for s, v in zip(samples, sp):
        s["speed"] = v
    t0, t1 = samples[0]["t"], samples[-1]["t"]
    windows = []
    w_start = t0
    while w_start <= t1:
        w_end = w_start + c["window_s"]
        inside = [s for s in samples if w_start <= s["t"] < w_end]
        if inside:
            windows.append((w_start, min(w_end, t1 + 1e-6), classify_window(inside, c), len(inside)))
        w_start = w_end

    segments: list[dict] = []
    for start, end, label, n in windows:
        if segments and segments[-1]["label"] == label:
            segments[-1]["end_s"] = round(end, 2)
            segments[-1]["windows"] += 1
            segments[-1]["samples"] += n
        else:
            segments.append({"label": label, "start_s": round(start, 2), "end_s": round(end, 2),
                             "windows": 1, "samples": n})
    return [s for s in segments if s["end_s"] - s["start_s"] >= c["min_segment_s"]]


def analyse_people(features_by_track: dict[int, list[dict]], cfg: dict | None = None) -> dict:
    """Per-person posture segments plus plain-language status for the report."""
    c = _cfg(cfg)
    people = []
    for tid, samples in sorted(features_by_track.items()):
        segs = analyse_track([dict(s) for s in samples], c)
        if segs:
            people.append({"track_id": tid, "segments": segs})
    status = "ok" if people else "no_observations"
    return {"experimental": True, "status": status, "people": people,
            "labels": list(LABELS), "thresholds": {k: c[k] for k in (
                "standing_min_ratio", "sitting_max_ratio", "walk_min_speed", "window_s", "min_segment_s")},
            "validated": False,
            "not_validated": ("Thresholds are provisional. No labelled posture clips have been "
                              "evaluated, so no accuracy is claimed.")}


def assign_poses_to_people(pose_points: list[tuple[float, float]],
                           person_boxes: list[tuple[tuple[float, float, float, float], int]]) -> list[int | None]:
    """Give each pose (its hip centre, pixels) the track id of the person box
    that contains it. If several boxes contain it, the one whose centre is
    nearest wins. A pose inside no box is left unassigned (None)."""
    out: list[int | None] = []
    for (px, py) in pose_points:
        best, best_d = None, None
        for (x1, y1, x2, y2), tid in person_boxes:
            if x1 <= px <= x2 and y1 <= py <= y2:
                d = ((px - (x1 + x2) / 2) ** 2 + (py - (y1 + y2) / 2) ** 2) ** 0.5
                if best_d is None or d < best_d:
                    best, best_d = tid, d
        out.append(best)
    return out

