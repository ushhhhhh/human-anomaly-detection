"""People counting: visible in each frame vs estimated unique people in the video.

Inputs come from the existing detector and tracker (app/detection.py):
- `samples`: one entry per detector sample: {"t", "people", "dets", "ids"}
- `tracks`: SimpleTracker.tracks (each has points (t, cx, cy, height, score))

Two different numbers are reported, and they are never mixed:
- visible_*: how many people the detector found in ONE sampled frame.
  Exact for that frame, up to detector misses (small or occluded people).
- unique_estimate: distinct tracked people across the video. This is an
  APPROXIMATION: the tracker is not a re-identification model, so a person who
  is hidden for longer than the tracker's gap, or who leaves and returns, is
  counted again. Brief one-off detections are excluded from the estimate.

No ground-truth counts exist yet, so no counting accuracy is claimed here.
The thresholds below are provisional defaults, not validated values.
"""
from __future__ import annotations

from statistics import median

DEFAULTS = {
    "min_track_points": 3,        # a track needs this many detector samples (~1.5 s at 2 fps)
    "min_track_span_s": 1.0,      # and must last at least this long
    "edge_margin_s": 1.0,         # arriving/leaving is judged this far from the video start/end
    "low_score": 0.75,            # person detections below this score count as low confidence
    "max_low_score_share": 0.4,   # above this share, the count is flagged approximate
    "max_brief_share": 0.6,       # above this share of brief tracks, the count is flagged approximate
}


def summarise_people(samples: list[dict], tracks: list, cfg: dict | None = None) -> dict:
    c = {**DEFAULTS, **(cfg or {})}
    if not samples:
        return {"status": "insufficient", "approximate": True,
                "approximate_reasons": ["no detector samples"], "visible_max": 0,
                "unique_estimate": 0, "rule": _rule(c)}

    counts = [s["people"] for s in samples]
    # the same track id must never appear twice in one frame (that would be a double count)
    duplicate_ids = sum(len(s["ids"]) - len(set(s["ids"])) for s in samples)

    t_start, t_end = samples[0]["t"], samples[-1]["t"]
    kept, brief = [], []
    for tr in tracks:
        n = len(tr.points)
        span = tr.points[-1][0] - tr.points[0][0] if n else 0.0
        (kept if n >= c["min_track_points"] and span >= c["min_track_span_s"] else brief).append(tr)

    entered = sum(1 for tr in kept if tr.points[0][0] - t_start > c["edge_margin_s"])
    left = sum(1 for tr in kept if t_end - tr.points[-1][0] > c["edge_margin_s"])

    person_dets = [d for s in samples for d in s["dets"] if d["label"] == "person"]
    low_share = (sum(1 for d in person_dets if d["score"] < c["low_score"]) / len(person_dets)
                 if person_dets else 0.0)
    total_tracks = len(kept) + len(brief)
    brief_share = len(brief) / total_tracks if total_tracks else 0.0

    reasons = []
    if max(counts) == 0:
        status = "no_people"
    else:
        status = "ok"
    if person_dets and low_share > c["max_low_score_share"]:
        reasons.append(f"{low_share:.0%} of person detections are below score {c['low_score']}")
    if total_tracks and brief_share > c["max_brief_share"]:
        reasons.append(f"{brief_share:.0%} of tracks are brief (likely re-detections or flicker)")
    if duplicate_ids:
        reasons.append("the tracker reused an id within one frame")
    approximate = bool(reasons) or status != "ok" or bool(tracks and not kept)
    if tracks and not kept and status == "ok":
        reasons.append("no track lasted long enough to count as a person")

    return {
        "status": status,
        "visible_max": int(max(counts)),
        "visible_median": float(median(counts)),
        "visible_samples": len(counts),
        "unique_estimate": len(kept),
        "brief_tracks_excluded": len(brief),
        "entered_after_start": entered,
        "left_before_end": left,
        "low_confidence_share": round(low_share, 3),
        "brief_track_share": round(brief_share, 3),
        "duplicate_ids_in_frame": int(duplicate_ids),
        "approximate": approximate,
        "approximate_reasons": reasons,
        "rule": _rule(c),
        "not_validated": "no labelled counts yet; accuracy not measured",
    }


def _rule(c: dict) -> str:
    return (f"tracks with at least {c['min_track_points']} detections lasting "
            f"{c['min_track_span_s']} s or more")
