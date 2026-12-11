"""Decision and alert engine.

Combines independent evidence over time WITHOUT mixing their scales:
  * anomaly      - within-video robust z-score of the research model (unitless)
  * fast motion  - tracked person speed in body-heights per second (a measurement)
  * objects      - COCO detector confidence for objects of concern (0-1)
Each event keeps these values in separate fields.

Outcome categories
  normal                  nothing unusual
  insufficient_evidence   input too short / no usable frames for a decision
  specific_activity       a supported, directly measured activity (fast movement)
                          on its own: informational, NOT an alert (running is
                          context-dependent and not a crime)
  unclassified_anomaly    the anomaly model finds the segment unusual for this
                          video, but no supported evidence says what it is -> review
  potentially_suspicious  two independent kinds of evidence agree in time
                          (anomaly + fast movement, anomaly + object of concern),
                          or an object of concern is seen repeatedly -> alert/review
Unsupported categories are reported as such and never produced.
"""
from __future__ import annotations

SUPPORTED = [
    {"capability": "People detection and counting", "status": "supported",
     "how": "COCO detector per frame; distinct people via tracking in videos"},
    {"capability": "Object detection (80 COCO classes)", "status": "supported",
     "how": "same detector; e.g. backpack, handbag, suitcase, bicycle, car, knife, baseball bat"},
    {"capability": "General unusual-activity detection (video)", "status": "supported",
     "how": "research model (ResNet-18 + motion, k-NN), calibrated within each video"},
    {"capability": "Fast movement / running (video)", "status": "supported",
     "how": "tracked speed in body-heights per second; context-dependent, informational"},
    {"capability": "Objects of concern (knife, scissors, baseball bat)", "status": "supported",
     "how": "COCO classes; context-dependent, flagged for review only"},
    {"capability": "Sustained upper-body movement (video)", "status": "experimental",
     "how": "per-person frame differencing in the upper-body box region; descriptive only, never an alert, "
            "not an interpretation (not arguing, fighting or aggression)"},
    {"capability": "Argument / verbal conflict", "status": "not supported",
     "how": "needs a trained action and audio model; gestures alone cannot tell an argument from a lively conversation"},
    {"capability": "Walking / standing / sitting classification", "status": "not supported",
     "how": "no pose or action model integrated and tested"},
    {"capability": "Fighting / physical altercation", "status": "not supported",
     "how": "needs a temporal action model trained on surveillance fights; may appear only as an unclassified anomaly"},
    {"capability": "Snatching / object taking", "status": "not supported",
     "how": "needs person-object interaction recognition over time"},
    {"capability": "Firearm detection / pointing a firearm", "status": "not supported",
     "how": "COCO has no firearm class; needs a dedicated, validated detector plus pose evidence"},
    {"capability": "Activity recognition from a single image", "status": "not supported",
     "how": "temporal activities cannot be established from one frame"},
]

LEVEL = {"potentially_suspicious": "alert", "unclassified_anomaly": "review",
         "specific_activity": "info", "insufficient_evidence": "info", "normal": "none"}
RANK = {"normal": 0, "insufficient_evidence": 1, "specific_activity": 2, "unclassified_anomaly": 3,
        "potentially_suspicious": 4}
LABEL = {"normal": "Normal activity", "insufficient_evidence": "Insufficient evidence",
         "specific_activity": "Supported activity", "unclassified_anomaly": "Unclassified anomaly",
         "potentially_suspicious": "Potentially suspicious"}


def _overlap(a: dict, b: dict, tol: float) -> bool:
    return a["start_s"] <= b["end_s"] + tol and b["start_s"] <= a["end_s"] + tol


def group_object_hits(hits: list[dict], gap_s: float = 2.0) -> list[dict]:
    """hits: [{t, label, score}] -> intervals per label."""
    out = []
    for label in sorted({h["label"] for h in hits}):
        hs = sorted((h for h in hits if h["label"] == label), key=lambda h: h["t"])
        cur = None
        for h in hs:
            if cur and h["t"] - cur["end_s"] <= gap_s:
                cur["end_s"], cur["n"] = h["t"], cur["n"] + 1
                cur["max_score"] = max(cur["max_score"], h["score"])
            else:
                cur = {"label": label, "start_s": h["t"], "end_s": h["t"], "n": 1, "max_score": h["score"]}
                out.append(cur)
    return out


def decide_video(duration_s: float, min_duration_s: float, anomaly_events: list[dict],
                 fast_episodes: list[dict], object_intervals: list[dict], min_object_hits: int,
                 people_max: int, tol_s: float = 1.0) -> dict:
    events = []
    obj_ok = [o for o in object_intervals if o["n"] >= min_object_hits]
    used_fast, used_obj = set(), set()

    for a in anomaly_events:
        ev = {"start_s": a["start_s"], "end_s": a["end_s"], "anomaly_peak_z": a["peak_z"],
              "peak_time_s": a["peak_time_s"], "evidence": [
                  f"anomaly model: segment is unusual for this video (peak robust z = {a['peak_z']:.1f})"]}
        fast = [i for i, f in enumerate(fast_episodes) if _overlap(a, f, tol_s)]
        objs = [i for i, o in enumerate(obj_ok) if _overlap(a, o, tol_s)]
        for i in fast:
            f = fast_episodes[i]
            ev["evidence"].append(f"person #{f['track_id']} moving fast "
                                  f"({f['peak_speed']:.1f} body-heights/s, {f['start_s']:.1f}-{f['end_s']:.1f} s)")
            ev["speed_peak"] = max(ev.get("speed_peak", 0), f["peak_speed"])
            ev["start_s"], ev["end_s"] = min(ev["start_s"], f["start_s"]), max(ev["end_s"], f["end_s"])
        for i in objs:
            o = obj_ok[i]
            ev["evidence"].append(f"{o['label']} detected {o['n']} times (max confidence {o['max_score']:.2f})")
            ev["detector_confidence"] = max(ev.get("detector_confidence", 0), o["max_score"])
        used_fast.update(fast)
        used_obj.update(objs)
        if fast or objs:
            ev["category"] = "potentially_suspicious"
            ev["title"] = "Unusual segment with " + (" and ".join(
                (["fast movement"] if fast else []) + (["object of concern"] if objs else [])))
        else:
            ev["category"] = "unclassified_anomaly"
            ev["title"] = "Unusual segment (type not recognised)"
        events.append(ev)

    for i, o in enumerate(obj_ok):
        if i in used_obj:
            continue
        events.append({"start_s": o["start_s"], "end_s": o["end_s"], "peak_time_s": o["start_s"],
                       "category": "potentially_suspicious", "detector_confidence": o["max_score"],
                       "title": f"Object of concern: {o['label']}",
                       "evidence": [f"{o['label']} detected {o['n']} times (max confidence {o['max_score']:.2f}); "
                                    f"context-dependent, needs human review"]})
        events[-1]["level_override"] = "review"
    for i, f in enumerate(fast_episodes):
        if i in used_fast:
            continue
        events.append({"start_s": f["start_s"], "end_s": f["end_s"], "peak_time_s": f["start_s"],
                       "category": "specific_activity", "speed_peak": f["peak_speed"],
                       "title": "Fast movement (e.g. running)",
                       "evidence": [f"person #{f['track_id']} moving at up to {f['peak_speed']:.1f} body-heights/s; "
                                    f"not unusual for this video according to the anomaly model"]})

    for ev in events:
        ev["level"] = ev.pop("level_override", LEVEL[ev["category"]])
        ev["label"] = LABEL[ev["category"]]
    events.sort(key=lambda e: e["start_s"])

    notes = []
    if duration_s < min_duration_s:
        notes.append(f"Video shorter than {min_duration_s:.0f} s: too little context for the anomaly model.")
    if people_max == 0:
        notes.append("No people detected.")
    if events:
        overall = max(events, key=lambda e: RANK[e["category"]])["category"]
    elif duration_s < min_duration_s:
        overall = "insufficient_evidence"
    else:
        overall = "normal"
    return {"status": overall, "status_label": LABEL[overall], "events": events, "notes": notes,
            "alerts": [e for e in events if e["level"] in ("alert", "review")]}


def decide_image(people: int, concern: list[dict]) -> dict:
    if concern:
        status = "potentially_suspicious"
        reason = ("Object of concern detected (" + ", ".join(f"{c['label']} {c['score']:.2f}" for c in concern)
                  + "). Context-dependent: review the image.")
    else:
        status = "normal"
        reason = ("No objects of concern detected. Temporal activities (fighting, snatching, running) "
                  "cannot be established from a single image.")
    return {"status": status, "status_label": LABEL[status], "reason": reason,
            "level": "review" if concern else "none"}
