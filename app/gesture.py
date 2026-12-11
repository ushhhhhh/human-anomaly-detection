"""EXPERIMENTAL: sustained upper-body movement observation (application layer only).

What it measures
----------------
For every detector sample (about 2 per second) and every detected person:
  * the frame difference |I_t - I_(t-0.1 s)| on a blurred grayscale frame
    (the same kind of frame differencing as the research motion feature,
    src/features/motion.py, but measured per person instead of on a 4x4 grid);
  * inside the person's UPPER-BODY REGION: the top part of the person box
    (head, shoulders, arms), widened sideways so hands held away from the body
    are included. Pixels that belong only to another person's box are excluded;
  * the fraction of "moving" pixels in that region and the same fraction for the
    background (everything outside all people) as a camera-shake / flicker check.

What it reports
---------------
A person shows SUSTAINED UPPER-BODY MOVEMENT when, for at least
`min_duration_s`, their upper-body region keeps moving clearly more than the
background while the person as a whole stays in place. Walking also moves the
arms, so two checks exclude it: the box must not travel faster than
`max_body_speed` body-heights/s, and the LOWER body (legs) must move clearly
less than the upper body - the second check catches people walking towards or
away from the camera, whose box hardly moves sideways.

The leg check is only possible when the lower body is GENUINELY VISIBLE: the
box must not touch the frame edge (person cut off), must have a full-body
shape (height >= `min_full_body_aspect` x width; seated or cropped people
fail), and its lower part must not be covered by another person or by
furniture / vehicles found by the detector. Otherwise the person is reported
as "Not measurable - lower body obstructed" instead of being guessed.

What it does NOT do
-------------------
* It does not locate hands (there is no pose model): "upper-body region" is a
  box heuristic. Typing, adjusting hair or talking with the hands all count.
* It does not interpret the movement. It never labels arguing, fighting,
  aggression or suspicious behaviour, and it never creates an alert.
* People who are too small, heavily overlapped by another person, or seen
  through a moving camera are reported as "not measurable" rather than guessed.
"""
from __future__ import annotations

import cv2
import numpy as np

STATUS_TEXT = {
    "ok": "measured",
    "not_measurable": "not measurable",
    "insufficient_evidence": "video too short",
    "disabled": "disabled",
}

DEFAULTS = {
    "enabled": True,
    "work_max_side": 480,          # frames are differenced at this size (longest side, px)
    "blur_kernel": 5,
    "pixel_threshold": 0.08,       # |diff| on a 0-1 scale: same value as the research motion feature
    "upper_fraction": 0.6,         # top 60 % of the person box = head, shoulders, arms
    "widen": 0.2,                  # widen the region by 20 % of the box width on each side (hands)
    "min_box_height_px": 48,       # person height in the working frame; smaller = not measurable
    "max_overlap": 0.5,            # region share covered only by other people -> not measurable
    "max_background_moving": 0.02, # background moving-pixel share above this = camera/lighting change
    "active_moving_fraction": 0.06,
    "min_background_ratio": 4.0,   # region must move this many times more than the background
    "max_body_speed": 0.35,        # body-heights per second; faster = walking, not counted
    "max_lower_to_upper": 0.5,     # legs moving more than this share of the upper body = walking
    "edge_margin": 0.01,           # box within this share of the frame size from an edge = cut off
    "min_full_body_aspect": 2.0,   # box height / width below this = not a full standing body
    "max_lower_occlusion": 0.25,   # lower body covered by people / furniture above this = obstructed
    "occluder_classes": ["chair", "couch", "bench", "dining table", "bed", "toilet", "laptop", "tv",
                         "car", "bus", "truck", "motorcycle", "bicycle", "potted plant", "refrigerator"],
    "min_duration_s": 2.0,
    "max_gap_s": 1.0,              # gaps up to this long inside an episode are bridged
    "min_active_samples": 3,
}


def settings(cfg: dict | None) -> dict:
    s = dict(DEFAULTS)
    s.update(cfg or {})
    return s


# ----------------------------------------------------------------------
# measurement (one detector sample)
# ----------------------------------------------------------------------
def prepare_gray(bgr: np.ndarray, max_side: int, blur: int) -> tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    img = bgr if scale == 1.0 else cv2.resize(bgr, (round(w * scale), round(h * scale)),
                                               interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur > 1:
        g = cv2.GaussianBlur(g, (blur, blur), 0)
    return g.astype(np.float32) / 255.0, scale


def upper_region(box, shape, upper_fraction: float, widen: float) -> tuple[int, int, int, int]:
    """Upper-body region (x1, y1, x2, y2) of a box already in working-frame pixels."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    H, W = shape
    rx1 = int(max(0, np.floor(x1 - widen * bw)))
    rx2 = int(min(W, np.ceil(x2 + widen * bw)))
    ry1 = int(max(0, np.floor(y1)))
    ry2 = int(min(H, np.ceil(y1 + upper_fraction * bh)))
    return rx1, ry1, max(rx1 + 1, rx2), max(ry1 + 1, ry2)


def _box_overlap(a, b) -> float:
    """Share of box a covered by box b."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def lower_body_visible(box, frame_hw, other_people, occluders, s: dict) -> tuple[bool, str | None]:
    """Is this person's lower body genuinely visible (all in ORIGINAL pixels)?
    Returns (visible, reason): reason is cut_off / partial_body / obstructed."""
    H, W = frame_hw
    x1, y1, x2, y2 = box
    mx, my = float(s["edge_margin"]) * W, float(s["edge_margin"]) * H
    if x1 <= mx or y1 <= my or x2 >= W - mx or y2 >= H - my:
        return False, "cut_off"
    if (y2 - y1) < float(s["min_full_body_aspect"]) * (x2 - x1):
        return False, "partial_body"
    lower = (x1, y1 + float(s["upper_fraction"]) * (y2 - y1), x2, y2)
    cover = sum(_box_overlap(lower, o) for o in list(other_people) + list(occluders))
    if cover > float(s["max_lower_occlusion"]):
        return False, "obstructed"
    return True, None


def measure_people(prev_gray: np.ndarray, cur_gray: np.ndarray, scale: float,
                   boxes: list[tuple[float, float, float, float]], s: dict,
                   frame_hw: tuple[int, int] | None = None, occluders=()) -> dict:
    """Per-person upper-body movement for one pair of frames.

    `boxes` (people) and `occluders` (furniture / vehicles) are in ORIGINAL
    frame pixels; `frame_hw` is the original frame size. Returns the background
    moving share and, per person, the moving share of the upper-body region
    (None + a reason when that person cannot be measured) and of the lower
    body (None + `lower_reason` when the lower body is not genuinely visible)."""
    if frame_hw is None:
        frame_hw = (round(prev_gray.shape[0] / scale), round(prev_gray.shape[1] / scale))
    moving = np.abs(cur_gray - prev_gray) > float(s["pixel_threshold"])
    H, W = moving.shape
    sb = [tuple(v * scale for v in b) for b in boxes]
    own = []
    for (x1, y1, x2, y2) in sb:
        m = np.zeros((H, W), bool)
        m[int(max(0, y1)):int(min(H, np.ceil(y2))), int(max(0, x1)):int(min(W, np.ceil(x2)))] = True
        own.append(m)
    regions = [upper_region(b, (H, W), s["upper_fraction"], s["widen"]) for b in sb]
    covered = np.zeros((H, W), bool)
    for (rx1, ry1, rx2, ry2) in regions:
        covered[ry1:ry2, rx1:rx2] = True
    bg = ~covered
    bg_moving = float(moving[bg].mean()) if bg.any() else 0.0
    people = []
    for k, (b, (rx1, ry1, rx2, ry2)) in enumerate(zip(sb, regions)):
        h = b[3] - b[1]
        rec = {"height_px": round(float(h), 1), "moving": None, "lower_moving": None, "reason": None,
               "lower_reason": None, "box": [round(float(v / scale), 1) for v in b]}
        if h < float(s["min_box_height_px"]):
            rec["reason"] = "too_small"
            people.append(rec)
            continue
        others = np.zeros((H, W), bool)
        for j, m in enumerate(own):
            if j != k:
                others |= m
        # pixels inside another person's box are ambiguous (their hands could be
        # there) and are never counted for this person
        valid = ~others[ry1:ry2, rx1:rx2]
        # own upper body (not widened): if most of it is shared, the person is not measurable
        ux1, uy1 = int(max(0, b[0])), int(max(0, b[1]))
        ux2, uy2 = int(min(W, np.ceil(b[2]))), int(min(H, np.ceil(b[1] + s["upper_fraction"] * h)))
        shared = others[uy1:uy2, ux1:ux2].mean() if uy2 > uy1 and ux2 > ux1 else 1.0
        if shared > float(s["max_overlap"]) or not valid.any():
            rec["reason"] = "overlapped"
            people.append(rec)
            continue
        rec["moving"] = round(float(moving[ry1:ry2, rx1:rx2][valid].mean()), 5)
        # lower body (legs): only when genuinely visible
        ok, why = lower_body_visible(boxes[k], frame_hw, [bb for j, bb in enumerate(boxes) if j != k],
                                     occluders, s)
        ly1, ly2 = uy2, int(min(H, np.ceil(b[3])))
        if ok and ly2 > ly1:
            lv = ~others[ly1:ly2, ux1:ux2]
            rec["lower_moving"] = round(float(moving[ly1:ly2, ux1:ux2][lv].mean()), 5) if lv.any() else None
        rec["lower_reason"] = None if rec["lower_moving"] is not None else (why or "obstructed")
        people.append(rec)
    return {"background_moving": round(bg_moving, 5), "people": people}


class GestureObserver:
    """Collects per-person measurements during the single video pass."""

    def __init__(self, cfg: dict | None = None):
        self.s = settings(cfg)
        self.samples: list[dict] = []

    @property
    def enabled(self) -> bool:
        return bool(self.s["enabled"])

    def add(self, t: float, prev_bgr: np.ndarray | None, bgr: np.ndarray, people, track_ids,
            objects=()) -> None:
        """people: person Detections; objects: other Detections (furniture and
        vehicles among them can hide a person's lower body)."""
        if not self.enabled or prev_bgr is None:
            return
        g0, scale = prepare_gray(prev_bgr, self.s["work_max_side"], self.s["blur_kernel"])
        g1, _ = prepare_gray(bgr, self.s["work_max_side"], self.s["blur_kernel"])
        occl = [o.box for o in objects if o.label in set(self.s["occluder_classes"])]
        m = measure_people(g0, g1, scale, [p.box for p in people], self.s, bgr.shape[:2], occl)
        for rec, tid in zip(m["people"], track_ids):
            rec["track_id"] = int(tid)
        self.samples.append({"t": round(float(t), 3), **m})

    def summarize(self, tracks, duration_s: float, min_duration_s: float) -> dict:
        return summarize(self.samples, tracks, duration_s, min_duration_s, self.s)


# ----------------------------------------------------------------------
# summary (pure function of the measurements -> easy to test)
# ----------------------------------------------------------------------
def body_speeds(tracks) -> dict[int, list[tuple[float, float]]]:
    """Per track: (t, body speed in heights/s) at each point, using the larger of
    the speeds to the previous and next point. Box-height change counts too, so
    walking towards the camera is not mistaken for standing still."""
    out = {}
    for tr in tracks:
        pts = tr.points
        steps = []
        for (t0, x0, y0, h0, _), (t1, x1, y1, h1, _) in zip(pts, pts[1:]):
            dt = t1 - t0
            if dt <= 0:
                steps.append(0.0)
                continue
            hm = (h0 + h1) / 2
            steps.append(max(np.hypot(x1 - x0, y1 - y0), abs(h1 - h0)) / hm / dt)
        out[tr.track_id] = [(p[0], max(steps[i - 1] if i > 0 else 0.0, steps[i] if i < len(steps) else 0.0))
                            for i, p in enumerate(pts)]
    return out


def _speed_at(speeds: list[tuple[float, float]], t: float) -> float | None:
    if not speeds:
        return None
    tt, v = min(speeds, key=lambda p: abs(p[0] - t))
    return v if abs(tt - t) < 1e-3 else None


def summarize(samples: list[dict], tracks, duration_s: float, min_video_s: float, s: dict) -> dict:
    base = {"experimental": True,
            "label": "Sustained upper-body movement (experimental)",
            "method": "Per-person frame differencing in the upper-body region of each detected person "
                      "(box heuristic, no pose model), compared with the background, while the person "
                      "stays roughly in place.",
            "not_interpreted": "Describes movement only. It does not identify arguing, fighting, "
                               "aggression or suspicious behaviour and never raises an alert.",
            "observations": [], "per_person": [], "summary": ""}
    if not s["enabled"]:
        return {**base, "status": "disabled", "summary": "Gesture observation is disabled in configs/app.yaml."}
    if duration_s < min_video_s:
        return {**base, "status": "insufficient_evidence",
                "summary": f"The video is shorter than {min_video_s:g} s."}
    speeds = body_speeds(tracks)
    per_track: dict[int, list[tuple[float, bool]]] = {}
    reasons = {"too_small": 0, "overlapped": 0, "lower_body_obstructed": 0, "moving_camera": 0, "walking": 0}
    unmeasured: dict[int, dict] = {}
    measured_people = set()
    n_people_obs = 0
    for smp in samples:
        cam_bad = smp["background_moving"] > float(s["max_background_moving"])
        for p in smp["people"]:
            n_people_obs += 1
            tid = p["track_id"]
            if p["moving"] is None:
                reasons[p["reason"]] += 1
                unmeasured.setdefault(tid, {}).setdefault(p["reason"], 0)
                unmeasured[tid][p["reason"]] += 1
                continue
            if cam_bad:
                reasons["moving_camera"] += 1
                continue
            if p.get("lower_moving") is None:
                reasons["lower_body_obstructed"] += 1
                key = "lower_body_obstructed:" + str(p.get("lower_reason") or "obstructed")
                unmeasured.setdefault(tid, {}).setdefault(key, 0)
                unmeasured[tid][key] += 1
                continue
            v = _speed_at(speeds.get(tid, []), smp["t"])
            legs = p["lower_moving"] > float(s["max_lower_to_upper"]) * max(p["moving"], 1e-6)
            if (v is not None and v > float(s["max_body_speed"])) or (legs and p["moving"] >= float(s["active_moving_fraction"])):
                reasons["walking"] += 1
                per_track.setdefault(tid, []).append((smp["t"], False))
                continue
            measured_people.add(tid)
            active = (p["moving"] >= float(s["active_moving_fraction"])
                      and p["moving"] >= float(s["min_background_ratio"]) * smp["background_moving"])
            per_track.setdefault(tid, []).append((smp["t"], active))
    episodes = []
    for tid, seq in per_track.items():
        episodes += _episodes(tid, sorted(seq), s)
    episodes.sort(key=lambda e: (e["start_s"], e["track_id"]))
    people = sorted({e["track_id"] for e in episodes})
    unmeasurable = {k: v for k, v in reasons.items() if v and k != "walking"}
    not_measurable = [{"track_id": tid, "reason": max(r, key=r.get).split(":")[0],
                       "detail": max(r, key=r.get).split(":")[-1],
                       "text": _person_reason(max(r, key=r.get))}
                      for tid, r in sorted(unmeasured.items()) if tid not in measured_people]
    if not measured_people:
        if unmeasurable:
            main = max(unmeasurable, key=unmeasurable.get)
            n = len(not_measurable)
            who = f" for {n} {'person' if n == 1 else 'people'}" if n else ""
            summary = f"Upper-body movement could not be measured reliably{who}: mainly {_REASON_TEXT[main]}."
        else:
            summary = "Upper-body movement could not be measured: no people were detected."
        return {**base, "status": "not_measurable", "reasons": reasons, "not_measurable_people": not_measurable,
                "summary": summary}
    if episodes:
        union = _union([(e["start_s"], e["end_s"]) for e in episodes])
        n = len(people)
        summary = (f"Sustained upper-body movement detected for {n} {'person' if n == 1 else 'people'} "
                   f"({_fmt_intervals(union)}).")
        observations = []
        for a, b in union:
            ids = sorted({e["track_id"] for e in episodes if _overlaps(e, a, b)})
            observations.append({
                "text": f"Sustained upper-body movement: {len(ids)} {'person' if len(ids) == 1 else 'people'}, "
                        f"{a:.1f}-{b:.1f} s ({b - a:.1f} s)",
                "start_s": a, "end_s": b, "duration_s": round(b - a, 2), "track_ids": ids})
    else:
        summary = (f"No sustained upper-body movement among {len(measured_people)} measurable "
                   f"{'person' if len(measured_people) == 1 else 'people'}.")
        observations = []
    return {**base, "status": "ok", "summary": summary, "observations": observations,
            "per_person": episodes, "people_measured": len(measured_people),
            "people_with_movement": len(people), "reasons": reasons,
            "not_measurable_people": not_measurable,
            "settings": {k: s[k] for k in ("active_moving_fraction", "min_background_ratio", "max_body_speed",
                                           "max_lower_to_upper", "min_duration_s", "upper_fraction", "widen")}}


_REASON_TEXT = {"too_small": "people too small in the frame", "overlapped": "people overlap each other",
                "lower_body_obstructed": "lower body obstructed, so walking cannot be ruled out",
                "moving_camera": "camera or lighting changes"}


_PERSON_REASON = {
    "too_small": "Not measurable – too small in the frame",
    "overlapped": "Not measurable – overlapped by another person",
    "lower_body_obstructed:cut_off": "Not measurable – lower body obstructed (cut off at the frame edge)",
    "lower_body_obstructed:partial_body": "Not measurable – lower body obstructed (only part of the body visible)",
    "lower_body_obstructed:obstructed": "Not measurable – lower body obstructed (by a person or object)",
}


def _person_reason(key: str) -> str:
    return _PERSON_REASON.get(key, "Not measurable")


def _episodes(tid: int, seq: list[tuple[float, bool]], s: dict) -> list[dict]:
    out, cur = [], None
    for t, active in seq + [(float("inf"), False)]:
        if active:
            if cur is not None and t - cur["last"] <= float(s["max_gap_s"]) + 1e-6:
                cur["last"] = t
                cur["n"] += 1
            else:
                if cur is not None:
                    out.append(cur)
                cur = {"start": t, "last": t, "n": 1}
        elif cur is not None and t - cur["last"] > float(s["max_gap_s"]) + 1e-6:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    eps = []
    for c in out:
        if c["last"] - c["start"] >= float(s["min_duration_s"]) - 1e-6 and c["n"] >= int(s["min_active_samples"]):
            n_all = sum(1 for t, _ in seq if c["start"] - 1e-6 <= t <= c["last"] + 1e-6)
            eps.append({"track_id": tid, "start_s": round(c["start"], 2), "end_s": round(c["last"], 2),
                        "duration_s": round(c["last"] - c["start"], 2),
                        "active_share": round(c["n"] / max(1, n_all), 2)})
    return eps


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(round(a, 2), round(b, 2)) for a, b in out]


def _overlaps(e: dict, a: float, b: float) -> bool:
    return e["start_s"] <= b and e["end_s"] >= a


def _fmt_intervals(iv) -> str:
    return ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in iv)
