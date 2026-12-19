"""EXPERIMENTAL activity recognition with pretrained torchvision S3D (Kinetics-400).

Independent of the anomaly model and the decision engine: its output is shown
separately and never creates an alert by itself.

Only two app categories are recognised, through an explicit mapping onto
Kinetics-400 classes that describe the same activity:
    running  <- "jogging", "running on treadmill"
    boxing   <- "punching bag", "punching person (boxing)"
Everything else the model knows is reported only under its own Kinetics name.
Walking, standing, sitting, falling and fighting are NOT recognised by this
model (Kinetics-400 has no such classes) and are never produced.

Classes deliberately NOT mapped to any app category (see DELIBERATELY_UNMAPPED):
wrestling, sword fighting, arm wrestling, slapping and similar. They describe
sport or contact activity, not violence, and must not be read as aggression.

Weights are loaded only from the local torch cache. This module never downloads
anything: if the file is missing or fails its checksum, WeightsUnavailable is raised.

Preprocessing follows the official torchvision transform for this weight set:
resize to 256x256, centre-crop 224, Kinetics mean/std. Each window is 16 frames
spread over `window_s` seconds, one window every `stride_s` seconds.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import cv2
import numpy as np

WEIGHTS_FILE = "s3d-d76dad2f.pth"
WEIGHTS_SHA256_PREFIX = "d76dad2f"          # torchvision's published checksum prefix
N_FRAMES = 16
RESIZE, CROP = 256, 224
MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)
STD = np.array([0.22803, 0.22145, 0.216989], np.float32)

MAPPED = {
    "running": ["jogging", "running on treadmill"],
    "boxing": ["punching bag", "punching person (boxing)"],
}
LABEL_TEXT = {"running": "Running", "boxing": "Boxing / punching"}
NOT_RECOGNISED_BY_THIS_MODEL = ["walking", "standing", "sitting", "falling", "fighting"]
DELIBERATELY_UNMAPPED = {
    "wrestling": "contact sport / grappling, not violence",
    "arm wrestling": "sport contest, not violence",
    "sword fighting": "staged or sport combat, not real violence",
    "slapping": "contact action with no context; not mapped to aggression",
}


class WeightsUnavailable(RuntimeError):
    pass


def weights_path() -> Path:
    import torch
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_FILE


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_LOCK = threading.Lock()
_MODEL: dict = {}


def kinetics_classes() -> list[str]:
    from torchvision.models.video import S3D_Weights
    return list(S3D_Weights.KINETICS400_V1.meta["categories"])


def load_model():
    """Cached, lazily loaded S3D. Never downloads."""
    with _LOCK:
        if "model" not in _MODEL:
            p = weights_path()
            if not p.exists():
                raise WeightsUnavailable(f"S3D weights not found in the local cache ({WEIGHTS_FILE}). "
                                         "They are downloaded only with approval.")
            digest = _sha256_prefix(p)
            if not digest.startswith(WEIGHTS_SHA256_PREFIX):
                raise WeightsUnavailable("S3D weights failed the checksum; refusing to use them.")
            import torch
            from torchvision.models.video import s3d
            model = s3d(weights=None)
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            _MODEL["model"] = model.eval()
            _MODEL["torch"] = torch
            _MODEL["classes"] = kinetics_classes()
            _MODEL["index"] = {n: i for i, n in enumerate(_MODEL["classes"])}
        return _MODEL


def check_mapping() -> None:
    """Every mapped name must be a real Kinetics-400 class (raises otherwise)."""
    classes = set(kinetics_classes())
    for label, names in MAPPED.items():
        for n in names:
            if n not in classes:
                raise ValueError(f"'{n}' is not a Kinetics-400 class (mapping for {label})")


def app_label_for(kinetics_name: str) -> str | None:
    for label, names in MAPPED.items():
        if kinetics_name in names:
            return label
    return None


# ----------------------------------------------------------------- windows
def plan_windows(n_frames: int, fps: float, window_s: float, stride_s: float) -> list[dict]:
    """Windows of N_FRAMES frame indices spread over window_s, starting every stride_s.
    Only windows that fit inside the video are kept."""
    if n_frames <= 0 or fps <= 0:
        return []
    span = int(round(window_s * fps))
    stride = max(1, int(round(stride_s * fps)))
    out, start = [], 0
    while start + span < n_frames:          # the window must end inside the video
        idx = [start + round(k * span / (N_FRAMES - 1)) for k in range(N_FRAMES)]
        out.append({"start_s": round(start / fps, 2), "end_s": round((start + span) / fps, 2), "idx": idx})
        start += stride
    return out


# ----------------------------------------------------------------- prediction
def _prepare(frames_rgb: list[np.ndarray]) -> np.ndarray:
    """(T, 224, 224, 3) float32 normalised clip, official transform."""
    clip = []
    for fr in frames_rgb:
        fr = cv2.resize(fr, (RESIZE, RESIZE), interpolation=cv2.INTER_LINEAR)
        y = x = (RESIZE - CROP) // 2
        clip.append(fr[y:y + CROP, x:x + CROP])
    arr = np.stack(clip).astype(np.float32) / 255.0
    return (arr - MEAN) / STD


def window_result(probs: np.ndarray, classes: list[str], w: dict, min_conf: float) -> dict:
    order = np.argsort(-probs)
    top = [{"class": classes[i], "prob": round(float(probs[i]), 3)} for i in order[:3]]
    top1 = classes[int(order[0])]
    p1 = float(probs[int(order[0])])
    label = app_label_for(top1) if p1 >= min_conf else None
    return {"start_s": w["start_s"], "end_s": w["end_s"], "label": label,
            "label_text": LABEL_TEXT.get(label), "confidence": round(p1, 3) if label else None,
            "top_kinetics": top, "top1_prob": round(p1, 3)}


def predict_probs(model_bundle: dict, clip: np.ndarray) -> np.ndarray:
    torch = model_bundle["torch"]
    x = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0)       # (1, 3, T, H, W)
    with torch.inference_mode():
        logits = model_bundle["model"](x)[0]
        return torch.softmax(logits, dim=0).numpy()


def analyse_activity(video_path: Path, fps: float, n_frames: int, cfg: dict,
                     bundle: dict | None = None, progress=None) -> dict:
    """One sequential read of the video; each window is classified as soon as its frames arrive."""
    import time
    t0 = time.time()
    bundle = bundle or load_model()
    check_mapping()
    max_s = float(cfg.get("max_seconds", 120))
    n_use = min(n_frames, int(round(max_s * fps))) if fps > 0 else n_frames
    truncated = n_frames > n_use
    wins = plan_windows(n_use, fps, float(cfg["window_s"]), float(cfg["stride_s"]))
    if not wins:
        return {"status": "insufficient_evidence", "windows": [], "segments": [],
                "summary": "The video is too short for activity windows."}
    need = {i for w in wins for i in w["idx"]}
    cap = cv2.VideoCapture(str(video_path))
    frames: dict[int, np.ndarray] = {}
    results, wi, i = [], 0, 0
    classes = bundle["classes"]
    while wi < len(wins):
        ok, fr = cap.read()
        if not ok:
            break
        if i in need:
            frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        while wi < len(wins) and all(j in frames for j in wins[wi]["idx"]):
            w = wins[wi]
            clip = _prepare([frames[j] for j in w["idx"]])
            probs = predict_probs(bundle, clip)
            results.append(window_result(probs, classes, w, float(cfg["min_confidence"])))
            wi += 1
            keep = wins[wi]["idx"][0] if wi < len(wins) else i + 1
            for j in [k for k in frames if k < keep]:
                del frames[j]
            if progress:
                progress(wi / len(wins))
        i += 1
    cap.release()
    per_window = (time.time() - t0) / max(1, len(results))
    out = summarize(results, cfg)
    note = (f"Only the first {max_s:g} s of this {n_frames / fps:.0f} s video were analysed for activity."
            if truncated and fps > 0 else None)
    out.update(windows=results, n_windows=len(results), n_planned=len(wins), truncated=truncated,
               analysed_s=round(n_use / fps, 2) if fps > 0 else 0.0, truncation_note=note,
               window_s=float(cfg["window_s"]), stride_s=float(cfg["stride_s"]),
               seconds_total=round(time.time() - t0, 1), seconds_per_window=round(per_window, 2),
               model="torchvision S3D, Kinetics-400 (pretrained, not fine-tuned)", device="CPU",
               not_recognised_by_model=NOT_RECOGNISED_BY_THIS_MODEL)
    return out


def activity_info(cfg: dict) -> dict:
    """Model and settings for the Models & limits page. Does not load the model."""
    return {"name": "torchvision S3D, Kinetics-400 (pretrained, frozen - not fine-tuned)",
            "weights_file": WEIGHTS_FILE, "weights_cached": weights_path().exists(),
            "supported": "; ".join(f"{LABEL_TEXT[k]} = Kinetics '{', '.join(v)}'" for k, v in MAPPED.items()),
            "not_recognised_by_model": ", ".join(NOT_RECOGNISED_BY_THIS_MODEL),
            "window_s": cfg.get("window_s"), "stride_s": cfg.get("stride_s"),
            "min_confidence": cfg.get("min_confidence"), "min_share": cfg.get("min_share"),
            "max_seconds": cfg.get("max_seconds", 120),
            "evaluation": "Not evaluated on labelled activity clips yet. On the one sparring video tested, "
                          "boxing was not recognised (average top confidence 0.41).",
            "device": "CPU (about 2-3 s per 3-second window on the development laptop)"}


# ----------------------------------------------------------------- summary
def summarize(windows: list[dict], cfg: dict) -> dict:
    n = len(windows)
    if n == 0:
        return {"status": "insufficient_evidence", "segments": [], "summary": "No activity windows were classified."}
    labelled = [w for w in windows if w["label"]]
    counts = {}
    for w in labelled:
        counts[w["label"]] = counts.get(w["label"], 0) + 1
    if counts:
        best = max(counts, key=counts.get)
        share = counts[best] / n
        if share >= float(cfg["min_share"]):
            confs = [w["confidence"] for w in windows if w["label"] == best]
            return {"status": "recognised", "label": best, "label_text": LABEL_TEXT[best],
                    "share": round(share, 3), "confidence": round(float(np.mean(confs)), 3),
                    "segments": _segments(windows, best),
                    "summary": f"{LABEL_TEXT[best]} recognised in {share:.0%} of windows "
                               f"(mean confidence {np.mean(confs):.2f})."}
    mean_top1 = float(np.mean([w["top1_prob"] for w in windows]))
    if not labelled and mean_top1 < float(cfg["min_confidence"]):
        return {"status": "insufficient_confidence", "segments": [],
                "summary": f"Insufficient confidence: the top prediction averages {mean_top1:.2f} "
                           f"(needs {cfg['min_confidence']}). Activity not recognised."}
    return {"status": "not_recognised", "segments": [],
            "summary": "Activity not recognised: no supported activity (running, boxing) in at least "
                       f"{float(cfg['min_share']):.0%} of windows."}


def _segments(windows: list[dict], label: str) -> list[dict]:
    segs = []
    for w in windows:
        if w["label"] != label:
            continue
        if segs and w["start_s"] <= segs[-1]["end_s"] + 1e-6:
            segs[-1]["end_s"] = w["end_s"]
            segs[-1]["windows"] += 1
        else:
            segs.append({"label": label, "label_text": LABEL_TEXT[label], "start_s": w["start_s"],
                         "end_s": w["end_s"], "windows": 1})
    return segs


# ----------------------------------------------------------------- combined reading (no alerts)
def combined_reading(activity: dict | None, anomaly_status: str, anomaly_events: list[dict]) -> dict:
    """Plain-language reading of the two independent results. It never creates an alert and
    is never used by the decision engine. Running and boxing are never called suspicious."""
    act = (activity or {}).get("label") if (activity or {}).get("status") == "recognised" else None
    act_text = LABEL_TEXT.get(act) if act else None
    if anomaly_status != "ok":
        an = "The anomaly model could not assess this video."
        level = "info"
    elif anomaly_events:
        spans = ", ".join(f"{e['start_s']:.1f}-{e['end_s']:.1f} s" for e in anomaly_events)
        an = f"Anomaly detected at {spans}."
        level = "review"
    else:
        an = "No anomaly detected."
        level = "none"
    if act and level == "review":
        text = f"{act_text} recognised; {an[0].lower() + an[1:]} Flagged for review. The activity alone is not suspicious."
    elif act:
        text = f"{act_text} recognised. {an}"
    elif level == "review":
        text = f"Activity not recognised by the activity model. {an} Potential anomaly: review."
        level = "review"
    else:
        text = f"Activity not recognised by the activity model. {an}"
    return {"text": text, "level": level, "activity": act, "anomaly_detected": bool(anomaly_events),
            "note": "Activity and anomaly are independent. Neither result creates an alert on its own."}
