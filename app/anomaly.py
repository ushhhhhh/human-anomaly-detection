"""General anomaly scoring with the EXISTING research model (Objectives 1-3).

Re-used unchanged from src/:
  * FramePreprocessor + ResNet-18 (ImageNet) appearance features
  * MotionExtractor (frame differencing, 4x4 grid + 4 global statistics)
  * NormalityModel checkpoint fitted on UCSD Ped2 normal training videos
    (StandardScaler -> PCA(64) -> k-NN distance to 2,100 normal frames)
  * smooth_scores / detect_events from the evaluation code

What is new here is only the CALIBRATION. Objective 3 measured that the
UCSD Ped2 threshold flags 100% of frames in an unseen scene (Avenue), because
every frame of a new scene is far from the Ped2 memory bank. An uploaded video
is always an unseen scene, so the app does not use an absolute threshold.
Instead each frame's smoothed k-NN distance is compared with the rest of the
SAME video (robust z-score = (s - median) / (1.4826 * MAD)). A frame is
"unusual" when it stands out from its own video. Consequences:
  * no labels are needed and nothing is fitted on the upload;
  * it assumes most of the video is normal: an anomaly that fills the whole
    video cannot be found this way;
  * it does not say WHAT is unusual - that is the decision engine's job.
"""
from __future__ import annotations

import threading

import numpy as np

from src.evaluation.event_detection import detect_events
from src.models.anomaly_scorer import smooth_scores
from src.utils import load_config, resolve_path

_LOCK = threading.Lock()
_STATE: dict = {}


def _components(checkpoint: str):
    with _LOCK:
        if checkpoint not in _STATE:
            from src.data.preprocessing import FramePreprocessor
            from src.features.appearance import get_appearance_extractor
            from src.features.motion import MotionExtractor
            from src.models.baseline import NormalityModel
            rcfg = load_config("configs/config.yaml")
            model, extra = NormalityModel.load(resolve_path(checkpoint))
            val = np.concatenate([np.asarray(s, dtype=np.float64) for s in extra["val_scores"]])
            _STATE[checkpoint] = {
                "model": model, "extra": extra, "pre": FramePreprocessor.from_config(rcfg),
                "cnn": get_appearance_extractor(rcfg), "mot": MotionExtractor.from_config(rcfg),
                "ped2_val_median": float(np.median(val)),
            }
    return _STATE[checkpoint]


class AnomalyScorer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.c = _components(cfg["checkpoint"])

    @property
    def model(self):
        return self.c["model"]

    def info(self) -> dict:
        e = self.c["extra"]
        return {"name": f"ResNet-18 + frame-difference motion -> PCA -> k-NN ({self.model.feature_set})",
                "trained_on": f"UCSD Ped2 normal training clips ({len(e['fit_videos'])} clips, "
                              f"{e['n_train_frames']} frames); no anomaly labels",
                "checkpoint": str(self.cfg["checkpoint"]).replace("\\", "/"),
                "calibration": f"within-video robust z-score, unusual if z >= {self.cfg['z_threshold']}",
                "evidence": "Objective 3: absolute Ped2 thresholds do not transfer to new scenes",
                "limitations": "assumes most of the video is normal; says that something is unusual, not what"}

    def frame_features(self, bgr: np.ndarray, prev_bgr: np.ndarray | None) -> dict:
        """Appearance (CHW input, extracted later in batches) + motion vector."""
        mot = self.c["mot"]
        cur = mot.prepare(bgr)
        m = mot(mot.prepare(prev_bgr), cur) if prev_bgr is not None else np.zeros(mot.dim, np.float32)
        return {"chw": self.c["pre"](bgr), "motion": m}

    def score_batch(self, chws: list[np.ndarray], motions: list[np.ndarray]) -> np.ndarray:
        app = self.c["cnn"](np.stack(chws))
        feats = {"appearance": app, "motion": np.stack(motions).astype(np.float32)}
        return self.model.score(feats)

    def single_image_distance(self, bgr: np.ndarray) -> dict:
        """Reference only: how far an image is from UCSD Ped2 normality (appearance
        block; a single image has no motion and no scene reference)."""
        f = self.frame_features(bgr, None)
        raw = float(self.score_batch([f["chw"]], [f["motion"]])[0])
        return {"raw_distance": round(raw, 3),
                "ratio_to_ped2_normal": round(raw / self.c["ped2_val_median"], 2)}

    def calibrate(self, times: np.ndarray, raw: np.ndarray, fps_sampled: float) -> dict:
        """Within-video calibration -> z-scores and unusual segments (seconds)."""
        a = self.cfg
        win = max(1, int(round(a["smoothing_s"] * fps_sampled)))
        sm = smooth_scores(raw, "gaussian", win)
        med = float(np.median(sm))
        mad = float(np.median(np.abs(sm - med))) * 1.4826
        mad = mad if mad > 1e-9 else float(np.std(sm)) or 1e-9
        z = (sm - med) / mad
        min_len = max(1, int(round(a["min_event_s"] * fps_sampled)))
        gap = max(1, int(round(a["merge_gap_s"] * fps_sampled)))
        segs = detect_events(z, float(a["z_threshold"]), min_len, gap)
        events = [{"start_s": round(float(times[s]), 2), "end_s": round(float(times[e]), 2),
                   "peak_z": round(float(z[s:e + 1].max()), 2),
                   "peak_time_s": round(float(times[s + int(np.argmax(z[s:e + 1]))]), 2),
                   "peak_raw": round(float(sm[s:e + 1].max()), 3)} for s, e in segs]
        return {"smoothed": sm, "z": z, "median": med, "mad": mad, "events": events,
                "ratio_to_ped2_normal": round(med / self.c["ped2_val_median"], 2)}
