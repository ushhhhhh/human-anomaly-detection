"""Inference: score every test video of a dataset with a trained model and
save frame-wise anomaly scores, predictions and detected events.

    python -m src.inference --dataset ucsd_ped2 --feature-set appearance
    python -m src.inference --dataset avenue --model-dataset ucsd_ped2   # cross-scene

Outputs (outputs/predictions/<model>_on_<dataset>/):
  frame_scores.csv  video, frame, raw_score, smoothed_score, prediction, label
  events.csv        detected events with start/end frame and peak score
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset_loader import get_adapter
from src.evaluation.event_detection import detect_events
from src.models.anomaly_scorer import VideoScores, calibrate_threshold, process, score_videos
from src.training.train import train_model
from src.utils import load_config, logger, output_dir, setup_logging


def save_predictions(results: list[VideoScores], out_dir: Path, cfg: dict, threshold: float,
                     smoothing: str | None = None) -> tuple[Path, Path]:
    post = cfg["postprocessing"]
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, events = [], []
    for r in results:
        sm = process(r.raw, post, smoothing)
        pred = (sm >= threshold).astype(int)
        labels = r.labels if r.labels is not None else np.full(r.n_frames, -1)
        frames.append(pd.DataFrame({"video": r.video_id, "frame": np.arange(r.n_frames),
                                    "raw_score": r.raw, "smoothed_score": sm,
                                    "prediction": pred, "label": labels}))
        for s, e in detect_events(sm, threshold, post["min_event_length"], post["merge_gap"]):
            events.append({"video": r.video_id, "start_frame": s, "end_frame": e,
                           "length": e - s + 1, "peak_score": float(sm[s:e + 1].max())})
    f1, f2 = out_dir / "frame_scores.csv", out_dir / "events.csv"
    pd.concat(frames).to_csv(f1, index=False, float_format="%.6f")
    pd.DataFrame(events, columns=["video", "start_frame", "end_frame", "length", "peak_score"]
                 ).to_csv(f2, index=False, float_format="%.6f")
    return f1, f2


def run_inference(cfg: dict, dataset: str, feature_set: str = "appearance",
                  model_dataset: str | None = None) -> Path:
    trained = train_model(cfg, model_dataset or dataset, feature_set)
    thr = calibrate_threshold(trained.val_scores, cfg["postprocessing"])
    results = score_videos(trained.model, get_adapter(dataset, cfg).test_videos(), cfg)
    out = output_dir(cfg, "predictions", f"{trained.dataset}_{feature_set}_on_{dataset}")
    f1, f2 = save_predictions(results, out, cfg, thr)
    logger.info("Threshold %.4f (calibrated on normal validation videos of %s)", thr, trained.dataset)
    logger.info("Saved %s and %s", f1, f2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", required=True, help="dataset whose TEST videos are scored")
    ap.add_argument("--model-dataset", default=None, help="dataset the model was trained on "
                    "(default: same as --dataset)")
    ap.add_argument("--feature-set", default="appearance",
                    choices=["appearance", "motion", "appearance_motion"])
    args = ap.parse_args(argv)
    setup_logging()
    run_inference(load_config(args.config), args.dataset, args.feature_set, args.model_dataset)


if __name__ == "__main__":
    main()
