"""Training the baseline normality model on ONE dataset.

    python -m src.training.train --dataset ucsd_ped2 --feature-set appearance

Steps
  1. take the dataset's training videos (all normal by protocol)
  2. hold out whole videos as a NORMAL validation set (model.val_fraction)
  3. extract features for the remaining videos and fit the NormalityModel
  4. score the validation videos (used later only for threshold calibration)
  5. save a checkpoint to outputs/checkpoints/<dataset>_<feature_set>.pkl
A checkpoint is re-used when every setting it depends on is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.dataset_loader import VideoRecord, get_adapter, split_train_val
from src.features.extract import extract_video_features
from src.models.anomaly_scorer import score_videos
from src.models.baseline import NormalityModel
from src.utils import load_config, logger, output_dir, set_seed, setup_logging


@dataclass
class TrainedModel:
    model: NormalityModel
    dataset: str
    feature_set: str
    fit_videos: list[str]
    val_videos: list[str]
    val_scores: list[np.ndarray]   # raw per-frame scores of normal validation videos
    checkpoint: Path


def _fingerprint(cfg: dict, dataset: str, feature_set: str) -> str:
    payload = {"ds": cfg["datasets"][dataset], "model": cfg["model"], "pre": cfg["preprocessing"],
               "app": cfg["appearance"], "mot": cfg["motion"], "fs": feature_set,
               "seed": cfg["project"]["seed"]}
    return hashlib.md5(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def train_model(cfg: dict, dataset: str, feature_set: str, force: bool = False) -> TrainedModel:
    set_seed(cfg["project"]["seed"])
    ckpt = output_dir(cfg, "checkpoints") / f"{dataset}_{feature_set}.pkl"
    fp = _fingerprint(cfg, dataset, feature_set)
    if ckpt.exists() and not force:
        model, extra = NormalityModel.load(ckpt)
        if extra.get("fingerprint") == fp:
            logger.info("Loaded checkpoint %s", ckpt)
            return TrainedModel(model, dataset, feature_set, extra["fit_videos"], extra["val_videos"],
                                [np.asarray(s) for s in extra["val_scores"]], ckpt)
        logger.info("Checkpoint %s is stale (config changed) - retraining", ckpt.name)

    adapter = get_adapter(dataset, cfg)
    train_videos: list[VideoRecord] = adapter.train_videos()
    fit, val = split_train_val(train_videos, cfg["model"]["val_fraction"], cfg["project"]["seed"])
    logger.info("Training %s/%s: %d fit videos, %d normal validation videos",
                dataset, feature_set, len(fit), len(val))
    t0 = time.time()
    feats = [extract_video_features(r, cfg) for r in fit]
    model = NormalityModel.from_config(cfg, feature_set).fit(feats)
    val_scores = [v.raw for v in score_videos(model, val, cfg)]
    extra = {"fingerprint": fp, "dataset": dataset, "feature_set": feature_set,
             "fit_videos": [r.video_id for r in fit], "val_videos": [r.video_id for r in val],
             "val_scores": [s.tolist() for s in val_scores], "train_seconds": time.time() - t0,
             "memory_size": len(model.memory), "n_train_frames": model.n_train_frames}
    model.save(ckpt, extra)
    logger.info("Saved checkpoint %s (memory bank %d frames, %.1fs)", ckpt, len(model.memory),
                time.time() - t0)
    return TrainedModel(model, dataset, feature_set, extra["fit_videos"], extra["val_videos"],
                        val_scores, ckpt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--feature-set", default="appearance",
                    choices=["appearance", "motion", "appearance_motion"])
    ap.add_argument("--force", action="store_true", help="retrain even if a checkpoint exists")
    args = ap.parse_args(argv)
    setup_logging()
    train_model(load_config(args.config), args.dataset, args.feature_set, args.force)


if __name__ == "__main__":
    main()
