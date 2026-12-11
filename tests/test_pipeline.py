"""End-to-end test on a tiny folder-format dataset (offline: random CNN weights).
Checks that training, caching, scoring, evaluation and all three experiment
scripts run and write their CSVs/figures - it does not check accuracy."""
import numpy as np
import pandas as pd

from src.data.dataset_loader import get_adapter
from src.features.extract import extract_video_features
from src.models.anomaly_scorer import score_videos
from src.training.train import train_model
from tests.conftest import moving_square_clip, write_frames


def _make_scene(root, seed, n_train=3, n_test=2, n=24):
    for v in range(n_train):
        write_frames(root / "train" / f"{v:02d}", moving_square_clip(n, speed=1, seed=seed + v))
    (root / "test_labels").mkdir(parents=True, exist_ok=True)
    for v in range(n_test):
        clip = moving_square_clip(n, speed=1, seed=seed + 100 + v)
        fast = moving_square_clip(n, speed=7, seed=seed + 200 + v)
        lab = np.zeros(n, np.int8)
        if v == 1:
            clip[8:16] = fast[8:16]; lab[8:16] = 1
        write_frames(root / "test" / f"{v:02d}", clip)
        np.save(root / "test_labels" / f"{v:02d}.npy", lab)


def _cfg_with_scenes(cfg, tmp_path):
    for k, seed in (("synthetic_a", 0), ("synthetic_b", 50)):
        root = tmp_path / k
        _make_scene(root, seed)
        cfg["datasets"][k]["root"] = str(root)
    cfg["postprocessing"].update(smoothing_window=3, min_event_length=1, merge_gap=1)
    for o in ("objective_1", "objective_2"):
        cfg[o]["dataset"] = "synthetic_a"
    cfg["objective_3"].update(source="synthetic_a", target="synthetic_b", target_val_videos=1,
                              calibration_percentiles=[95, 99])
    return cfg


def test_features_cached_and_motion_extracted(cfg, tmp_path):
    cfg = _cfg_with_scenes(cfg, tmp_path)
    rec = get_adapter("synthetic_a", cfg).test_videos()[1]
    f = extract_video_features(rec, cfg)
    assert f["appearance"].shape == (24, 512) and f["motion"].shape == (24, 20)
    assert f["n_frames"] == 24 and (f["motion"][:, 16] > 0).all()      # motion really extracted
    f2 = extract_video_features(rec, cfg)                                # from cache
    assert np.array_equal(f["motion"], f2["motion"])


def test_frame_stride_keeps_full_length_scores(cfg, tmp_path):
    cfg = _cfg_with_scenes(cfg, tmp_path)
    cfg["datasets"]["synthetic_a"]["frame_stride"] = 4
    t = train_model(cfg, "synthetic_a", "appearance")
    res = score_videos(t.model, get_adapter("synthetic_a", cfg).test_videos(), cfg)
    assert all(len(r.raw) == 24 and len(r.labels) == 24 for r in res)


def test_checkpoint_reused_and_invalidated(cfg, tmp_path):
    cfg = _cfg_with_scenes(cfg, tmp_path)
    a = train_model(cfg, "synthetic_a", "appearance_motion")
    b = train_model(cfg, "synthetic_a", "appearance_motion")
    assert np.array_equal(a.model.memory, b.model.memory)
    assert not set(a.fit_videos) & set(a.val_videos)                     # no leakage
    cfg["model"]["knn_k"] = 2
    c = train_model(cfg, "synthetic_a", "appearance_motion")             # config changed
    assert c.model.k == 2


def test_all_three_objectives_run(cfg, tmp_path):
    import importlib
    cfg = _cfg_with_scenes(cfg, tmp_path)
    out = tmp_path / "out"
    for n in (1, 2, 3):
        importlib.import_module(f"experiments.objective_{n}.run_objective_{n}").run(cfg)
    df1 = pd.read_csv(out / "metrics" / "objective_1" / "frame_vs_event_metrics.csv")
    assert {"frame_auc", "event_precision", "event_recall", "event_f1"} <= set(df1.columns)
    df2 = pd.read_csv(out / "metrics" / "objective_2" / "feature_comparison.csv")
    assert len(df2) == 3
    df3 = pd.read_csv(out / "metrics" / "objective_3" / "cross_scene_results.csv")
    assert list(df3.setting) == ["original scene", "unseen scene - before",
                                 "unseen scene - after threshold tuning"]
    assert {"frame_fpr", "false_alarms"} <= set(df3.columns)
    for n in (1, 2, 3):
        st = (out / "metrics" / f"objective_{n}" / "STATUS.json").read_text()
        assert '"completed"' in st
        assert list((out / "graphs" / f"objective_{n}").glob("*.png"))


def test_missing_dataset_marks_objective_pending(cfg, tmp_path):
    import json
    from experiments.objective_1 import run_objective_1
    cfg["objective_1"]["dataset"] = "ucsd_ped2"
    cfg["datasets"]["ucsd_ped2"]["root"] = str(tmp_path / "absent")
    assert run_objective_1.run(cfg) is None
    st = json.loads((tmp_path / "out" / "metrics" / "objective_1" / "STATUS.json").read_text())
    assert st["status"] == "pending"
