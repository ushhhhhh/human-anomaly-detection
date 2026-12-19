"""Runs the whole fight pipeline on synthetic videos (no dataset, no download)."""
from pathlib import Path

from experiments.fight_colab.smoke_test import run_smoke


def test_end_to_end_smoke_on_synthetic_clips(tmp_path: Path):
    s = run_smoke(tmp_path, device="cpu", weights="random", epochs_first=2, epochs_resume=4, log=lambda *_: None)
    assert s["history_epochs"] == [1, 2, 3, 4]          # resume continued from the checkpoint
    assert {"fight_head.pt", "metrics.json", "per_video_predictions.csv", "report.md"} <= set(s["export_files"])
    assert s["test_metrics"]["n"] > 0
