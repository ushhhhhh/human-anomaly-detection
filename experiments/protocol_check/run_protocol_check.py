"""Reproducibility check of the UCSD Ped2 evaluation protocol (no training, no checkpoint writes).

Loads the SAVED Ped2 checkpoints, takes the threshold from their NORMAL validation scores (the same rule as
the objectives), scores the Ped2 test videos and evaluates them with the shared evaluate_scores routine.
It then writes a NEW folder with the metrics, the constant-predictor baselines and the per-video-normalised
AUC. Existing outputs/ files are read, never modified.

    python experiments/protocol_check/run_protocol_check.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset_loader import get_adapter  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold, score_videos  # noqa: E402
from src.models.baseline import NormalityModel  # noqa: E402
from src.utils import PROJECT_ROOT, load_config, save_json  # noqa: E402

FEATURE_SETS = ["appearance", "appearance_motion", "motion"]
OUT = PROJECT_ROOT / "outputs" / f"protocol_check_{date.today().isoformat()}"


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    post = cfg["postprocessing"]
    records = get_adapter("ucsd_ped2", cfg).test_videos()
    report, summary = {}, []
    for fs in FEATURE_SETS:
        ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / f"ucsd_ped2_{fs}.pkl"
        model, extra = NormalityModel.load(ckpt)                  # read only
        thr = calibrate_threshold(extra["val_scores"], post)      # normal validation data only
        test = score_videos(model, records, cfg)
        ev = evaluate_scores(test, cfg, thr)
        report[fs] = {"checkpoint": str(ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                      "threshold": thr, "metrics": ev.metrics,
                      "event_rows": len(ev.event_rows)}
        m = ev.metrics
        summary.append({"feature_set": fs, "threshold": round(thr, 3),
                        "frame_auc": round(m["frame_auc"], 3),
                        "frame_auc_per_video_normalised": round(m["frame_auc_per_video_normalised"], 3),
                        "frame_f1": round(m["frame_f1"], 3), "frame_accuracy": round(m["frame_accuracy"], 3),
                        "event_f1_tiou_0.5": round(m["event_f1"], 3), "false_alarms": m["false_alarms"]})
    flag_all = report["appearance"]["metrics"]["baselines"]["flag_all"]
    report["_baselines_same_frames"] = {"anomalous_share": report["appearance"]["metrics"]["baselines"]["anomalous_share"],
                                        "flag_all": flag_all,
                                        "flag_none": report["appearance"]["metrics"]["baselines"]["flag_none"]}
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(report, OUT / "protocol_check.json")
    lines = ["# UCSD Ped2 protocol check", "",
             "Saved checkpoints, threshold from normal validation scores, shared evaluate_scores routine.",
             "No training was run and no checkpoint or existing output was written.", "",
             "| feature set | threshold | frame AUC | per-video-norm AUC | frame F1 | frame acc. | event F1 @0.5 | false-alarm events |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['feature_set']} | {r['threshold']} | {r['frame_auc']} | "
                     f"{r['frame_auc_per_video_normalised']} | {r['frame_f1']} | {r['frame_accuracy']} | "
                     f"{r['event_f1_tiou_0.5']} | {r['false_alarms']} |")
    b = report["_baselines_same_frames"]
    lines += ["", f"Anomalous share of test frames: {b['anomalous_share']:.3f}.", "",
              "Constant predictors on the same frames:", "",
              "| predictor | frame F1 | frame FPR | event F1 @0.5 |", "|---|---|---|---|",
              f"| flag every frame | {b['flag_all']['f1']:.3f} | {b['flag_all']['fpr']:.3f} | {b['flag_all']['event_f1']:.3f} |",
              f"| flag no frame | {b['flag_none']['f1']:.3f} | {b['flag_none']['fpr']:.3f} | 0.000 |"]
    (OUT / "protocol_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"Wrote {OUT / 'protocol_check.md'}")


if __name__ == "__main__":
    main()
