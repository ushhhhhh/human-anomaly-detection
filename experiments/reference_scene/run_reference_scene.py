"""INVESTIGATION - per-scene normal reference clips (Problem 2, option 1). Nothing here changes the app.

Question: if a user supplies normal footage of a scene, can that footage replace the within-video assumption
("most of this video is normal")?

For each dataset (UCSD Ped2, CUHK Avenue), each reference size n and each of 3 seeds (a different random choice
of reference clips):
  * reference clips = n normal TRAINING videos of that dataset, chosen with the seed;
  * the reference clips are split like the research protocol: a fit set and a held-out calibration set
    (about 20 %, via split_train_val). The memory bank is built from the fit set only;
  * threshold = 99th percentile of the smoothed scores of the calibration clips (no test label is used);
  * test videos are scored by the SAME fit-only model, so threshold and test scores share one model;
  * comparator = the current app rule on the same test scores: within-video robust z (median / 1.4826 MAD),
    threshold z >= 3.5, same event rules.

Test labels are read only to report metrics. The output is a NEW folder; checkpoints are never written.

    python experiments/reference_scene/run_reference_scene.py
"""
from __future__ import annotations

import random
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.data.dataset_loader import get_adapter, split_train_val  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.features.extract import extract_video_features  # noqa: E402
from src.models.anomaly_scorer import VideoScores, process, score_videos  # noqa: E402
from src.models.baseline import NormalityModel  # noqa: E402
from src.utils import PROJECT_ROOT, load_config, save_json, set_seed  # noqa: E402

FEATURE_SET = "appearance_motion"
DATASETS = ["ucsd_ped2", "avenue"]
SIZES = [2, 4, 8, 16]
SEEDS = [0, 1, 2]
CAL_FRACTION = 0.2                     # the research protocol's validation share
Z_THRESHOLD = 3.5                      # the app's default sensitivity
OUT = PROJECT_ROOT / "outputs" / f"reference_scene_{date.today().isoformat()}"
METRICS = ["frame_auc", "frame_f1", "frame_fpr", "event_f1", "event_tp", "event_fp", "event_fn", "false_alarms"]


def _fit(records, cfg):
    return NormalityModel.from_config(cfg, FEATURE_SET).fit([extract_video_features(r, cfg) for r in records])


def app_rule(test_scores, post):
    """The current app rule: each video's smoothed score is z-scored against its OWN median and MAD."""
    out = []
    for vs in test_scores:
        sm = process(vs.raw, post)
        med = float(np.median(sm))
        mad = float(np.median(np.abs(sm - med))) * 1.4826
        mad = mad if mad > 1e-9 else float(np.std(sm)) or 1e-9
        out.append(VideoScores(vs.record, (sm - med) / mad, vs.labels))
    return out


def run_one(train, test, n, seed, cfg, post):
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    ref = [train[i] for i in order[:n]]
    k_cal = max(1, round(CAL_FRACTION * n))
    fit, cal = split_train_val(ref, CAL_FRACTION, seed, n_val=k_cal)
    set_seed(seed)
    model = _fit(fit, cfg)
    cal_scores = [process(v.raw, post) for v in score_videos(model, cal, cfg)]
    thr = float(np.percentile(np.concatenate(cal_scores), post["threshold_percentile"]))
    test_scores = score_videos(model, test, cfg)
    ref_m = evaluate_scores(test_scores, cfg, thr).metrics
    z_m = evaluate_scores(app_rule(test_scores, post), cfg, Z_THRESHOLD, smoothing="none").metrics
    return {"n": n, "seed": seed, "fit": sorted(v.video_id for v in fit), "cal": sorted(v.video_id for v in cal),
            "threshold": thr, "reference": {k: ref_m[k] for k in METRICS},
            "within_video": {k: z_m[k] for k in METRICS},
            "flag_all_event_f1": ref_m["baselines"]["flag_all"]["event_f1"],
            "flag_all_frame_f1": ref_m["baselines"]["flag_all"]["f1"],
            "anomalous_share": ref_m["baselines"]["anomalous_share"]}


def run_dataset(ds, cfg, post):
    adapter = get_adapter(ds, cfg)
    train, test = adapter.train_videos(), adapter.test_videos()
    rows = []
    for n in SIZES:
        if n > len(train):
            continue
        for seed in SEEDS:
            r = run_one(train, test, n, seed, cfg, post)
            r["dataset"] = ds
            rows.append(r)
            print(f"{ds} n={n} seed={seed}: thr={r['threshold']:.3f} "
                  f"ref AUC={r['reference']['frame_auc']:.3f} F1={r['reference']['frame_f1']:.3f} "
                  f"FA={r['reference']['false_alarms']} | z AUC={r['within_video']['frame_auc']:.3f} "
                  f"F1={r['within_video']['frame_f1']:.3f} FA={r['within_video']['false_alarms']}", flush=True)
    return rows


def _agg(rows, key, metric):
    vals = np.array([r[key][metric] for r in rows], dtype=float)
    return float(vals.mean()), float(vals.min()), float(vals.max())


def main():
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    post = cfg["postprocessing"]
    all_rows = []
    for ds in DATASETS:
        all_rows += run_dataset(ds, cfg, post)
    OUT.mkdir(parents=True, exist_ok=True)
    save_json({"feature_set": FEATURE_SET, "sizes": SIZES, "seeds": SEEDS, "cal_fraction": CAL_FRACTION,
               "z_threshold": Z_THRESHOLD, "rows": all_rows}, OUT / "reference_scene.json")
    lines = ["# Per-scene reference clips: investigation", "",
             "Reference = n normal training videos of the same dataset (3 seeds = 3 different choices). Fit set builds the",
             "memory bank; a held-out calibration set (about 20 %) sets the threshold at its 99th percentile of smoothed",
             "scores. No test label is used for the threshold. Comparator = within-video robust z >= 3.5 on the same",
             "test scores with the same event rules. Values are mean (min - max) over the seeds.", "",
             "| dataset | reference clips | rule | frame AUC | frame F1 | frame FPR | event F1 @0.5 | false-alarm events |",
             "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for n in SIZES:
            sub = [r for r in all_rows if r["dataset"] == ds and r["n"] == n]
            if not sub:
                continue
            for key, name in (("reference", "reference threshold"), ("within_video", "within-video z")):
                cells = []
                for metric in ("frame_auc", "frame_f1", "frame_fpr", "event_f1", "false_alarms"):
                    m, lo, hi = _agg(sub, key, metric)
                    cells.append(f"{m:.3f} ({lo:.3f} - {hi:.3f})" if metric != "false_alarms"
                                 else f"{m:.1f} ({lo:.0f} - {hi:.0f})")
                lines.append(f"| {ds} | {n} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "Anomalous share of test frames: " + ", ".join(
        f"{ds} {next(r['anomalous_share'] for r in all_rows if r['dataset'] == ds):.3f}" for ds in DATASETS) + ".",
              "Flag-every-frame event F1 @0.5: " + ", ".join(
        f"{ds} {next(r['flag_all_event_f1'] for r in all_rows if r['dataset'] == ds):.3f}" for ds in DATASETS) + "."]
    (OUT / "reference_scene.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
