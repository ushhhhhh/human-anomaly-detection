"""OBJECTIVE 3 - Cross-scene generalisation and false-alarm reduction.

Experiment 3: original-scene evaluation versus unseen-scene evaluation, before
and after threshold tuning on target-scene NORMAL validation videos.

    python main.py objective3                    (or)
    python experiments/objective_3/run_objective_3.py [--config ...]

Data use (no leakage)
  source train (fit)      -> model memory bank             (training)
  source train (held out) -> "before" threshold            (normal validation)
  target train (subset)   -> "after" threshold             (normal validation, no labels needed)
  source test, target test-> evaluation ONLY
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from experiments.common import banner, objective_dirs, run_guarded, to_md  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.evaluation.cross_scene import explain_gap, score_shift_stats, target_normal_validation  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.frame_metrics import frame_roc  # noqa: E402
from src.inference import save_predictions  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold, score_videos  # noqa: E402
from src.training.train import train_model  # noqa: E402
from src.utils import load_config, logger, save_json, set_seed, setup_logging  # noqa: E402
from src.visualization import plots  # noqa: E402

NAME = "objective_3"


def _experiment(cfg):
    o, post = cfg["objective_3"], cfg["postprocessing"]
    src, tgt, fs = o["source"], o["target"], o["feature_set"]
    if src == tgt:
        raise ValueError("objective_3.source and objective_3.target must be different datasets/scenes")
    d = objective_dirs(cfg, NAME)

    trained = train_model(cfg, src, fs)                               # SOURCE only
    model = trained.model
    thr_src = calibrate_threshold(trained.val_scores, post)
    src_test = score_videos(model, get_adapter(src, cfg).test_videos(), cfg)
    tgt_test = score_videos(model, get_adapter(tgt, cfg).test_videos(), cfg)   # no retraining
    tgt_val_records = target_normal_validation(cfg, tgt, o["target_val_videos"])
    tgt_val = score_videos(model, tgt_val_records, cfg)
    thr_tgt = calibrate_threshold([r.raw for r in tgt_val], post)    # false-alarm reduction

    ev_src = evaluate_scores(src_test, cfg, thr_src)
    ev_before = evaluate_scores(tgt_test, cfg, thr_src)
    ev_after = evaluate_scores(tgt_test, cfg, thr_tgt)
    settings = [
        ("original scene", src, src, f"{src} normal val", ev_src),
        ("unseen scene - before", src, tgt, f"{src} normal val", ev_before),
        ("unseen scene - after threshold tuning", src, tgt, f"{tgt} normal train videos", ev_after),
    ]
    cols = ["frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr",
            "false_positive_frames", "false_alarms", "event_precision", "event_recall", "event_f1",
            "event_tp", "event_fn", "n_frames", "n_gt_events"]
    df = pd.DataFrame([{"setting": s, "trained_on": a, "tested_on": b, "threshold_from": c,
                        "threshold": e.metrics["threshold"], **{k: e.metrics[k] for k in cols}}
                       for s, a, b, c, e in settings])
    df.to_csv(d["metrics"] / "cross_scene_results.csv", index=False, float_format="%.4f")
    for s, _, _, _, e in settings:
        slug = s.split(" - ")[-1].replace(" ", "_")
        pd.DataFrame(e.event_rows).to_csv(d["metrics"] / f"events_{slug}.csv", index=False)
    save_predictions(tgt_test, d["predictions"] / "target_before", cfg, thr_src)
    save_predictions(tgt_test, d["predictions"] / "target_after", cfg, thr_tgt)

    # ---- trade-off: calibration percentile (validation data only) -------------
    trows = []
    for p in o["calibration_percentiles"]:
        for src_name, scores in ((f"{src} val (before)", trained.val_scores),
                                 (f"{tgt} normal val (after)", [r.raw for r in tgt_val])):
            t = calibrate_threshold(scores, post, percentile=p)
            m = evaluate_scores(tgt_test, cfg, t).metrics
            trows.append({"calibrated_on": src_name, "percentile": p, "threshold": t,
                          **{k: m[k] for k in ("frame_fpr", "frame_recall", "frame_precision", "frame_f1",
                                               "false_alarms", "event_recall", "event_f1")}})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(d["metrics"] / "threshold_tradeoff.csv", index=False, float_format="%.4f")

    # ---- analysis ----------------------------------------------------------------
    stats = score_shift_stats(cfg, trained.val_scores, tgt_val, tgt_test, thr_src)
    dists = stats.pop("_dists")
    save_json({"source": src, "target": tgt, "feature_set": fs, "threshold_source": thr_src,
               "threshold_target_calibrated": thr_tgt,
               "target_val_videos": [r.video_id for r in tgt_val_records], **stats},
              d["metrics"] / "generalization_analysis.json")
    explanation = explain_gap(stats, ev_src.metrics, ev_before.metrics, ev_after.metrics, src, tgt)

    # ---- figures -------------------------------------------------------------------
    labels3 = ["original", "unseen: before", "unseen: after"]
    plots.plot_grouped_bars(
        d["graphs"] / "cross_scene_metrics.png", ["Frame AUC", "Precision", "Recall", "F1", "FPR",
                                                  "Event P", "Event R", "Event F1"],
        {l: [e.metrics[k] for k in ("frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr",
                                    "event_precision", "event_recall", "event_f1")]
         for l, (_, _, _, _, e) in zip(labels3, settings)},
        f"Trained on {src}: original scene vs unseen {tgt}, before/after threshold tuning")
    plots.plot_grouped_bars(
        d["graphs"] / "false_alarm_comparison.png", ["False-alarm events", "Missed events (FN)"],
        {l: [e.metrics["false_alarms"], e.metrics["event_fn"]] for l, (_, _, _, _, e) in zip(labels3, settings)},
        "Number of false alarms and missed events", "count", ylim=None, fmt="{:.0f}")
    plots.plot_score_histograms(
        d["graphs"] / "score_distributions.png",
        {f"{src} normal (validation)": dists["source_val"], f"{tgt} normal (test frames)": dists["target_test_normal"],
         f"{tgt} abnormal (test frames)": dists["target_test_abnormal"]},
        {"threshold from source": thr_src, "threshold after tuning": thr_tgt},
        f"Score distributions of a model trained on {src}")
    curves = {}
    for name in tdf.calibrated_on.unique():
        sub = tdf[tdf.calibrated_on == name]
        curves[name] = (sub.frame_fpr.values, sub.frame_recall.values, [f"p{p:g}" for p in sub.percentile])
    plots.plot_tradeoff(d["graphs"] / "threshold_tuning_tradeoff.png", curves,
                        f"{tgt} test: false-positive rate vs recall for validation percentiles",
                        "frame false-positive rate", "frame recall")
    roc = {}
    for l, (_, _, _, _, e), res in ((f"{src} (original)", settings[0], src_test), (f"{tgt} (unseen)", settings[1], tgt_test)):
        lab = [r for r in res if r.labels is not None]
        c = frame_roc([e.processed[r.video_id] for r in lab], [r.labels for r in lab])
        if c:
            roc[l] = (c[0], c[1], e.metrics["frame_auc"])
    if roc:
        plots.plot_roc(d["graphs"] / "roc_original_vs_unseen.png", roc, f"Frame-level ROC, model trained on {src}")

    show = df[["setting", "threshold_from", "frame_auc", "frame_precision", "frame_recall", "frame_f1",
               "frame_fpr", "false_positive_frames", "false_alarms", "event_precision", "event_recall", "event_f1"]]
    summary = (f"## Objective 3 - Cross-scene generalisation ({src} -> {tgt}, {fs} features)\n\n"
               f"{banner(cfg, [src, tgt])}"
               f"- Model trained on **{src}** normal training videos only; applied to **{tgt}** without retraining.\n"
               f"- False-alarm reduction: threshold = {post['threshold_percentile']}th percentile of scores on "
               f"{len(tgt_val_records)} NORMAL {tgt} *training* videos ({', '.join(r.video_id for r in tgt_val_records)}). "
               f"Test labels were not used.\n\n"
               f"### Results\n\n{to_md(show)}\n\n### Why false alarms occur on the unseen scene\n\n{explanation}\n\n"
               f"### Threshold trade-off (calibration percentile)\n\n{to_md(tdf)}\n")
    (d["metrics"] / "summary.md").write_text(summary, encoding="utf-8")
    logger.info("Objective 3 done -> %s", d["metrics"])
    print(summary)
    return df


def run(cfg):
    set_seed(cfg["project"]["seed"])
    o = cfg["objective_3"]
    return run_guarded(cfg, NAME, [o["source"], o["target"]], lambda: _experiment(cfg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    setup_logging()
    run(load_config(ap.parse_args().config))
