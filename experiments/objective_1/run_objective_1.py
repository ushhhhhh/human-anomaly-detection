"""OBJECTIVE 1 - Event-level evaluation.

Experiment 1: baseline frame-level anomaly detection versus event-level
evaluation, and raw versus temporally smoothed scores.

    python main.py objective1                    (or)
    python experiments/objective_1/run_objective_1.py [--config configs/config.yaml]

Protocol
  * model: baseline (appearance features) trained on the dataset's normal
    training videos; a few whole training videos are held out as normal
    validation data
  * threshold: percentile of the NORMAL validation scores (never test labels),
    calibrated separately for raw and smoothed scores
  * events: threshold -> merge gaps -> drop short runs
  * matching: one-to-one greedy by tIoU, TP if tIoU >= tiou_threshold
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.common import banner, objective_dirs, run_guarded, to_md  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.event_metrics import match_events  # noqa: E402
from src.evaluation.frame_metrics import binary_metrics, frame_roc  # noqa: E402
from src.inference import save_predictions  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold, score_videos  # noqa: E402
from src.training.train import train_model  # noqa: E402
from src.utils import load_config, logger, set_seed, setup_logging  # noqa: E402
from src.visualization import plots  # noqa: E402

NAME = "objective_1"


def _experiment(cfg):
    o, post, evc = cfg["objective_1"], cfg["postprocessing"], cfg["event_evaluation"]
    ds, fs = o["dataset"], o["feature_set"]
    d = objective_dirs(cfg, NAME)
    trained = train_model(cfg, ds, fs)
    test = score_videos(trained.model, get_adapter(ds, cfg).test_videos(), cfg)

    # ---- before / after smoothing --------------------------------------------
    smooth = post["smoothing"]
    variants = {"raw scores": "none"}
    if smooth not in (None, "none"):
        variants[f"smoothed ({smooth}, w={post['smoothing_window']})"] = smooth
    evals, rows = {}, []
    for name, sm in variants.items():
        thr = calibrate_threshold(trained.val_scores, post, sm)
        ev = evaluate_scores(test, cfg, thr, sm)
        evals[name] = ev
        rows.append({"variant": name, **ev.metrics})
    main_name = list(variants)[-1]
    main = evals[main_name]
    cols = ["variant", "threshold", "frame_auc", "frame_precision", "frame_recall", "frame_f1",
            "frame_fpr", "event_tp", "event_fp", "event_fn", "event_precision", "event_recall",
            "event_f1", "false_alarms", "mean_matched_tiou", "n_pred_events", "n_gt_events"]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(d["metrics"] / "frame_vs_event_metrics.csv", index=False, float_format="%.4f")

    # ---- event metrics at several tIoU thresholds -----------------------------
    trows = []
    for name, sm in variants.items():
        for t in evc["tiou_thresholds_report"]:
            m = evaluate_scores(test, cfg, evals[name].metrics["threshold"], sm, t).metrics
            trows.append({"variant": name, "tiou_threshold": t, **{k: m[k] for k in
                          ("event_tp", "event_fp", "event_fn", "event_precision", "event_recall", "event_f1")}})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(d["metrics"] / "event_metrics_by_tiou.csv", index=False, float_format="%.4f")

    # ---- per-event details + saved predictions --------------------------------
    pd.DataFrame(main.event_rows).to_csv(d["metrics"] / "event_matches.csv", index=False)
    gt_rows = [{"video": v, "gt_start": s, "gt_end": e, "length": e - s + 1}
               for v, evs in main.gt_events.items() for s, e in evs]
    pd.DataFrame(gt_rows, columns=["video", "gt_start", "gt_end", "length"]).to_csv(
        d["metrics"] / "ground_truth_events.csv", index=False)
    save_predictions(test, d["predictions"], cfg, main.metrics["threshold"], variants[main_name])

    # ---- figures ---------------------------------------------------------------
    thr = main.metrics["threshold"]
    tiou_thr = evc["tiou_threshold"]
    labelled = [r for r in test if r.labels is not None]
    with_events = sorted([r for r in labelled if r.labels.any()], key=lambda r: r.video_id)
    normals = [r for r in labelled if not r.labels.any()]
    chosen = with_events[: max(1, o["num_plot_videos"] - (1 if normals else 0))] + normals[:1]
    timeline = []
    for r in labelled:
        v = r.video_id
        matches, _, _ = match_events(main.pred_events[v], main.gt_events[v], tiou_thr)
        timeline.append((v, r.n_frames, main.gt_events[v], main.pred_events[v], {m[0] for m in matches}))
    for r in chosen:
        v = r.video_id
        matched = next(t[4] for t in timeline if t[0] == v)
        plots.plot_video_scores(d["graphs"] / f"scores_{v}.png", v, r.raw, main.processed[v], thr,
                                main.gt_events[v], main.pred_events[v], matched, f"{ds} ")
    plots.plot_event_timelines(d["graphs"] / "event_timelines.png", timeline[:25],
                               f"{ds}: ground-truth vs predicted events ({main_name}, tIoU>={tiou_thr})")
    raw_ev = evals["raw scores"]
    raw_tl = []
    for r in labelled[:25]:
        v = r.video_id
        matches, _, _ = match_events(raw_ev.pred_events[v], raw_ev.gt_events[v], tiou_thr)
        raw_tl.append((v, r.n_frames, raw_ev.gt_events[v], raw_ev.pred_events[v], {m[0] for m in matches}))
    plots.plot_event_timelines(d["graphs"] / "event_timelines_raw.png", raw_tl,
                               f"{ds}: ground-truth vs predicted events (raw scores, tIoU>={tiou_thr})")

    m = main.metrics
    plots.plot_grouped_bars(
        d["graphs"] / "frame_vs_event_metrics.png", ["Precision", "Recall", "F1-score"],
        {"frame-level": [m["frame_precision"], m["frame_recall"], m["frame_f1"]],
         f"event-level (tIoU>={tiou_thr})": [m["event_precision"], m["event_recall"], m["event_f1"]]},
        f"{ds}: frame-level vs event-level metrics at the same threshold (frame AUC {m['frame_auc']:.3f})")
    groups = ["Frame AUC", "Frame F1", "Event P", "Event R", "Event F1"]
    plots.plot_grouped_bars(
        d["graphs"] / "raw_vs_smoothed.png", groups,
        {n: [e.metrics["frame_auc"], e.metrics["frame_f1"], e.metrics["event_precision"],
             e.metrics["event_recall"], e.metrics["event_f1"]] for n, e in evals.items()},
        f"{ds}: metrics with raw vs temporally smoothed scores")
    roc = {}
    for n, e in evals.items():
        c = frame_roc([e.processed[r.video_id] for r in labelled], [r.labels for r in labelled])
        if c:
            roc[n] = (c[0], c[1], e.metrics["frame_auc"])
    if roc:
        plots.plot_roc(d["graphs"] / "roc_frame_level.png", roc, f"{ds}: frame-level ROC")
    plots.plot_grouped_bars(
        d["graphs"] / "event_f1_by_tiou.png", [str(t) for t in evc["tiou_thresholds_report"]],
        {n: list(tdf[tdf.variant == n].event_f1) for n in variants},
        f"{ds}: event-level F1 at different tIoU matching thresholds", "event F1")

    # Sensitivity analysis - uses test labels, so it is ONLY descriptive.
    allp = np.concatenate(list(main.processed.values()))
    grid = np.linspace(np.percentile(allp, 1), np.percentile(allp, 99.5), 40)
    f_frame, f_event = [], []
    for t in grid:
        f_frame.append(binary_metrics(np.concatenate([main.processed[r.video_id] >= t for r in labelled]),
                                      np.concatenate([r.labels for r in labelled]))["f1"])
        f_event.append(evaluate_scores(test, cfg, float(t), variants[main_name]).metrics["event_f1"])
    plots.plot_threshold_sweep(d["graphs"] / "threshold_sensitivity.png", grid,
                               {"frame-level F1": np.array(f_frame), "event-level F1": np.array(f_event)},
                               thr, f"{ds}: F1 across thresholds (descriptive only, not used for selection)")

    # ---- summary ---------------------------------------------------------------
    show = df[["variant", "frame_auc", "frame_precision", "frame_recall", "frame_f1", "event_tp",
               "event_fp", "event_fn", "event_precision", "event_recall", "event_f1", "false_alarms"]]
    summary = (f"## Objective 1 - Event-level evaluation ({ds}, {fs} features)\n\n{banner(cfg, [ds])}"
               f"- Test videos with frame labels: {m['n_videos']} ({m['n_frames']} frames, "
               f"{m['n_anomalous_frames']} anomalous)\n"
               f"- Ground-truth events: {m['n_gt_events']}\n"
               f"- Threshold: {post['threshold_percentile']}th percentile of normal-validation scores "
               f"({len(trained.val_videos)} held-out normal training videos); "
               f"min event length {post['min_event_length']}, merge gap {post['merge_gap']}\n"
               f"- Matching: one-to-one greedy, TP if tIoU >= {tiou_thr}\n\n"
               f"### Frame-level vs event-level\n\n{to_md(show)}\n\n"
               f"### Event metrics by tIoU threshold\n\n{to_md(tdf)}\n")
    (d["metrics"] / "summary.md").write_text(summary, encoding="utf-8")
    logger.info("Objective 1 done -> %s", d["metrics"])
    print(summary)
    return df


def run(cfg):
    set_seed(cfg["project"]["seed"])
    return run_guarded(cfg, NAME, [cfg["objective_1"]["dataset"]], lambda: _experiment(cfg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    setup_logging()
    run(load_config(ap.parse_args().config))
