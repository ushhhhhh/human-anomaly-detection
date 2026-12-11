"""OBJECTIVE 3 - Cross-scene generalisation and false-alarm reduction.

Experiment 3: original-scene evaluation versus unseen-scene evaluation, before
and after threshold tuning on target-scene NORMAL validation videos.

    python main.py objective3                    (or)
    python experiments/objective_3/run_objective_3.py [--config ...]

Data use (no leakage)
  source train (fit)      -> model memory bank, scaler, PCA      (training)
  source train (held out) -> "before" threshold                  (normal validation)
  target train (subset)   -> "after" threshold                   (normal validation, no labels needed)
  source test, target test-> evaluation ONLY
The source model is never refitted on the target: the same checkpoint (scaler,
PCA, k-NN memory) is applied to target frames, and its file is hashed before
and after the run to prove it was not modified.

Several feature sets can be run (objective_3.feature_sets); the first is the
primary one, whose results are also written to the top-level files.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from experiments.common import banner, is_synthetic, objective_dirs, run_guarded, to_md  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.evaluation.cross_scene import explain_gap, score_shift_stats, target_normal_validation  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.frame_metrics import frame_roc  # noqa: E402
from src.inference import save_predictions  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold, score_videos  # noqa: E402
from src.training.train import train_model  # noqa: E402
from src.utils import load_config, logger, output_dir, save_json, set_seed, setup_logging  # noqa: E402
from src.visualization import plots  # noqa: E402

NAME = "objective_3"
PRETTY = {"appearance": "appearance only", "appearance_motion": "appearance + motion",
          "motion": "motion only"}
COLS = ["frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr",
        "false_positive_frames", "false_alarms", "event_tp", "event_fp", "event_fn",
        "event_precision", "event_recall", "event_f1", "n_pred_events", "n_frames",
        "n_anomalous_frames", "n_gt_events"]


def _md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _block_scale(cfg, model, groups: dict) -> pd.DataFrame:
    """Size of each feature block AFTER the source scaler/PCA, per group of
    videos (no labels used). Shows whether one block dominates the k-NN
    distance once the scene changes."""
    import numpy as np
    from src.features.extract import extract_video_features
    n_app = model.pca.n_components_ if model.uses_appearance else 0
    rows = []
    for name, recs in groups.items():
        z = np.concatenate([model.transform(extract_video_features(r, cfg)) for r in recs])
        row = {"group": name, "n_frames": len(z)}
        for blk, part in (("appearance", z[:, :n_app]), ("motion", z[:, n_app:])):
            if part.shape[1] == 0:
                continue
            nrm = np.linalg.norm(part, axis=1)
            row |= {f"{blk}_norm_median": float(np.median(nrm)), f"{blk}_norm_p99": float(np.percentile(nrm, 99))}
        rows.append(row)
    return pd.DataFrame(rows)


def _feature_sets(o: dict) -> list[str]:
    return list(o.get("feature_sets") or [o["feature_set"]])


def _run_feature_set(cfg, fs, dm: Path, dg: Path, dp: Path) -> dict:
    """Full cross-scene experiment for ONE feature set. Writes into dm/dg/dp."""
    o, post, evc = cfg["objective_3"], cfg["postprocessing"], cfg["event_evaluation"]
    src, tgt = o["source"], o["target"]
    for p in (dm, dg, dp):
        p.mkdir(parents=True, exist_ok=True)

    trained = train_model(cfg, src, fs)                               # SOURCE only
    model = trained.model
    ckpt_md5_before = _md5(trained.checkpoint)
    src_ids = {r.video_id for r in get_adapter(src, cfg).train_videos()}
    if not set(trained.fit_videos) <= src_ids or trained.dataset != src:
        raise RuntimeError(f"Model for {fs} was not fitted on {src} training videos only")

    thr_src = calibrate_threshold(trained.val_scores, post)
    src_test = score_videos(model, get_adapter(src, cfg).test_videos(), cfg)
    tgt_test = score_videos(model, get_adapter(tgt, cfg).test_videos(), cfg)   # no retraining
    tgt_val_records = target_normal_validation(cfg, tgt, o["target_val_videos"])
    if any(r.split != "train" for r in tgt_val_records):
        raise RuntimeError("Target calibration videos must come from the target TRAINING split")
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
    df = pd.DataFrame([{"feature_set": PRETTY.get(fs, fs), "setting": s, "trained_on": a, "tested_on": b,
                        "threshold_from": c, "threshold": e.metrics["threshold"],
                        **{k: e.metrics[k] for k in COLS}}
                       for s, a, b, c, e in settings])
    df.to_csv(dm / "cross_scene_results.csv", index=False, float_format="%.4f")
    for s, _, _, _, e in settings:
        slug = s.split(" - ")[-1].replace(" ", "_")
        pd.DataFrame(e.event_rows).to_csv(dm / f"events_{slug}.csv", index=False)

    # ---- original vs recalibrated threshold (target scene) ----------------------
    keys = ["frame_precision", "frame_recall", "frame_f1", "frame_fpr", "false_positive_frames",
            "false_alarms", "event_tp", "event_fp", "event_fn", "event_precision", "event_recall", "event_f1"]
    cmp_rows = []
    for label, thr, ev in (("original (source threshold)", thr_src, ev_before),
                           ("recalibrated (target normal train videos)", thr_tgt, ev_after)):
        cmp_rows.append({"threshold_variant": label, "threshold": thr, **{k: ev.metrics[k] for k in keys}})
    cmp = pd.DataFrame(cmp_rows)
    delta = {"threshold_variant": "change (recalibrated - original)",
             "threshold": thr_tgt - thr_src, **{k: cmp.iloc[1][k] - cmp.iloc[0][k] for k in keys}}
    cmp = pd.concat([cmp, pd.DataFrame([delta])], ignore_index=True)
    cmp.to_csv(dm / "threshold_comparison.csv", index=False, float_format="%.4f")

    # ---- event metrics at several tIoU thresholds (target, before/after) --------
    trows = []
    for label, thr in (("original", thr_src), ("recalibrated", thr_tgt)):
        for t in evc["tiou_thresholds_report"]:
            m = evaluate_scores(tgt_test, cfg, thr, None, t).metrics
            trows.append({"threshold_variant": label, "tiou_threshold": t,
                          **{k: m[k] for k in ("event_tp", "event_fp", "event_fn", "event_precision",
                                               "event_recall", "event_f1")}})
    pd.DataFrame(trows).to_csv(dm / "target_event_metrics_by_tiou.csv", index=False, float_format="%.4f")

    save_predictions(tgt_test, dp / "target_before", cfg, thr_src)
    save_predictions(tgt_test, dp / "target_after", cfg, thr_tgt)

    # ---- trade-off: calibration percentile (DESCRIPTIVE: evaluated with test labels,
    #      never used to choose the threshold) ------------------------------------------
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
    tdf.to_csv(dm / "threshold_tradeoff.csv", index=False, float_format="%.4f")

    # ---- analysis ----------------------------------------------------------------
    src_ad = get_adapter(src, cfg)
    bs = _block_scale(cfg, model, {
        f"{src} normal val ({', '.join(trained.val_videos)})":
            [r for r in src_ad.train_videos() if r.video_id in set(trained.val_videos)],
        f"{src} test": [r.record for r in src_test],
        f"{tgt} normal calibration ({', '.join(r.video_id for r in tgt_val_records)})": tgt_val_records,
        f"{tgt} test": [r.record for r in tgt_test],
    })
    bs.to_csv(dm / "feature_block_scale.csv", index=False, float_format="%.4f")
    bs_info = {}
    if "motion_norm_p99" in bs.columns:       # rows: source val, source test, target calib, target test
        bs_info = {"source_motion_p99": float(bs.iloc[0]["motion_norm_p99"]),
                   "target_motion_p99": float(bs.iloc[3]["motion_norm_p99"])}
    stats = score_shift_stats(cfg, trained.val_scores, tgt_val, tgt_test, thr_src)
    dists = stats.pop("_dists")
    explanation = explain_gap(stats, ev_src.metrics, ev_before.metrics, ev_after.metrics, src, tgt, bs_info)

    # ---- figures -------------------------------------------------------------------
    labels3 = ["original", "unseen: before", "unseen: after"]
    plots.plot_grouped_bars(
        dg / "cross_scene_metrics.png", ["Frame AUC", "Precision", "Recall", "F1", "FPR",
                                         "Event P", "Event R", "Event F1"],
        {l: [e.metrics[k] for k in ("frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr",
                                    "event_precision", "event_recall", "event_f1")]
         for l, (_, _, _, _, e) in zip(labels3, settings)},
        f"{PRETTY.get(fs, fs)}: trained on {src}, original scene vs unseen {tgt}, before/after tuning")
    plots.plot_grouped_bars(
        dg / "false_alarm_comparison.png", ["False-alarm events", "Missed events (FN)"],
        {l: [e.metrics["false_alarms"], e.metrics["event_fn"]] for l, (_, _, _, _, e) in zip(labels3, settings)},
        f"{PRETTY.get(fs, fs)}: false alarms and missed events", "count", ylim=None, fmt="{:.0f}")
    plots.plot_score_histograms(
        dg / "score_distributions.png",
        {f"{src} normal (validation)": dists["source_val"], f"{tgt} normal (test frames)": dists["target_test_normal"],
         f"{tgt} abnormal (test frames)": dists["target_test_abnormal"]},
        {"threshold from source": thr_src, "threshold after tuning": thr_tgt},
        f"{PRETTY.get(fs, fs)}: score distributions of a model trained on {src}")
    curves = {}
    for name in tdf.calibrated_on.unique():
        sub = tdf[tdf.calibrated_on == name]
        curves[name] = (sub.frame_fpr.values, sub.frame_recall.values, [f"p{p:g}" for p in sub.percentile])
    plots.plot_tradeoff(dg / "threshold_tuning_tradeoff.png", curves,
                        f"{tgt} test: FPR vs recall for validation percentiles (descriptive)",
                        "frame false-positive rate", "frame recall")
    roc = {}
    for l, (_, _, _, _, e), res in ((f"{src} (original)", settings[0], src_test), (f"{tgt} (unseen)", settings[1], tgt_test)):
        lab = [r for r in res if r.labels is not None]
        c = frame_roc([e.processed[r.video_id] for r in lab], [r.labels for r in lab])
        if c:
            roc[l] = (c[0], c[1], e.metrics["frame_auc"])
    if roc:
        plots.plot_roc(dg / "roc_original_vs_unseen.png", roc,
                       f"{PRETTY.get(fs, fs)}: frame-level ROC, model trained on {src}")

    ckpt_md5_after = _md5(trained.checkpoint)
    if ckpt_md5_after != ckpt_md5_before:
        raise RuntimeError(f"Checkpoint {trained.checkpoint.name} changed during the cross-scene run")
    integrity = {"checkpoint": trained.checkpoint.name, "checkpoint_md5_before": ckpt_md5_before,
                 "checkpoint_md5_after": ckpt_md5_after, "model_unchanged": True,
                 "fitted_on_dataset": trained.dataset, "fit_videos": trained.fit_videos,
                 "source_val_videos": trained.val_videos, "memory_size": int(len(model.memory)),
                 "n_train_frames": int(model.n_train_frames),
                 "target_calibration_videos": [r.video_id for r in tgt_val_records],
                 "target_calibration_split": "train"}
    save_json({"source": src, "target": tgt, "feature_set": fs, "threshold_source": thr_src,
               "threshold_target_calibrated": thr_tgt, **stats, "model_integrity": integrity},
              dm / "generalization_analysis.json")
    return {"fs": fs, "df": df, "cmp": cmp, "tdf": tdf, "stats": stats, "explanation": explanation,
            "ev_src": ev_src, "ev_before": ev_before, "ev_after": ev_after, "thr_src": thr_src,
            "thr_tgt": thr_tgt, "tgt_val": [r.video_id for r in tgt_val_records], "integrity": integrity,
            "trained": trained}


def _experiment(cfg):
    o, post, evc = cfg["objective_3"], cfg["postprocessing"], cfg["event_evaluation"]
    src, tgt = o["source"], o["target"]
    if src == tgt:
        raise ValueError("objective_3.source and objective_3.target must be different datasets/scenes")
    fss = _feature_sets(o)
    d = objective_dirs(cfg, NAME)
    res = {fs: _run_feature_set(cfg, fs, d["metrics"] / fs, d["graphs"] / fs, d["predictions"] / fs)
           for fs in fss}
    primary = res[fss[0]]

    # top-level files: primary feature set (kept for compatibility) + all feature sets
    primary["df"].drop(columns=["feature_set"]).to_csv(d["metrics"] / "cross_scene_results.csv",
                                                       index=False, float_format="%.4f")
    all_df = pd.concat([r["df"] for r in res.values()], ignore_index=True)
    all_df.to_csv(d["metrics"] / "cross_scene_all_feature_sets.csv", index=False, float_format="%.4f")
    thr_all = pd.concat([r["cmp"].assign(feature_set=PRETTY.get(fs, fs)) for fs, r in res.items()],
                        ignore_index=True)
    thr_all = thr_all[["feature_set"] + [c for c in thr_all.columns if c != "feature_set"]]
    thr_all.to_csv(d["metrics"] / "threshold_comparison_all_feature_sets.csv", index=False, float_format="%.4f")

    # ---- reproduce the source-scene numbers of Objective 2 (read-only check) ------
    repro = {}
    for fs, r in res.items():
        f = output_dir(cfg, "metrics", "objective_2") / "per_config" / f"{fs}_metrics.csv"
        if not f.exists():
            repro[fs] = "Objective 2 metrics not found"
            continue
        o2 = pd.read_csv(f).iloc[0]
        ok = all(abs(float(o2[k]) - float(r["ev_src"].metrics[k])) <= 5e-5
                 for k in ("frame_auc", "frame_precision", "frame_recall", "frame_f1", "event_f1"))
        repro[fs] = "matches Objective 2" if ok else "DIFFERS from Objective 2"

    # ---- combined graph: AUC / FPR / F1 across scenes and thresholds ---------------
    plots.plot_grouped_bars(
        d["graphs"] / "cross_scene_feature_sets.png",
        [f"{src} AUC", f"{tgt} AUC", f"{tgt} F1 before", f"{tgt} F1 after", f"{tgt} FPR before",
         f"{tgt} FPR after"],
        {PRETTY.get(fs, fs): [r["ev_src"].metrics["frame_auc"], r["ev_before"].metrics["frame_auc"],
                              r["ev_before"].metrics["frame_f1"], r["ev_after"].metrics["frame_f1"],
                              r["ev_before"].metrics["frame_fpr"], r["ev_after"].metrics["frame_fpr"]]
         for fs, r in res.items()},
        f"Trained on {src}, tested on {tgt}: feature sets, before/after threshold recalibration")

    # ---- configuration snapshot ----------------------------------------------------
    save_json({"objective": NAME, "source": src, "target": tgt, "feature_sets": fss,
               "primary_feature_set": fss[0], "synthetic": any(is_synthetic(cfg, x) for x in (src, tgt)),
               "config_file": cfg.get("_config_path"), "seed": cfg["project"]["seed"],
               "objective_3": o, "preprocessing": cfg["preprocessing"], "appearance": cfg["appearance"],
               "motion": cfg["motion"], "model": cfg["model"], "postprocessing": post,
               "event_evaluation": evc, "dataset_settings": {src: cfg["datasets"][src], tgt: cfg["datasets"][tgt]},
               "model_integrity": {fs: r["integrity"] for fs, r in res.items()},
               "source_metrics_reproduce_objective_2": repro,
               "data_use": {"model_fit": f"{src} training split (fit videos) only",
                            "threshold_before": f"{src} held-out normal training videos",
                            "threshold_after": f"{tgt} training-split videos (normal by protocol), no labels",
                            "test_labels": "metrics only; threshold_tradeoff.csv is descriptive"}},
              d["metrics"] / "experiment_config.json")

    # ---- summary -------------------------------------------------------------------
    parts = [f"## Objective 3 - Cross-scene generalisation ({src} -> {tgt})\n\n{banner(cfg, [src, tgt])}"
             f"- Model trained on **{src}** normal training videos only and applied to **{tgt}** without "
             f"retraining: the {src} scaler, PCA and k-NN memory bank are reused unchanged (checkpoint "
             f"hashes identical before and after the run).\n"
             f"- Feature sets: {', '.join(PRETTY.get(f, f) for f in fss)} (primary: {PRETTY.get(fss[0], fss[0])}).\n"
             f"- Original threshold: {post['threshold_percentile']}th percentile of {src} normal-validation "
             f"scores. Recalibrated threshold (false-alarm reduction): same percentile of scores on "
             f"{len(primary['tgt_val'])} {tgt} *training* videos ({', '.join(primary['tgt_val'])}), "
             f"normal by protocol. {tgt} test labels are not used to choose any threshold.\n"
             f"- Events: min length {post['min_event_length']}, merge gap {post['merge_gap']}; "
             f"one-to-one greedy matching, TP if tIoU >= {evc['tiou_threshold']}.\n"
             f"- Source-scene rows reproduce Objective 2: "
             f"{', '.join(f'{PRETTY.get(k, k)}: {v}' for k, v in repro.items())}.\n"]
    for fs, r in res.items():
        show = r["df"][["setting", "threshold_from", "threshold", "frame_auc", "frame_precision", "frame_recall",
                        "frame_f1", "frame_fpr", "false_positive_frames", "false_alarms", "event_tp",
                        "event_fp", "event_fn", "event_precision", "event_recall", "event_f1"]]
        parts.append(f"### {PRETTY.get(fs, fs)}\n\n{to_md(show)}\n\n"
                     f"**Original vs recalibrated threshold on {tgt}**\n\n{to_md(r['cmp'])}\n\n"
                     f"**Interpretation (generated from the measured numbers)**\n\n{r['explanation']}\n\n"
                     f"**Threshold trade-off by calibration percentile** (descriptive: computed with {tgt} "
                     f"test labels AFTER the thresholds were fixed; not used for any choice)\n\n{to_md(r['tdf'])}\n")
    summary = "\n".join(parts)
    (d["metrics"] / "summary.md").write_text(summary, encoding="utf-8")
    logger.info("Objective 3 done -> %s", d["metrics"])
    print(summary)
    return primary["df"]


def run(cfg):
    set_seed(cfg["project"]["seed"])
    o = cfg["objective_3"]
    return run_guarded(cfg, NAME, [o["source"], o["target"]], lambda: _experiment(cfg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    setup_logging()
    run(load_config(ap.parse_args().config))
