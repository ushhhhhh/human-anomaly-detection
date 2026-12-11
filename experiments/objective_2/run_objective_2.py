"""OBJECTIVE 2 - Motion feature addition (frame differencing).

Experiment 2: appearance-only features versus appearance-plus-motion
features (and motion-only as an ablation), with the SAME normality model,
threshold protocol and evaluation.

    python main.py objective2                    (or)
    python experiments/objective_2/run_objective_2.py [--config ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.common import banner, is_synthetic, objective_dirs, run_guarded, to_md  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.data.preprocessing import iter_frames  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.frame_metrics import frame_roc  # noqa: E402
from src.features.extract import expand_to_all_frames, extract_video_features  # noqa: E402
from src.features.motion import MotionExtractor, frame_difference, motion_feature_names  # noqa: E402
from src.models.anomaly_scorer import VideoScores, calibrate_threshold, process, score_videos  # noqa: E402
from src.training.train import train_model  # noqa: E402
from src.utils import load_config, logger, output_dir, save_json, set_seed, setup_logging  # noqa: E402
from src.visualization import plots  # noqa: E402

NAME = "objective_2"
PRETTY = {"appearance": "appearance only", "appearance_motion": "appearance + motion",
          "motion": "motion only (ablation)"}


def _motion_feature_stats(test, cfg) -> pd.DataFrame:
    """How well does each motion dimension separate normal and abnormal frames?
    Cohen's d = (mean_abn - mean_norm) / pooled std (descriptive analysis)."""
    names = motion_feature_names(cfg["motion"]["grid_size"])
    norm, abn = [], []
    for r in test:
        if r.labels is None:
            continue
        f = extract_video_features(r.record, cfg)
        lab = r.labels[f["frame_indices"]]
        norm.append(f["motion"][lab == 0]); abn.append(f["motion"][lab == 1])
    N, A = np.concatenate(norm), np.concatenate(abn)
    rows = []
    for i, n in enumerate(names):
        if len(A) == 0:
            break
        sd = np.sqrt((N[:, i].var() + A[:, i].var()) / 2) or 1e-9
        rows.append({"feature": n, "mean_normal": N[:, i].mean(), "mean_abnormal": A[:, i].mean(),
                     "cohens_d": (A[:, i].mean() - N[:, i].mean()) / sd})
    return pd.DataFrame(rows)


def _motion_examples(test, cfg, labelled_events):
    """Pick one normal and one abnormal frame of an anomalous test video for the
    motion visualisation (the abnormal one = highest motion energy inside GT)."""
    mot = MotionExtractor.from_config(cfg)
    vid = next((r for r in test if r.labels is not None and r.labels.any()), None)
    if vid is None:
        return None, None
    f = extract_video_features(vid.record, cfg)
    energy = expand_to_all_frames(f["motion"][:, -4], f["frame_indices"], f["n_frames"])  # global mean
    lab = vid.labels
    t_abn = int(np.argmax(np.where(lab == 1, energy, -1)))
    t_norm = int(np.argmin(np.abs(energy - np.median(energy[lab == 0])) + 1e9 * (lab == 1)))
    want = {t_norm - 1, t_norm, t_abn - 1, t_abn}
    frames = {i: fr for i, fr in iter_frames(vid.record.source, max(want) + 1) if i in want}
    ex = []
    for cap, t in (("normal", t_norm), ("abnormal", t_abn)):
        t = max(t, 1)
        prev, cur = mot.prepare(frames[t - 1]), mot.prepare(frames[t])
        ex.append((f"{cap} (frame {t})", frames[t], frame_difference(prev, cur), mot(prev, cur)[:mot.grid ** 2]))
    return vid, (ex, energy)


def _experiment(cfg):
    o, post, evc = cfg["objective_2"], cfg["postprocessing"], cfg["event_evaluation"]
    ds = o["dataset"]
    d = objective_dirs(cfg, NAME)
    per_cfg = d["metrics"] / "per_config"
    per_cfg.mkdir(exist_ok=True)
    test_records = get_adapter(ds, cfg).test_videos()
    rows, evals, val_stats, tests, splits, trows = [], {}, {}, {}, {}, []
    for fs in o["feature_sets"]:
        trained = train_model(cfg, ds, fs)
        splits[fs] = {"fit_videos": list(trained.fit_videos), "val_videos": list(trained.val_videos),
                      "test_videos": [r.video_id for r in test_records],
                      "n_train_frames": int(trained.model.n_train_frames),
                      "memory_size": int(len(trained.model.memory))}
        test = score_videos(trained.model, test_records, cfg)
        # threshold from NORMAL validation scores only (same rule for every feature set)
        thr = calibrate_threshold(trained.val_scores, post)
        ev = evaluate_scores(test, cfg, thr)
        evals[fs], tests[fs] = ev, test
        vs = np.concatenate([process(s, post) for s in trained.val_scores])
        val_stats[fs] = (vs.mean(), vs.std() or 1.0)
        dim = (trained.model.pca.n_components_ if trained.model.uses_appearance else 0) + \
              (trained.model.mot_scaler.n_features_in_ if trained.model.uses_motion else 0)
        splits[fs]["feature_dim"] = int(dim)
        rows.append({"feature_set": PRETTY.get(fs, fs), "feature_dim": dim, **ev.metrics})
        # event metrics at every reported tIoU, same threshold and smoothing
        for t in evc["tiou_thresholds_report"]:
            m = evaluate_scores(test, cfg, thr, None, t).metrics
            trows.append({"feature_set": PRETTY.get(fs, fs), "tiou_threshold": t,
                          **{k: m[k] for k in ("event_tp", "event_fp", "event_fn", "event_precision",
                                               "event_recall", "event_f1")}})
        pd.DataFrame([{"feature_set": PRETTY.get(fs, fs), "feature_dim": dim, **ev.metrics}]).to_csv(
            per_cfg / f"{fs}_metrics.csv", index=False, float_format="%.4f")
        pd.DataFrame(ev.event_rows).to_csv(per_cfg / f"{fs}_event_matches.csv", index=False)
        pd.DataFrame([r for r in trows if r["feature_set"] == PRETTY.get(fs, fs)]).to_csv(
            per_cfg / f"{fs}_event_metrics_by_tiou.csv", index=False, float_format="%.4f")

    # ---- fairness check: identical split for every configuration ----------------
    ref = o["feature_sets"][0]
    same_split = all(splits[fs][k] == splits[ref][k] for fs in splits
                     for k in ("fit_videos", "val_videos", "test_videos"))
    if not same_split:
        raise RuntimeError(f"Feature sets were trained/evaluated on different splits: {splits}")
    tdf = pd.DataFrame(trows)
    tdf.to_csv(d["metrics"] / "event_metrics_by_tiou.csv", index=False, float_format="%.4f")
    cols = ["feature_set", "feature_dim", "threshold", "frame_auc", "frame_precision", "frame_recall",
            "frame_f1", "frame_fpr", "event_tp", "event_fp", "event_fn", "event_precision",
            "event_recall", "event_f1"]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(d["metrics"] / "feature_comparison.csv", index=False, float_format="%.4f")

    # ---- consolidated table: all metrics + event F1 at each tIoU ----------------
    wide = tdf.pivot(index="feature_set", columns="tiou_threshold", values="event_f1")
    wide.columns = [f"event_f1_tiou_{t}" for t in wide.columns]
    cons = df.merge(wide.reset_index(), on="feature_set", how="left")
    cons.to_csv(d["metrics"] / "consolidated_comparison.csv", index=False, float_format="%.4f")

    # ---- reference: flag EVERY test frame (no model) -----------------------------
    # Not a method - it shows what F1 a detector gets for free on this test set
    # (e.g. 82% of UCSD Ped2 test frames are anomalous). Uses no training data.
    flag_all = [VideoScores(r.record, np.ones(r.n_frames), r.labels) for r in tests[ref]]
    refrows = []
    for t in evc["tiou_thresholds_report"]:
        m = evaluate_scores(flag_all, cfg, 0.5, "none", t).metrics
        refrows.append({"reference": "flag every frame as anomalous", "tiou_threshold": t,
                        **{k: m[k] for k in ("frame_precision", "frame_recall", "frame_f1", "frame_fpr",
                                             "event_tp", "event_fp", "event_fn", "event_precision",
                                             "event_recall", "event_f1")}})
    refdf = pd.DataFrame(refrows)
    refdf.to_csv(d["metrics"] / "reference_flag_all_frames.csv", index=False, float_format="%.4f")
    anom_share = sum(int(r.labels.sum()) for r in flag_all if r.labels is not None) / \
        max(1, sum(len(r.labels) for r in flag_all if r.labels is not None))

    # ---- comparison with the Objective 1 baseline (read-only) --------------------
    o1_csv = output_dir(cfg, "metrics", "objective_1") / "frame_vs_event_metrics.csv"
    o1_cmp, o1_note = None, "Objective 1 results not found - comparison skipped."
    if o1_csv.exists():
        o1 = pd.read_csv(o1_csv)
        o1_row = o1[o1.variant.str.startswith("smoothed")]
        o1_row = (o1_row if len(o1_row) else o1).iloc[-1]
        keys = ["frame_auc", "frame_precision", "frame_recall", "frame_f1", "event_tp", "event_fp",
                "event_fn", "event_precision", "event_recall", "event_f1"]
        crows = [{"run": f"Objective 1 baseline ({o1_row['variant']})",
                  **{k: float(o1_row[k]) for k in keys}}]
        for _, r in df.iterrows():
            crows.append({"run": f"Objective 2: {r.feature_set}", **{k: float(r[k]) for k in keys}})
        o1_cmp = pd.DataFrame(crows)
        for k in ("frame_auc", "frame_f1", "event_f1"):
            o1_cmp[f"delta_{k}_vs_obj1"] = o1_cmp[k] - float(o1_row[k])
        o1_cmp.to_csv(d["metrics"] / "comparison_with_objective_1.csv", index=False, float_format="%.4f")
        app = df[df.feature_set == PRETTY["appearance"]]
        reproduced = len(app) and all(abs(float(app.iloc[0][k]) - float(o1_row[k])) <= 5e-5 for k in keys)  # CSV is rounded to 4 dp
        o1_note = ("The appearance-only run reproduces the Objective 1 smoothed baseline exactly "
                   "(same checkpoint, threshold and evaluation)." if reproduced else
                   "WARNING: the appearance-only run does NOT match the Objective 1 baseline - check "
                   "that the configuration has not changed since Objective 1 was run.")

    # ---- experiment configuration snapshot ---------------------------------------
    save_json({"objective": NAME, "dataset": ds,
               "dataset_root": cfg["datasets"][ds]["root"], "synthetic": is_synthetic(cfg, ds),
               "config_file": cfg.get("_config_path"), "seed": cfg["project"]["seed"],
               "feature_sets": o["feature_sets"], "preprocessing": cfg["preprocessing"],
               "appearance": cfg["appearance"], "motion": cfg["motion"], "model": cfg["model"],
               "postprocessing": cfg["postprocessing"], "event_evaluation": evc,
               "dataset_settings": cfg["datasets"][ds], "splits": splits, "identical_split": same_split,
               "differences_between_configs": {
                   "appearance": "ResNet-18 512-d -> StandardScaler -> PCA; motion block unused",
                   "appearance_motion": "appearance block (as above) concatenated with standardised "
                                        "motion block; each block normalised to unit total training variance",
                   "motion": "standardised motion block only; no CNN, no PCA"}},
              d["metrics"] / "experiment_config.json")

    stats = _motion_feature_stats(tests[o["feature_sets"][0]], cfg)
    stats.to_csv(d["metrics"] / "motion_feature_separability.csv", index=False, float_format="%.5f")

    # ---- figures ------------------------------------------------------------------
    shown = [fs for fs in ("appearance", "appearance_motion", "motion") if fs in evals][:3]
    groups = ["Frame AUC", "Frame P", "Frame R", "Frame F1", "Event P", "Event R", "Event F1"]
    keys = ["frame_auc", "frame_precision", "frame_recall", "frame_f1", "event_precision",
            "event_recall", "event_f1"]
    plots.plot_grouped_bars(d["graphs"] / "appearance_vs_motion_metrics.png", groups,
                            {PRETTY[fs]: [evals[fs].metrics[k] for k in keys] for fs in shown},
                            f"{ds}: appearance-only vs appearance+motion vs motion-only")
    plots.plot_grouped_bars(d["graphs"] / "event_f1_by_tiou.png",
                            [str(t) for t in evc["tiou_thresholds_report"]],
                            {PRETTY[fs]: list(tdf[tdf.feature_set == PRETTY[fs]].event_f1) for fs in shown},
                            f"{ds}: event-level F1 at different tIoU thresholds by feature set", "event F1")
    roc = {}
    for fs in shown:
        lab = [r for r in tests[fs] if r.labels is not None]
        c = frame_roc([evals[fs].processed[r.video_id] for r in lab], [r.labels for r in lab])
        if c:
            roc[PRETTY[fs]] = (c[0], c[1], evals[fs].metrics["frame_auc"])
    if roc:
        plots.plot_roc(d["graphs"] / "roc_feature_sets.png", roc, f"{ds}: frame-level ROC by feature set")

    vid, ex = _motion_examples(tests[o["feature_sets"][0]], cfg, None)
    if vid is not None:
        examples, energy = ex
        plots.plot_motion_examples(d["graphs"] / "motion_feature_examples.png", examples,
                                   cfg["motion"]["grid_size"], f"{ds} {vid.video_id}: frame-difference motion feature")
        plots.plot_signal_vs_gt(d["graphs"] / f"motion_energy_{vid.video_id}.png", vid.video_id,
                                {"mean |frame difference|": energy}, evals[shown[0]].gt_events[vid.video_id],
                                "global motion energy over time", "motion energy")
    lab_vids = [r.video_id for r in tests[shown[0]] if r.labels is not None and r.labels.any()]
    for v in lab_vids[: o["num_plot_videos"]]:
        sig = {}
        for fs in shown:
            mu, sd = val_stats[fs]
            sig[PRETTY[fs]] = (evals[fs].processed[v] - mu) / sd
        plots.plot_signal_vs_gt(d["graphs"] / f"scores_compare_{v}.png", v, sig, evals[shown[0]].gt_events[v],
                                "smoothed scores, standardised by normal-validation statistics",
                                "score (validation z-units)")

    show = df[["feature_set", "feature_dim", "threshold", "frame_auc", "frame_precision", "frame_recall",
               "frame_f1", "frame_fpr", "event_tp", "event_fp", "event_fn", "event_precision", "event_recall",
               "event_f1"]]
    tshow = cons[["feature_set"] + [c for c in cons.columns if c.startswith("event_f1_tiou_")]]
    sp = splits[ref]
    top = stats.reindex(stats.cohens_d.abs().sort_values(ascending=False).index).head(6) if len(stats) else stats
    m = cfg["motion"]
    summary = (f"## Objective 2 - Motion feature addition ({ds})\n\n{banner(cfg, [ds])}"
               f"- Appearance: ResNet-18 (ImageNet) 512-d -> StandardScaler -> PCA({cfg['model']['pca_components']})\n"
               f"- Motion: frame differencing on {m['resize']}x{m['resize']} blurred grayscale, "
               f"{m['grid_size']}x{m['grid_size']} grid energy + 4 global statistics "
               f"= {m['grid_size'] ** 2 + 4}-d, standardised on normal training frames\n"
               f"- Fusion: concatenation, each block scaled to unit training variance, motion weight "
               f"{cfg['model']['motion_weight']}; same k-NN scorer, smoothing and threshold protocol\n\n"
               f"- Split (identical for all three feature sets: {same_split}): fit on {len(sp['fit_videos'])} "
               f"normal training clips {sp['fit_videos']}; threshold from {len(sp['val_videos'])} held-out "
               f"normal training clips {sp['val_videos']}; evaluated on {len(sp['test_videos'])} test clips\n"
               f"- Threshold: {post['threshold_percentile']}th percentile of smoothed normal-validation "
               f"scores ({post['smoothing']}, w={post['smoothing_window']}), calibrated separately per "
               f"feature set because score scales differ; no test labels are used\n"
               f"- Events: min length {post['min_event_length']}, merge gap {post['merge_gap']}; "
               f"one-to-one greedy matching, TP if tIoU >= {evc['tiou_threshold']}\n\n"
               f"### Comparison (event metrics at tIoU >= {evc['tiou_threshold']})\n\n{to_md(show)}\n\n"
               f"### Event F1 by tIoU threshold\n\n{to_md(tshow)}\n\n"
               f"### Against the Objective 1 baseline\n\n{o1_note}\n\n"
               + (f"{to_md(o1_cmp[['run', 'frame_auc', 'frame_f1', 'event_f1', 'delta_frame_auc_vs_obj1', 'delta_frame_f1_vs_obj1', 'delta_event_f1_vs_obj1']])}\n\n"
                  if o1_cmp is not None else "")
               + f"### Reference: flag every frame as anomalous (no model)\n\n"
               f"{anom_share:.1%} of the labelled test frames are anomalous, so precision/recall/F1 reward "
               f"detectors that flag many frames. Frame AUC is the only threshold-free metric here; read "
               f"F1 gains together with frame_fpr.\n\n"
               f"{to_md(refdf[['tiou_threshold', 'frame_f1', 'frame_fpr', 'event_tp', 'event_fp', 'event_fn', 'event_f1']])}\n\n"
                              + f"### Most discriminative motion dimensions (Cohen's d, test frames)\n\n"
               f"Descriptive only: computed with test labels AFTER evaluation and not used for any "
               f"model, feature or threshold choice.\n\n{to_md(top)}\n")
    (d["metrics"] / "summary.md").write_text(summary, encoding="utf-8")
    logger.info("Objective 2 done -> %s", d["metrics"])
    print(summary)
    return df


def run(cfg):
    set_seed(cfg["project"]["seed"])
    return run_guarded(cfg, NAME, [cfg["objective_2"]["dataset"]], lambda: _experiment(cfg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    setup_logging()
    run(load_config(ap.parse_args().config))
