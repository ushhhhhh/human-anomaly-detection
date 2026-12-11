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

from experiments.common import banner, objective_dirs, run_guarded, to_md  # noqa: E402
from src.data.dataset_loader import get_adapter  # noqa: E402
from src.data.preprocessing import iter_frames  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.evaluation.frame_metrics import frame_roc  # noqa: E402
from src.features.extract import expand_to_all_frames, extract_video_features  # noqa: E402
from src.features.motion import MotionExtractor, frame_difference, motion_feature_names  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold, process, score_videos  # noqa: E402
from src.training.train import train_model  # noqa: E402
from src.utils import load_config, logger, set_seed, setup_logging  # noqa: E402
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
    o, post = cfg["objective_2"], cfg["postprocessing"]
    ds = o["dataset"]
    d = objective_dirs(cfg, NAME)
    test_records = get_adapter(ds, cfg).test_videos()
    rows, evals, val_stats, tests = [], {}, {}, {}
    for fs in o["feature_sets"]:
        trained = train_model(cfg, ds, fs)
        test = score_videos(trained.model, test_records, cfg)
        thr = calibrate_threshold(trained.val_scores, post)
        ev = evaluate_scores(test, cfg, thr)
        evals[fs], tests[fs] = ev, test
        vs = np.concatenate([process(s, post) for s in trained.val_scores])
        val_stats[fs] = (vs.mean(), vs.std() or 1.0)
        dim = (trained.model.pca.n_components_ if trained.model.uses_appearance else 0) + \
              (trained.model.mot_scaler.n_features_in_ if trained.model.uses_motion else 0)
        rows.append({"feature_set": PRETTY.get(fs, fs), "feature_dim": dim, **ev.metrics})
    cols = ["feature_set", "feature_dim", "threshold", "frame_auc", "frame_precision", "frame_recall",
            "frame_f1", "frame_fpr", "event_tp", "event_fp", "event_fn", "event_precision",
            "event_recall", "event_f1"]
    df = pd.DataFrame(rows)[cols]
    df.to_csv(d["metrics"] / "feature_comparison.csv", index=False, float_format="%.4f")

    stats = _motion_feature_stats(tests[o["feature_sets"][0]], cfg)
    stats.to_csv(d["metrics"] / "motion_feature_separability.csv", index=False, float_format="%.5f")

    # ---- figures ------------------------------------------------------------------
    shown = [fs for fs in ("appearance", "appearance_motion", "motion") if fs in evals][:3]
    groups = ["Frame AUC", "Frame P", "Frame R", "Frame F1", "Event P", "Event R", "Event F1"]
    keys = ["frame_auc", "frame_precision", "frame_recall", "frame_f1", "event_precision",
            "event_recall", "event_f1"]
    plots.plot_grouped_bars(d["graphs"] / "appearance_vs_motion_metrics.png", groups,
                            {PRETTY[fs]: [evals[fs].metrics[k] for k in keys] for fs in shown},
                            f"{ds}: appearance-only vs appearance+motion features")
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
        for fs in [f for f in ("appearance", "appearance_motion") if f in evals]:
            mu, sd = val_stats[fs]
            sig[PRETTY[fs]] = (evals[fs].processed[v] - mu) / sd
        plots.plot_signal_vs_gt(d["graphs"] / f"scores_compare_{v}.png", v, sig, evals[shown[0]].gt_events[v],
                                "smoothed scores, standardised by normal-validation statistics",
                                "score (validation z-units)")

    show = df[["feature_set", "feature_dim", "frame_auc", "frame_precision", "frame_recall", "frame_f1",
               "event_precision", "event_recall", "event_f1"]]
    top = stats.reindex(stats.cohens_d.abs().sort_values(ascending=False).index).head(6) if len(stats) else stats
    m = cfg["motion"]
    summary = (f"## Objective 2 - Motion feature addition ({ds})\n\n{banner(cfg, [ds])}"
               f"- Appearance: ResNet-18 (ImageNet) 512-d -> StandardScaler -> PCA({cfg['model']['pca_components']})\n"
               f"- Motion: frame differencing on {m['resize']}x{m['resize']} blurred grayscale, "
               f"{m['grid_size']}x{m['grid_size']} grid energy + 4 global statistics "
               f"= {m['grid_size'] ** 2 + 4}-d, standardised on normal training frames\n"
               f"- Fusion: concatenation, each block scaled to unit training variance, motion weight "
               f"{cfg['model']['motion_weight']}; same k-NN scorer, smoothing and threshold protocol\n\n"
               f"### Comparison\n\n{to_md(show)}\n\n"
               f"### Most discriminative motion dimensions (Cohen's d, test frames)\n\n{to_md(top)}\n")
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
