"""ShanghaiTech per-scene experiment: normal reference clips vs the within-video rule, plus a hybrid rule.

The pre-registered design and acceptance criteria are in
outputs/shanghaitech_scene_reference_2026-12-19/acceptance_criteria.md. This script implements that design
and evaluates the criteria automatically from the saved numbers. It does not change any production setting.

Per scene (13 camera scenes) and per seed (5 seeds):
  * reference = n = 8 normal TRAINING clips of that scene (all of them if fewer), chosen with the seed;
  * split_train_val: fit clips build the memory bank; calibration clips (about 20 %) set the threshold;
  * threshold = 99th percentile of smoothed calibration scores (no test label);
  * the fit-only model scores the scene's TEST clips;
  * within-video rule: each test clip's smoothed score z-scored against its own median/MAD, z >= 3.5;
  * hybrid rule: per frame min(smoothed score / threshold, z / 3.5) >= 1 (both rules must flag the frame).

Leakage checks are recorded for every run and must all pass. Test labels are read only for reporting.

    python experiments/shanghaitech_scene_reference/run_shanghaitech_scene.py
    options: --out DIR (default: the pre-registered output folder), --root DIR, --cache-dir DIR
Refuses to overwrite an existing results.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.data.dataset_loader import get_adapter, split_train_val  # noqa: E402
from src.evaluation.evaluate import evaluate_scores  # noqa: E402
from src.features.extract import extract_video_features  # noqa: E402
from src.models.anomaly_scorer import VideoScores, process, score_videos  # noqa: E402
from src.models.baseline import NormalityModel  # noqa: E402
from src.utils import PROJECT_ROOT, load_config, resolve_path, set_seed  # noqa: E402

FEATURE_SET = "appearance_motion"
N_REFERENCE = 8
SEEDS = [0, 1, 2, 3, 4]
CAL_FRACTION = 0.2
Z_THRESHOLD = 3.5
HYBRID_THRESHOLD = 1.0
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "shanghaitech_scene_reference_2026-12-19"
RULES = ("reference", "within_video", "hybrid")
METRICS = ("frame_auc", "frame_f1", "frame_fpr", "event_f1", "false_alarms")


def _fit(records, cfg):
    return NormalityModel.from_config(cfg, FEATURE_SET).fit([extract_video_features(r, cfg) for r in records])


def _z_arrays(raw_scores, post):
    """Smoothed scores and within-video z for each video (z uses that video's own median and MAD)."""
    out = []
    for raw in raw_scores:
        sm = process(raw, post)
        med = float(np.median(sm))
        mad = float(np.median(np.abs(sm - med))) * 1.4826
        mad = mad if mad > 1e-9 else float(np.std(sm)) or 1e-9
        out.append((sm, (sm - med) / mad))
    return out


def run_scene_seed(scene, train_s, test_s, seed, cfg, post, n_ref):
    order = list(range(len(train_s)))
    random.Random(seed).shuffle(order)
    ref = [train_s[i] for i in order[:min(n_ref, len(train_s))]]
    k_cal = max(1, round(CAL_FRACTION * len(ref)))
    fit, cal = split_train_val(ref, CAL_FRACTION, seed, n_val=k_cal)

    # ---- leakage checks: nothing about the test clips may reach the model or the threshold
    test_ids = {r.video_id for r in test_s}
    fit_ids = {r.video_id for r in fit}
    cal_ids = {r.video_id for r in cal}
    leak = {"test_disjoint_from_reference": test_ids.isdisjoint(fit_ids | cal_ids),
            "fit_disjoint_from_calibration": fit_ids.isdisjoint(cal_ids),
            "all_clips_from_training_split": all(r.split == "train" for r in ref),
            "all_clips_same_scene": all(r.scene == scene for r in ref)}

    set_seed(seed)
    model = _fit(fit, cfg)
    cal_sm = [process(v.raw, post) for v in score_videos(model, cal, cfg)]
    thr = float(np.percentile(np.concatenate(cal_sm), post["threshold_percentile"]))   # calibration only

    test_scores = score_videos(model, test_s, cfg)            # test labels attached, not read here
    raws = [v.raw for v in test_scores]
    labels = [v.labels for v in test_scores]
    recs = [v.record for v in test_scores]
    za = _z_arrays(raws, post)

    ref_raw = [sm for sm, _ in za]
    z_raw = [z for _, z in za]
    hyb_raw = [np.minimum(sm / thr, z / Z_THRESHOLD) for sm, z in za]

    def ev(raw_list, thr_value, smoothing):
        vs = [VideoScores(rec, np.asarray(r, dtype=np.float64), lab)
              for rec, r, lab in zip(recs, raw_list, labels)]
        m = evaluate_scores(vs, cfg, thr_value, smoothing=smoothing).metrics
        return {k: m[k] for k in METRICS}

    result = {"scene": scene, "seed": seed, "threshold": thr,
              "reference_clips": sorted(r.video_id for r in ref),
              "fit_clips": sorted(fit_ids), "calibration_clips": sorted(cal_ids),
              "test_clips": sorted(test_ids), "leakage_checks": leak,
              "reference": ev(ref_raw, thr, "none"),          # smoothed already; no second smoothing
              "within_video": ev(z_raw, Z_THRESHOLD, "none"),
              "hybrid": ev(hyb_raw, HYBRID_THRESHOLD, "none")}
    return result


def _mean_over(rows, rule, metric, scenes):
    return float(np.mean([np.mean([r[rule][metric] for r in rows if r["scene"] == s]) for s in scenes]))


def evaluate_criteria(rows, scenes):
    """Compute A1-A5 and H1-H3 from the saved runs. Returns a dict of values and pass/fail."""
    per_scene = {s: {rule: {m: float(np.mean([r[rule][m] for r in rows if r["scene"] == s]))
                            for m in METRICS} for rule in RULES} for s in scenes}
    total_fa = {rule: float(sum(per_scene[s][rule]["false_alarms"] for s in scenes)) for rule in RULES}
    auc_wins = sum(per_scene[s]["reference"]["frame_auc"] > per_scene[s]["within_video"]["frame_auc"] for s in scenes)
    seed_range_auc = float(np.mean([np.ptp([r["reference"]["frame_auc"] for r in rows if r["scene"] == s])
                                    for s in scenes]))
    leak_ok = all(all(r["leakage_checks"].values()) for r in rows)
    v = {rule: {m: _mean_over(rows, rule, m, scenes) for m in METRICS} for rule in RULES}
    crit = {
        "A1_discrimination": (v["reference"]["frame_auc"] >= v["within_video"]["frame_auc"] + 0.02 and auc_wins >= 9,
                              f"AUC {v['reference']['frame_auc']:.3f} vs {v['within_video']['frame_auc']:.3f}; "
                              f"reference higher in {auc_wins}/{len(scenes)} scenes"),
        "A2_event_f1": (v["reference"]["event_f1"] >= v["within_video"]["event_f1"],
                        f"event F1 {v['reference']['event_f1']:.3f} vs {v['within_video']['event_f1']:.3f}"),
        "A3_false_positives": (v["reference"]["frame_fpr"] <= v["within_video"]["frame_fpr"] + 0.05
                               and total_fa["reference"] <= 1.5 * total_fa["within_video"],
                               f"FPR {v['reference']['frame_fpr']:.3f} vs {v['within_video']['frame_fpr']:.3f}; "
                               f"false-alarm events {total_fa['reference']:.1f} vs {total_fa['within_video']:.1f}"),
        "A4_stability": (seed_range_auc <= 0.10, f"mean seed range of frame AUC {seed_range_auc:.3f}"),
        "A5_leakage": (leak_ok, "all leakage checks passed in every run" if leak_ok else "a leakage check FAILED"),
    }
    hyb = {
        "H1_hybrid_fpr": (v["hybrid"]["frame_fpr"] <= v["within_video"]["frame_fpr"] + 0.02,
                          f"hybrid FPR {v['hybrid']['frame_fpr']:.3f} vs {v['within_video']['frame_fpr']:.3f}"),
        "H2_hybrid_detection": (v["hybrid"]["frame_f1"] >= v["within_video"]["frame_f1"]
                                and v["hybrid"]["event_f1"] >= v["within_video"]["event_f1"],
                                f"frame F1 {v['hybrid']['frame_f1']:.3f} vs {v['within_video']['frame_f1']:.3f}; "
                                f"event F1 {v['hybrid']['event_f1']:.3f} vs {v['within_video']['event_f1']:.3f}"),
        "H3_hybrid_false_alarms": (total_fa["hybrid"] <= total_fa["within_video"],
                                   f"false-alarm events {total_fa['hybrid']:.1f} vs {total_fa['within_video']:.1f}"),
    }
    return {"means_over_scenes": v, "total_false_alarm_events": total_fa, "per_scene": per_scene,
            "primary_criteria": crit, "primary_met": all(ok for ok, _ in crit.values()),
            "hybrid_criteria": hyb, "hybrid_met": all(ok for ok, _ in hyb.values())}


def write_report(out: Path, summary: dict, scenes, skipped):
    lines = ["# ShanghaiTech per-scene reference clips: results", "",
             "Pre-registered design and criteria: acceptance_criteria.md (written before any data was used).",
             f"Reference = {N_REFERENCE} normal training clips per scene; seeds {SEEDS}; calibration = 20 %; "
             "threshold = 99th percentile of smoothed calibration scores.", "",
             "## Means over scenes (each scene averaged over seeds first)", "",
             "| rule | frame AUC | frame F1 | frame FPR | event F1 @0.5 | false-alarm events (total) |",
             "|---|---|---|---|---|---|"]
    for rule in RULES:
        m = summary["means_over_scenes"][rule]
        lines.append(f"| {rule} | {m['frame_auc']:.3f} | {m['frame_f1']:.3f} | {m['frame_fpr']:.3f} | "
                     f"{m['event_f1']:.3f} | {summary['total_false_alarm_events'][rule]:.1f} |")
    lines += ["", "## Per scene (mean over seeds)", "",
              "| scene | rule | frame AUC | frame F1 | frame FPR | event F1 | false-alarm events |",
              "|---|---|---|---|---|---|---|"]
    for s in scenes:
        for rule in RULES:
            m = summary["per_scene"][s][rule]
            lines.append(f"| {s} | {rule} | {m['frame_auc']:.3f} | {m['frame_f1']:.3f} | {m['frame_fpr']:.3f} | "
                         f"{m['event_f1']:.3f} | {m['false_alarms']:.1f} |")
    lines += ["", "## Primary criteria (reference clips vs within-video)", ""]
    for k, (ok, detail) in summary["primary_criteria"].items():
        lines.append(f"- {k}: {'MET' if ok else 'NOT MET'} - {detail}")
    lines += [f"", f"**Primary criteria met: {'YES' if summary['primary_met'] else 'NO'}**", "",
              "## Hybrid criteria (secondary)", ""]
    for k, (ok, detail) in summary["hybrid_criteria"].items():
        lines.append(f"- {k}: {'MET' if ok else 'NOT MET'} - {detail}")
    lines += [f"", f"**Hybrid criteria met: {'YES' if summary['hybrid_met'] else 'NO'}**", ""]
    if skipped:
        lines += ["## Skipped scenes", ""] + [f"- {s}: {why}" for s, why in skipped] + [""]
    lines += ["Production anomaly rule: unchanged. Meeting the criteria would not change it; that needs approval."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--root", default=None, help="ShanghaiTech root (default: configs/config.yaml)")
    ap.add_argument("--cache-dir", default=None, help="feature cache folder (default: configs/config.yaml)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if (out / "results.json").exists():
        raise SystemExit(f"Refusing to overwrite existing results: {out / 'results.json'}")
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    if args.root:
        cfg["datasets"]["shanghaitech"]["root"] = args.root
    if args.cache_dir:
        cfg["project"]["cache_dir"] = args.cache_dir
    post = cfg["postprocessing"]
    adapter = get_adapter("shanghaitech", cfg)
    if not adapter.is_available():
        raise SystemExit(
            f"ShanghaiTech dataset not found under: {adapter.root}\n"
            "Nothing was run and no results were written.\n"
            "Download shanghaitech.tar.gz from https://svip-lab.github.io/dataset/campus_dataset.html,\n"
            "extract it so that training/videos/ (or training/frames/), testing/frames/ and\n"
            "testing/test_frame_mask/ exist under that folder, or pass --root DIR.\n"
            "See TEAMMATE_SETUP.md (section 'ShanghaiTech') for the full steps.")
    train, test = adapter.train_videos(), adapter.test_videos()
    scenes = sorted({r.scene for r in test})
    rows, skipped = [], []
    for scene in scenes:
        tr_s = [r for r in train if r.scene == scene]
        te_s = [r for r in test if r.scene == scene]
        if len(tr_s) < 2 or not te_s:
            skipped.append((scene, f"{len(tr_s)} training and {len(te_s)} test clips"))
            continue
        for seed in SEEDS:
            r = run_scene_seed(scene, tr_s, te_s, seed, cfg, post, N_REFERENCE)
            rows.append(r)
            print(f"scene {scene} seed {seed}: thr={r['threshold']:.3f} "
                  f"AUC ref={r['reference']['frame_auc']:.3f} z={r['within_video']['frame_auc']:.3f} "
                  f"hyb={r['hybrid']['frame_auc']:.3f}", flush=True)
    kept = [s for s in scenes if any(r["scene"] == s for r in rows)]
    summary = evaluate_criteria(rows, kept)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.json", "w", encoding="utf-8") as fh:
        json.dump({"design": {"feature_set": FEATURE_SET, "n_reference": N_REFERENCE, "seeds": SEEDS,
                              "cal_fraction": CAL_FRACTION, "z_threshold": Z_THRESHOLD,
                              "hybrid_threshold": HYBRID_THRESHOLD, "frame_stride": cfg["datasets"]["shanghaitech"]["frame_stride"]},
                   "scenes": kept, "skipped": skipped, "runs": rows, "summary": summary}, fh, indent=1, default=float)
    write_report(out, summary, kept, skipped)
    print(f"Wrote {out / 'results.json'} and report.md; primary criteria met: {summary['primary_met']}; "
          f"hybrid criteria met: {summary['hybrid_met']}")


if __name__ == "__main__":
    main()
