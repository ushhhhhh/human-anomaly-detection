"""Command-line entry point for the Avenue per-person experiment.

    python -m experiments.person_avenue.run_avenue check
    python -m experiments.person_avenue.run_avenue precheck     --run-dir <dir>   (no labels)
    python -m experiments.person_avenue.run_avenue features     --run-dir <dir>
    python -m experiments.person_avenue.run_avenue fit-freeze   --run-dir <dir>
    python -m experiments.person_avenue.run_avenue test         --run-dir <dir>
    python -m experiments.person_avenue.run_avenue all          (new run folder; precheck, features, fit-freeze, test)

Stage order is fixed, and it is the leakage safeguard:
  check -> precheck -> features -> fit-freeze (calibration clips only; writes thresholds.json) -> test
  (test reads labels only after thresholds are frozen; the metric reproduction check runs inside test).

Options: --storage local (default; paths from configs/config.yaml) or colab (paths from configs/colab.yaml).
Nothing here downloads data or weights. The first detector or ResNet call may download weights into the
torch cache if they are missing: that needs your approval first.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.annotations import labels_to_intervals  # noqa: E402
from src.data.dataset_loader import VideoRecord, _find_dir, _videos_in  # noqa: E402
from src.models.anomaly_scorer import calibrate_threshold  # noqa: E402
from src.models.baseline import NormalityModel  # noqa: E402
from src.utils import load_config, resolve_path  # noqa: E402

from . import app_rule, evaluate, features, graphs, masks, protocol  # noqa: E402
from .evaluate import RunGate, EvalClip  # noqa: E402

CONFIG = "configs/person_avenue.yaml"


# ----------------------------------------------------------------------------- config and paths
def load_experiment_config(config_path: str, storage: str) -> dict:
    cfg = load_config(config_path)
    if storage == "colab":
        colab = load_config("configs/colab.yaml")
        cfg["datasets"]["avenue"]["root"] = colab["datasets"]["avenue"]["root"]
        cfg["project"]["cache_dir"] = colab["project"]["cache_dir"]
        cfg["project"]["output_dir"] = colab["project"]["output_dir"]
    elif storage != "local":
        raise ValueError(f"unknown storage {storage!r}")
    protocol.validate_split()
    return cfg


def new_run_dir(cfg: dict) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return resolve_path(cfg["person_avenue"]["output_dir"]) / f"run_{stamp}"


def _avenue_dirs(cfg: dict):
    root = resolve_path(cfg["datasets"]["avenue"]["root"])
    tr, te, mk = _find_dir(root, "training_videos"), _find_dir(root, "testing_videos"), _find_dir(root, "testing_label_mask")
    return tr, te, mk


def clip_records(cfg: dict, split: str) -> list[VideoRecord]:
    """Video records WITHOUT labels. Labels are read only through the gate (see stage_test)."""
    tr, te, _ = _avenue_dirs(cfg)
    d = tr if split == "train" else te
    if d is None:
        raise FileNotFoundError(f"Avenue {split} videos not found under {cfg['datasets']['avenue']['root']}")
    recs = [VideoRecord("avenue", split, p.stem, p, annotation_type="none") for p in _videos_in(d)]
    want = protocol.TRAIN_IDS if split == "train" else protocol.TEST_IDS
    if [r.video_id for r in recs] != list(want):
        raise ValueError(f"expected {split} clips {want[0]}..{want[-1]} ({len(want)}), found {[r.video_id for r in recs]}")
    return recs


def mask_path(cfg: dict, key: str) -> Path:
    _, _, mk = _avenue_dirs(cfg)
    if mk is None:
        raise FileNotFoundError("testing_label_mask/ not found: stage ground_truth_demo.zip first (see the Avenue README)")
    vid = key.split("/")[1]
    return mk / f"{int(vid)}_label.mat"


def _model_paths(run_dir: Path) -> dict[str, Path]:
    out = {f"frame_{fs}": run_dir / "checkpoints" / f"frame_{fs}.pkl" for fs in evaluate.FRAME_SETS}
    out.update({f"person_{fs}": run_dir / "checkpoints" / f"person_{fs}.pkl" for fs in evaluate.FRAME_SETS})
    return out


# ----------------------------------------------------------------------------- stages
def stage_check(cfg: dict) -> dict:
    import cv2
    tr, te, mk = _avenue_dirs(cfg)
    info = {"train_videos": len(_videos_in(tr)) if tr else 0, "test_videos": len(_videos_in(te)) if te else 0,
            "label_mask_files": len(list(mk.glob("*_label.mat"))) if mk else 0,
            "split": {"fit": len(protocol.FIT_KEYS), "calibration": len(protocol.CALIBRATION_KEYS),
                      "test": len(protocol.TEST_KEYS)}}
    sizes = set()
    for p in _videos_in(te) if te else []:
        cap = cv2.VideoCapture(str(p))
        sizes.add((int(cap.get(3)), int(cap.get(4)), round(float(cap.get(5)), 2)))
        cap.release()
        break   # one header is enough to report the format; masks are checked after the gate
    info["video_format_sample"] = sorted(sizes)
    problems = []
    if info["train_videos"] != 16:
        problems.append(f"expected 16 training videos, found {info['train_videos']}")
    if info["test_videos"] != 21:
        problems.append(f"expected 21 testing videos, found {info['test_videos']}")
    if info["label_mask_files"] != 21:
        problems.append(f"expected 21 label masks, found {info['label_mask_files']} (stage ground_truth_demo.zip)")
    info["problems"] = problems
    return info


def _load_models(run_dir: Path) -> dict:
    paths = _model_paths(run_dir)
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"models missing; run the fit-freeze stage first: {missing}")
    return {k: NormalityModel.load(p)[0] for k, p in paths.items()}


def stage_features(cfg: dict, run_dir: Path) -> dict:
    gate = RunGate(run_dir)
    gate.log("stage_features_started")
    ped2 = NormalityModel.load(resolve_path(cfg["person_avenue"]["reference_checkpoints"]["appearance_motion"]))[0]
    counts = {}
    for split in ("train", "test"):
        recs = clip_records(cfg, split)
        for r in recs:
            features.whole_features(r, cfg)
            features.person_features(r, cfg)
            if split == "test":
                app_rule.cached_app_raw(r, cfg, ped2)
        counts[split] = len(recs)
    gate.log("stage_features_finished", clips=counts)
    return counts


def stage_fit_freeze(cfg: dict, run_dir: Path) -> dict:
    gate = RunGate(run_dir)
    if gate.threshold_path.exists():
        raise FileExistsError(f"{gate.threshold_path} already exists; start a new run folder")
    gate.log("stage_fit_freeze_started")
    recs = {r.video_id: r for r in clip_records(cfg, "train")}
    fit_recs = [recs[k.split("/")[1]] for k in protocol.FIT_KEYS]
    cal_recs = [recs[k.split("/")[1]] for k in protocol.CALIBRATION_KEYS]

    fit_whole = [features.whole_features(r, cfg) for r in fit_recs]
    fit_person = [features.person_features(r, cfg) for r in fit_recs]
    frame_models = evaluate.fit_frame_models(fit_whole, cfg)
    person_models = evaluate.fit_person_models(fit_person, cfg)
    ck = run_dir / "checkpoints"
    for name, model in {**{f"frame_{k}": v for k, v in frame_models.items()},
                        **{f"person_{k}": v for k, v in person_models.items()}}.items():
        model.save(ck / f"{name}.pkl", extra={"role": name, "fit_clips": list(protocol.FIT_KEYS)})

    cal_clips = {}
    for r in cal_recs:
        key = protocol.clip_key("train", r.video_id)
        whole = features.whole_features(r, cfg)
        pf = features.person_features(r, cfg)
        cal_clips[key] = {
            "whole_raw": {fs: evaluate.whole_raw(frame_models[fs], whole) for fs in evaluate.FRAME_SETS},
            "person_smooth": {fs: evaluate.person_series(pf, evaluate.person_raw(person_models[fs], pf), cfg)
                              .frame_max_smooth for fs in evaluate.FRAME_SETS},
        }
    thresholds = evaluate.calibration_thresholds(cal_clips, cfg)

    reference = {}
    for name, path in cfg["person_avenue"]["reference_checkpoints"].items():
        model, extra = NormalityModel.load(resolve_path(path))
        vals = [np.asarray(s, float) for s in extra["val_scores"]]
        reference[name] = float(calibrate_threshold(vals, cfg["postprocessing"]))
    thresholds["reference_ped2"] = reference

    body = gate.freeze(protocol.CALIBRATION_KEYS, thresholds)
    gate.log("stage_fit_freeze_finished", fit_clips=list(protocol.FIT_KEYS))
    return body


def _mask_stack_reader(cfg):
    return lambda key: masks.load_mask_stack(mask_path(cfg, key))


def stage_test(cfg: dict, run_dir: Path) -> dict:
    gate = RunGate(run_dir)
    frozen = gate.load_frozen()          # refuses to run without a valid frozen file
    models = _load_models(run_dir)
    ped2_am = NormalityModel.load(resolve_path(cfg["person_avenue"]["reference_checkpoints"]["appearance_motion"]))[0]
    ped2_ap = NormalityModel.load(resolve_path(cfg["person_avenue"]["reference_checkpoints"]["appearance"]))[0]
    exp = cfg["person_avenue"]
    acfg = exp["app_rule"]

    # 1. features and scores, no labels
    unlabelled = []
    for r in clip_records(cfg, "test"):
        key = protocol.clip_key("test", r.video_id)
        whole = features.whole_features(r, cfg)
        pf = features.person_features(r, cfg)
        if int(whole["n_frames"]) != int(pf["n_frames"]):
            raise ValueError(f"{key}: whole-frame and person decoders disagree on frame count")
        raw = {fs: evaluate.whole_raw(models[f"frame_{fs}"], whole) for fs in evaluate.FRAME_SETS}
        raw["ped2_appearance_motion"] = evaluate.whole_raw(ped2_am, whole)
        raw["ped2_appearance"] = evaluate.whole_raw(ped2_ap, whole)
        person = {fs: evaluate.person_series(pf, evaluate.person_raw(models[f"person_{fs}"], pf), cfg)
                  for fs in evaluate.FRAME_SETS}
        stride_app = app_rule.app_stride(pf["fps"], acfg["anomaly_fps"])
        sampled = app_rule.cached_app_raw(r, cfg, ped2_am)
        fps_sampled = pf["fps"] / stride_app
        if pf["n_frames"] < 10 * stride_app:
            raise ValueError(f"{key} is too short for the application rule")
        cal = app_rule.app_calibrate(sampled["idx"] / pf["fps"], sampled["raw"], fps_sampled, acfg)
        z_frames, app_events = app_rule.app_frame_outputs(sampled, cal, pf["n_frames"], stride_app)
        unlabelled.append({"key": key, "pf": pf, "n": pf["n_frames"], "fps": pf["fps"], "raw": raw,
                           "person": person, "grid": pf["sample_frames"], "stride": int(exp["sample_every_frames"]),
                           "app_z": z_frames, "app_events": app_events})

    # 2. labels: read through the gate, one clip at a time, after thresholds are frozen
    clips = []
    for u in unlabelled:
        stack = gate.open_test_labels([u["key"]], _mask_stack_reader(cfg))[u["key"]]
        if len(stack) != u["n"]:
            raise ValueError(f"{u['key']}: {len(stack)} masks but {u['n']} decoded frames")
        if stack.shape[1:] != (u["pf"]["height"], u["pf"]["width"]):
            raise ValueError(f"{u['key']}: mask shape {stack.shape[1:]} does not match the video")
        labels = masks.frame_flags(stack)
        coverage = masks.coverage_for_rows(stack, u["person"][evaluate.FRAME_SETS[0]].frames,
                                           u["person"][evaluate.FRAME_SETS[0]].boxes)
        for fs in evaluate.FRAME_SETS:
            evaluate.fill_coverage(u["person"][fs], coverage)
        del stack
        clips.append(EvalClip(key=u["key"], n_frames=u["n"], fps=u["fps"], labels=labels,
                              whole_raw=u["raw"], person=u["person"], grid=u["grid"], stride=u["stride"],
                              app_z=u["app_z"], app_events=u["app_events"]))

    # 3. reproduction gate, then the tables and graphs
    rep = evaluate.check_reproduction(frozen, clips, cfg)
    results = evaluate.evaluate_test(frozen, clips, cfg)
    write_report(run_dir, cfg, frozen, clips, rep, results)
    graph_files = graphs.table_graphs(run_dir, results)
    anomalous = [c for c in clips if c.labels.any()]
    if anomalous:
        c = anomalous[0]
        s = c.person[evaluate.FRAME_SETS[-1]]
        has = s.has_person
        graph_files.append(graphs.timeline_graph(
            run_dir, c.key, c.labels, process_series(c.whole_raw["appearance_motion"], cfg), s.sample_frames[has],
            s.frame_max_smooth[has], float(frozen["thresholds"]["whole_frame"]["appearance_motion"][
                _pkey_op(cfg)]),
            float(frozen["thresholds"]["per_person"]["appearance_motion"][_pkey_op(cfg)])))
    gate.log("stage_test_finished", clips=len(clips), graphs=[p.name for p in graph_files])
    return results


def _pkey_op(cfg: dict) -> str:
    return f"{float(cfg['person_avenue']['operating_percentile']):g}"


def process_series(raw: np.ndarray, cfg: dict) -> np.ndarray:
    from src.models.anomaly_scorer import process
    return process(raw, cfg["postprocessing"])


def stage_precheck(cfg: dict, run_dir: Path) -> dict:
    """Step 2 of the run: checks that read NO test labels.

    * the Ped2 checkpoints are present, and their full SHA-256 is recorded;
    * the appearance + motion threshold is recomputed from the checkpoint's own normal validation scores
      and compared with Objective 3's 1.578 (the value the research run used).
    The full metric reproduction (frame AUC, F1, FPR) needs test labels, so it runs in the test stage,
    after the thresholds are frozen. Its failure stops reporting in the same way.
    """
    import hashlib
    gate = RunGate(run_dir)
    gate.log("stage_precheck_started")          # no labels are read in this stage
    rep = cfg["person_avenue"]["reproduction"]
    report = {"checkpoints": {}}
    for name, path in cfg["person_avenue"]["reference_checkpoints"].items():
        p = resolve_path(path)
        if not p.is_file():
            raise FileNotFoundError(f"reference checkpoint missing: {p}")
        model, extra = NormalityModel.load(p)
        vals = [np.asarray(s, float) for s in extra["val_scores"]]
        thr = float(calibrate_threshold(vals, cfg["postprocessing"]))
        report["checkpoints"][name] = {
            "file": p.name, "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "feature_set": model.feature_set, "validation_videos": list(extra["val_videos"]),
            "validation_p99_threshold": round(thr, 4)}
    got = report["checkpoints"]["appearance_motion"]["validation_p99_threshold"]
    report["threshold_expected"] = float(rep["threshold"])
    report["threshold_ok"] = abs(got - float(rep["threshold"])) <= float(rep["threshold_tolerance"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "precheck.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    gate.log("stage_precheck_finished", threshold_ok=report["threshold_ok"])
    if not report["threshold_ok"]:
        raise evaluate.ReproductionError(
            f"Ped2 threshold from the checkpoint is {got}, Objective 3 used {rep['threshold']}. Stop here.")
    return report


# ----------------------------------------------------------------------------- reporting
def _md(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def write_report(run_dir: Path, cfg: dict, frozen: dict, clips, rep: dict, results: dict) -> None:
    run_dir = Path(run_dir)
    a_cols = ["variant", "frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr", "frame_fp",
              "event_f1@0.1", "event_f1@0.25", "event_f1@0.5", "event_f1@0.75", "threshold"]
    b_cols = ["variant", "frames", "frame_auc", "frame_precision", "frame_recall", "frame_f1", "frame_fpr",
              "event_f1@0.5", "false_alarm_events@0.5", "threshold"]
    c_cols = ["variant", "percentile", "threshold", "frame_recall", "frame_fpr", "frame_f1", "frame_fp",
              "event_f1@0.5", "false_alarms_per_normal_hour"]
    assoc_rows = [{"variant": fs, **v} for fs, v in results["association"].items()]
    n_frames = sum(c.n_frames for c in clips)
    anom = float(np.mean(np.concatenate([c.labels for c in clips])))
    events = sum(len(c.gt_events) for c in clips)
    sampled = sum(len(c.grid) for c in clips)
    has = sum(int(c.has_person.sum()) for c in clips)
    rows = sum(len(c.person[evaluate.FRAME_SETS[-1]].frames) for c in clips)
    lines = [
        "# Avenue per-person experiment: results",
        "",
        "EXPERIMENTAL. Not part of the application. Values are from one run and are not validated.",
        "",
        f"Frozen thresholds: {frozen['frozen_at']} (sha256 `{frozen['sha256'][:16]}...`). "
        f"Calibration clips: {', '.join(frozen['calibration_clips'])}. Fit clips: the other 12 training clips.",
        "",
        "## Step 0: reproduction of Objective 3 (must match, or nothing below is reported)",
        "",
        _md([{"check": k, "got": rep["row"].get(k) if k != "threshold" else round(rep["threshold"], 4),
              "expected": v} for k, v in rep["expected"].items()],
            ["check", "got", "expected"]),
        "",
        "## Table A: whole-frame scoring, every frame",
        "",
        _md(results["table_a"], a_cols),
        "",
        "## Table B: per-person scoring, sampled frames with at least one measurable person",
        "",
        "The same frames are used for every row. Whole-frame rows are the comparison on those frames.",
        "",
        _md(results["table_b"], b_cols),
        "",
        "## Association: anomaly-region overlap (NOT tracking accuracy)",
        "",
        "Anomalous sampled frames with a measurable person. A person covers the anomaly when its box holds at least "
        f"{cfg['person_avenue']['anomaly_cover']:.0%} of the anomaly pixels. Avenue masks do not say which person "
        "an anomaly belongs to, so this is not a measure of tracking or identity.",
        "",
        _md(assoc_rows, ["variant", "anomalous_samples", "with_measurable_person", "top_person_covers_anomaly",
                         "top_person_covers_and_flagged", "random_person_covers_anomaly_expected"]),
        "",
        "## Table C: threshold sensitivity (thresholds fixed from calibration; reported, not re-chosen)",
        "",
        _md(results["table_c"], c_cols),
        "",
        "## Table D: data checks",
        "",
        f"- Test clips: {len(clips)}; decoded frames: {n_frames}; anomalous frames: {anom:.1%}; "
        f"ground-truth events: {events}.",
        f"- Sampled frames (every {cfg['person_avenue']['sample_every_frames']}): {sampled}; "
        f"frames with a measurable person: {has} ({has / max(sampled, 1):.1%}); person rows: {rows}.",
        f"- Operating percentile: {cfg['person_avenue']['operating_percentile']}.",
        "",
        "## Limits",
        "",
        "- One dataset (CUHK Avenue), one run, no repeats, no confidence intervals.",
        "- Thresholds come from four normal training clips; the test set is never used to choose them.",
        "- The person detector is COCO-trained, and the anomaly-overlap test depends on it.",
        "- The application rule uses the Ped2 checkpoint, so it is not tuned to Avenue.",
        "",
    ]
    (run_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    import csv
    for name, rows_ in (("table_a", results["table_a"]), ("table_b", results["table_b"]),
                        ("table_c", results["table_c"])):
        keys = sorted({k for r in rows_ for k in r})
        with open(run_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_)
    (run_dir / "association.json").write_text(json.dumps(results["association"], indent=1), encoding="utf-8")
    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump({"person_avenue": cfg["person_avenue"], "postprocessing": cfg["postprocessing"]},
                       sort_keys=False), encoding="utf-8")
    manifest = {"created": dt.datetime.now().isoformat(timespec="seconds"),
                "thresholds_sha256": frozen["sha256"],
                "test_clips": [c.key for c in clips],
                "files": sorted(p.name for p in run_dir.iterdir() if p.is_file())}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "precheck", "features", "fit-freeze", "test", "all"])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--storage", default="local", choices=["local", "colab"])
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args(argv)

    cfg = load_experiment_config(a.config, a.storage)
    if a.stage == "check":
        info = stage_check(cfg)
        print(json.dumps(info, indent=1))
        return 1 if info["problems"] else 0
    if a.stage == "all" and a.run_dir is None:
        a.run_dir = str(new_run_dir(cfg))
    if a.run_dir is None:
        ap.error("--run-dir is required for this stage")
    run_dir = Path(a.run_dir)
    if a.stage in ("precheck", "all"):
        print("precheck:", stage_precheck(cfg, run_dir)["threshold_ok"])
    if a.stage in ("features", "all"):
        print("features:", stage_features(cfg, run_dir))
    if a.stage in ("fit-freeze", "all"):
        body = stage_fit_freeze(cfg, run_dir)
        print("frozen:", body["frozen_at"], body["sha256"][:16])
    if a.stage in ("test", "all"):
        stage_test(cfg, run_dir)
        print("results:", run_dir / "RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
