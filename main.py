"""Human Anomaly Detection - command-line entry point.

    python main.py setup-datasets        create datasets/<NAME>/ folders + instructions
    python main.py check-datasets        which datasets are on disk?
    python main.py download-dataset --dataset ucsd_ped2   official archives (ucsd_ped1/2, avenue)
    python main.py verify-dataset --dataset ucsd_ped2     structural check of the files
    python main.py make-synthetic        generate the synthetic smoke-test clips
    python main.py train --dataset ucsd_ped2 [--feature-set appearance] [--force]
    python main.py infer --dataset ucsd_ped2 [--model-dataset ...] [--feature-set ...]
    python main.py objective1 | objective2 | objective3
    python main.py all                   run the three objectives + report
    python main.py report                collect results into <output_dir>/RESULTS.md

Global option: --config configs/config.yaml  (default)
               --config configs/synthetic.yaml   (smoke test, outputs_synthetic/)
"""
from __future__ import annotations

import argparse
import json
import sys

from src.utils import load_config, output_dir, resolve_path, set_seed, setup_logging

OBJECTIVES = ["objective_1", "objective_2", "objective_3"]


def cmd_setup(cfg, _):
    from src.data.dataset_loader import setup_dataset_dirs
    for p in setup_dataset_dirs(cfg):
        print(f"  {p}  (see README.md inside)")


def cmd_check(cfg, _):
    from src.data.dataset_loader import dataset_status
    print(f"{'dataset':14s} {'available':10s} root")
    for r in dataset_status(cfg):
        print(f"{r['dataset']:14s} {'YES' if r['available'] else 'no':10s} {r['root']}")
    print("\nMissing datasets: run `python main.py setup-datasets` and read datasets/<NAME>/README.md")


def cmd_download(cfg, a):
    from src.data.download import download_dataset
    print(f"  extracted to {download_dataset(cfg, a.dataset, keep_archive=not a.delete_archive)}")


def cmd_verify(cfg, a):
    from src.data.verify import verify_and_save
    rep = verify_and_save(cfg, a.dataset)
    print(f"{a.dataset}: {'PASS' if rep.get('ok') else 'FAIL'}")
    for p in rep.get("problems", []):
        print(f"  problem: {p}")
    for n in rep.get("notes", []):
        print(f"  note: {n}")
    print(f"  report: {output_dir(cfg, 'metrics', 'dataset_verification') / (a.dataset + '.md')}")
    if not rep.get("ok"):
        return 1


def cmd_synthetic(cfg, _):
    from src.data.synthetic import generate
    for p in generate(resolve_path("datasets/_synthetic"), seed=cfg["project"]["seed"]):
        print(f"  generated {p}")
    print("SYNTHETIC smoke-test data only. Run: python main.py --config configs/synthetic.yaml all")


def cmd_train(cfg, a):
    from src.training.train import train_model
    train_model(cfg, a.dataset, a.feature_set, a.force)


def cmd_infer(cfg, a):
    from src.inference import run_inference
    run_inference(cfg, a.dataset, a.feature_set, a.model_dataset)


def _objective(n):
    def run(cfg, _):
        import importlib
        importlib.import_module(f"experiments.objective_{n}.run_objective_{n}").run(cfg)
    return run


def cmd_report(cfg, _):
    md = output_dir(cfg, "metrics")
    parts = ["# Experimental results\n",
             f"Generated from `{cfg.get('_config_path')}`. Every number below was produced by the code in "
             "this repository; objectives whose datasets are missing are marked PENDING.\n"]
    for name in OBJECTIVES:
        status_f, summ_f = md / name / "STATUS.json", md / name / "summary.md"
        if not status_f.exists():
            parts.append(f"## {name}: NOT RUN\n\nRun `python main.py {name.replace('_', '')}`.\n")
            continue
        st = json.loads(status_f.read_text(encoding="utf-8"))
        parts.append(f"<!-- status: {st['status']} at {st['timestamp']} -->\n")
        parts.append(summ_f.read_text(encoding="utf-8") if summ_f.exists() else f"## {name}: {st['status']}\n")
        if (md / name / "analysis.md").exists():
            parts.append(f"Detailed analysis: [metrics/{name}/analysis.md](metrics/{name}/analysis.md)\n")
        g = output_dir(cfg, "graphs", name)
        imgs = sorted(p.relative_to(g).as_posix() for p in g.rglob("*.png"))
        if imgs:
            parts.append("Figures: " + ", ".join(f"[{i}](graphs/{name}/{i})" for i in imgs) + "\n")
    out = output_dir(cfg) / "RESULTS.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Report written to {out}")


def cmd_all(cfg, a):
    for n in (1, 2, 3):
        _objective(n)(cfg, a)
    cmd_report(cfg, a)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup-datasets").set_defaults(fn=cmd_setup)
    sub.add_parser("check-datasets").set_defaults(fn=cmd_check)
    sub.add_parser("make-synthetic").set_defaults(fn=cmd_synthetic)
    p = sub.add_parser("download-dataset"); p.set_defaults(fn=cmd_download)
    p.add_argument("--dataset", required=True, choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    p.add_argument("--delete-archive", action="store_true")
    p = sub.add_parser("verify-dataset"); p.set_defaults(fn=cmd_verify)
    p.add_argument("--dataset", required=True, choices=["ucsd_ped1", "ucsd_ped2", "avenue"])
    fs_choices = ["appearance", "motion", "appearance_motion"]
    p = sub.add_parser("train"); p.set_defaults(fn=cmd_train)
    p.add_argument("--dataset", required=True); p.add_argument("--feature-set", default="appearance", choices=fs_choices)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("infer"); p.set_defaults(fn=cmd_infer)
    p.add_argument("--dataset", required=True); p.add_argument("--model-dataset", default=None)
    p.add_argument("--feature-set", default="appearance", choices=fs_choices)
    for n in (1, 2, 3):
        sub.add_parser(f"objective{n}").set_defaults(fn=_objective(n))
    sub.add_parser("all").set_defaults(fn=cmd_all)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    return args.fn(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
