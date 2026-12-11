"""Helpers shared by the three experiment scripts."""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # allow `python experiments/objective_1/run_objective_1.py`
    sys.path.insert(0, str(ROOT))

from src.data.dataset_loader import get_adapter  # noqa: E402
from src.utils import DatasetUnavailable, logger, output_dir, resolve_path, save_json  # noqa: E402


def objective_dirs(cfg: dict, name: str) -> dict[str, Path]:
    return {k: output_dir(cfg, k, name) for k in ("metrics", "graphs", "predictions")}


def is_synthetic(cfg: dict, dataset: str) -> bool:
    return "_synthetic" in str(resolve_path(cfg["datasets"][dataset]["root"]))


def write_status(cfg, name, status, datasets, message=""):
    synthetic = any(is_synthetic(cfg, d) for d in datasets)
    save_json({"objective": name, "status": status, "datasets": datasets,
               "synthetic_smoke_test": synthetic, "message": message,
               "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
               "config": cfg.get("_config_path")},
              output_dir(cfg, "metrics", name) / "STATUS.json")


def check_available(cfg, datasets: list[str]) -> None:
    missing = [get_adapter(d, cfg).missing_message() for d in datasets
               if not get_adapter(d, cfg).is_available()]
    if missing:
        raise DatasetUnavailable("\n\n".join(missing))


def run_guarded(cfg, name, datasets, fn):
    """Run an experiment; if a dataset is missing, record PENDING instead of failing."""
    try:
        check_available(cfg, datasets)
        result = fn()
        write_status(cfg, name, "completed", datasets)
        return result
    except DatasetUnavailable as exc:
        logger.warning("%s PENDING - dataset not available:\n%s", name, exc)
        write_status(cfg, name, "pending", datasets, str(exc))
        (output_dir(cfg, "metrics", name) / "summary.md").write_text(
            f"## {name}: PENDING\n\nRequired dataset(s) not found, so no results were produced.\n\n"
            f"```\n{exc}\n```\n", encoding="utf-8")
        return None


def to_md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """DataFrame -> GitHub markdown table (no extra dependency)."""
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, float):
            return "n/a" if v != v else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def banner(cfg, datasets) -> str:
    if any(is_synthetic(cfg, d) for d in datasets):
        return ("> **SYNTHETIC SMOKE TEST** - these numbers come from procedurally generated clips and "
                "only show that the pipeline runs end-to-end. They are NOT experimental results.\n\n")
    return ""
