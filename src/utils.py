"""Shared helpers: configuration loading, seeding, paths and logging."""
from __future__ import annotations

import copy
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("had")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load a YAML config. A config may contain `base: other.yaml` to inherit
    from another file in the same folder (used by configs/synthetic.yaml)."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base_name = cfg.pop("base", None)
    if base_name:
        cfg = _deep_merge(load_config(path.parent / base_name), cfg)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Paths in the config are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def output_dir(cfg: dict, *parts: str) -> Path:
    d = resolve_path(cfg["project"]["output_dir"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch is only needed for appearance features
        pass


def get_device(cfg: dict) -> str:
    import torch
    want = cfg["project"].get("device", "auto")
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available - falling back to CPU")
        return "cpu"
    return want


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


class DatasetUnavailable(RuntimeError):
    """Raised when an experiment needs a dataset that is not on disk."""
