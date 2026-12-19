"""Graphs for one experiment run. Written only into the run folder's graphs/ subfolder."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _f(x) -> float:
    return float("nan") if x is None else float(x)


def _short(name: str) -> str:
    return name.replace("Per-person, ", "P: ").replace("Whole-frame, ", "W: ").replace(" (same frames)", "")


def table_graphs(run_dir: Path, results: dict) -> list[Path]:
    out = Path(run_dir) / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    written = []

    # Table A: frame F1 and event F1 at tIoU 0.5, every frame
    rows = results["table_a"]
    names = [_short(r["variant"]) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - 0.2, [_f(r["frame_f1"]) for r in rows], 0.4, label="frame F1")
    ax.bar(x + 0.2, [_f(r.get("event_f1@0.5")) for r in rows], 0.4, label="event F1 (tIoU 0.5)")
    ax.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Table A: whole-frame scoring on every test frame")
    ax.legend()
    fig.tight_layout()
    p = out / "table_a_frame_and_event_f1.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    written.append(p)

    # Table B: per-person against whole-frame on the same sampled frames
    rows = results["table_b"]
    names = [_short(r["variant"]) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - 0.2, [_f(r["frame_f1"]) for r in rows], 0.4, label="frame F1")
    ax.bar(x + 0.2, [_f(r.get("frame_auc")) for r in rows], 0.4, label="frame AUC")
    ax.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Table B: per-person (P) and whole-frame (W) on the same sampled frames")
    ax.legend()
    fig.tight_layout()
    p = out / "table_b_person_vs_whole.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    written.append(p)

    # Table C: sensitivity to the threshold percentile (curves, not chosen points)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    series: dict[str, list] = {}
    for r in results["table_c"]:
        series.setdefault(r["variant"], []).append((float(r["percentile"]), r))
    for name, pts in series.items():
        pts.sort(key=lambda t: t[0])
        xs = [p for p, _ in pts]
        a1.plot(xs, [_f(r["frame_f1"]) for _, r in pts], marker="o", label=_short(name))
        a2.plot(xs, [_f(r["frame_fpr"]) for _, r in pts], marker="o", label=_short(name))
    a1.set_title("Frame F1 vs threshold percentile")
    a2.set_title("Frame FPR vs threshold percentile")
    for a in (a1, a2):
        a.set_xlabel("calibration percentile")
        a.grid(alpha=0.3)
    a1.legend(fontsize=7)
    fig.tight_layout()
    p = out / "table_c_sensitivity.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    written.append(p)
    return written


def timeline_graph(run_dir: Path, clip_key: str, labels: np.ndarray, whole_sm: np.ndarray,
                   person_frames: np.ndarray, person_sm: np.ndarray, thr_whole: float,
                   thr_person: float) -> Path:
    """One test clip: smoothed whole-frame score (line), per-person maximum at sampled frames (dots),
    thresholds (dashed) and ground-truth anomaly frames (shaded)."""
    out = Path(run_dir) / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    t = np.arange(len(whole_sm))
    ax.plot(t, whole_sm, lw=1, label="whole-frame score (smoothed)")
    ax.scatter(person_frames, person_sm, s=8, color="C1", label="per-person max (sampled)")
    ax.axhline(thr_whole, ls="--", lw=1, color="C0", label="whole-frame threshold")
    ax.axhline(thr_person, ls="--", lw=1, color="C1", label="per-person threshold")
    in_run, start = False, 0
    for i, v in enumerate(list(labels) + [0]):
        if v and not in_run:
            in_run, start = True, i
        elif not v and in_run:
            in_run = False
            ax.axvspan(start, i - 1, color="red", alpha=0.15)
    ax.set_xlabel("frame")
    ax.set_title(f"{clip_key}: scores over time (red = ground-truth anomaly)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    safe = clip_key.replace("/", "_")
    p = out / f"timeline_{safe}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p
