"""All figures (matplotlib, saved as PNG).

Style: thin 2px lines, recessive grid, categorical colours in a fixed order
(blue, orange, aqua - a colour-blind-safe set), ground truth always drawn as
a grey band so colour is never the only carrier of meaning; legends on every
multi-series chart. Titles say what is shown, not what to conclude.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
GT_FILL = "#c8c8c8"
THRESH = "#444444"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _save(fig, path: Path, legend_handles=None) -> Path:
    """Save; if legend_handles are given they go in a strip reserved at the bottom."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if legend_handles:
        strip = 0.6 / fig.get_figheight()           # 0.6 inch for a 2-row legend
        fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=8,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, strip, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _pred_style(i, ev, gt, matched):
    """Matched TP = aqua; unmatched but overlapping GT (tIoU too low) = orange;
    no overlap with any GT event (a real false alarm) = orange, hatched."""
    if i in matched:
        return dict(facecolor=SERIES[2], edgecolor="white")
    overlaps = any(min(ev[1], g[1]) >= max(ev[0], g[0]) for g in gt)
    if overlaps:
        return dict(facecolor=SERIES[1], edgecolor="white")
    return dict(facecolor="white", edgecolor=SERIES[1], hatch="////", linewidth=1.2)


def _pred_legend():
    from matplotlib.patches import Patch
    return [Patch(facecolor=GT_FILL, edgecolor="#888888", label="ground-truth event"),
            Patch(facecolor=SERIES[2], label="predicted, matched (TP)"),
            Patch(facecolor=SERIES[1], label="predicted, overlaps GT but tIoU too low (FP)"),
            Patch(facecolor="white", edgecolor=SERIES[1], hatch="////", label="predicted, no GT overlap (false alarm)")]


def _shade(ax, intervals, label="ground-truth anomaly"):
    for k, (s, e) in enumerate(intervals):
        ax.axvspan(s, e + 1, color=GT_FILL, alpha=0.55, lw=0, label=label if k == 0 else None)


# ----------------------------------------------------------------------
# Objective 1
# ----------------------------------------------------------------------
def plot_video_scores(path, video_id, raw, smoothed, threshold, gt_events, pred_events,
                      matched_pred=None, title_prefix=""):
    """3 panels: raw scores | smoothed scores + threshold | GT vs predicted events."""
    n = len(raw)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1.1]})
    ax = axes[0]
    _shade(ax, gt_events)
    ax.plot(np.arange(n), raw, color=SERIES[0], lw=1.0, label="raw frame score")
    ax.set_ylabel("anomaly score"); ax.set_title(f"{title_prefix}{video_id}: raw frame-wise anomaly score")
    ax.legend(loc="upper left")
    ax = axes[1]
    _shade(ax, gt_events)
    ax.plot(np.arange(n), smoothed, color=SERIES[1], lw=2, label="smoothed score")
    ax.axhline(threshold, color=THRESH, ls="--", lw=1.2, label=f"threshold = {threshold:.3f}")
    ax.set_ylabel("anomaly score"); ax.set_title("Temporally smoothed score and decision threshold")
    ax.legend(loc="upper left")
    ax = axes[2]
    matched_pred = set(matched_pred or [])
    for s, e in gt_events:
        ax.broken_barh([(s, e - s + 1)], (1.1, 0.8), color=GT_FILL, edgecolor="#888888")
    for i, (s, e) in enumerate(pred_events):
        ax.broken_barh([(s, e - s + 1)], (0.1, 0.8), **_pred_style(i, (s, e), gt_events, matched_pred))
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["predicted", "ground truth"])
    ax.set_ylim(0, 2); ax.set_xlim(0, n); ax.grid(axis="y", visible=False)
    ax.set_xlabel("frame")
    ax.set_title("Ground-truth vs predicted events")
    return _save(fig, path, _pred_legend())


def plot_event_timelines(path, videos, title):
    """videos: list of (video_id, n_frames, gt_events, pred_events, matched_pred_set)."""
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(videos) + 1.9))
    for row, (vid, n, gt, pred, matched) in enumerate(videos):
        y = len(videos) - 1 - row
        ax.broken_barh([(0, n)], (y - 0.4, 0.8), color="#f4f4f4")
        for s, e in gt:
            ax.broken_barh([(s, e - s + 1)], (y + 0.02, 0.36), color=GT_FILL, edgecolor="#888888")
        for i, (s, e) in enumerate(pred):
            ax.broken_barh([(s, e - s + 1)], (y - 0.38, 0.36), **_pred_style(i, (s, e), gt, matched))
    ax.set_yticks(range(len(videos))); ax.set_yticklabels([v[0] for v in videos][::-1])
    ax.set_xlabel("frame"); ax.grid(axis="y", visible=False); ax.set_title(title)
    ax.text(0.0, 1.0, "upper half: ground truth   lower half: predicted", transform=ax.transAxes,
            fontsize=7, color=TEXT2, va="bottom")
    return _save(fig, path, _pred_legend())


def plot_grouped_bars(path, groups: list[str], series: dict[str, list[float]], title, ylabel="value",
                      ylim=(0, 1.05), fmt="{:.2f}"):
    """groups on the x-axis (e.g. metric names), one bar per series (<= 3)."""
    if len(series) > len(SERIES):
        raise ValueError("At most 3 series per bar chart (colour-blind-safe set)")
    x = np.arange(len(groups)); w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(groups) + 2), 3.6))
    for k, (name, vals) in enumerate(series.items()):
        vals = [np.nan if v is None else v for v in vals]
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w * 0.92, color=SERIES[k], label=name)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                        ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(series))
    return _save(fig, path)


def plot_threshold_sweep(path, thresholds, curves: dict[str, np.ndarray], chosen, title):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, (name, vals) in enumerate(curves.items()):
        ax.plot(thresholds, vals, color=SERIES[k], lw=2, label=name)
    ax.axvline(chosen, color=THRESH, ls="--", lw=1.2, label="threshold from validation")
    ax.set_xlabel("threshold"); ax.set_ylabel("F1-score"); ax.set_ylim(0, 1.05)
    ax.set_title(title); ax.legend(loc="upper right")
    return _save(fig, path)


def plot_roc(path, curves: dict[str, tuple], title):
    """curves: name -> (fpr, tpr, auc)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
    for k, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=SERIES[k], lw=2, label=f"{name} (AUC {auc:.3f})")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_title(title); ax.legend(loc="lower right")
    return _save(fig, path)


# ----------------------------------------------------------------------
# Objective 2
# ----------------------------------------------------------------------
def plot_motion_examples(path, examples, grid_size, title):
    """examples: list of (caption, frame_bgr, diff_map, cell_energies)."""
    import cv2
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.4, 2.7 * len(examples)), squeeze=False)
    vmax = max(float(e[2].max()) for e in examples) or 1.0
    for r, (cap, frame, diff, cells) in enumerate(examples):
        axes[r, 0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); axes[r, 0].set_title(f"{cap}: frame t")
        im = axes[r, 1].imshow(diff, cmap="Blues", vmin=0, vmax=vmax)
        axes[r, 1].set_title("|frame t - frame t-1|")
        im2 = axes[r, 2].imshow(np.asarray(cells).reshape(grid_size, grid_size), cmap="Blues",
                                vmin=0, vmax=max(float(np.max(e[3])) for e in examples) or 1.0)
        axes[r, 2].set_title(f"{grid_size}x{grid_size} motion energy")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
        fig.colorbar(im, ax=axes[r, 1], fraction=0.046); fig.colorbar(im2, ax=axes[r, 2], fraction=0.046)
    fig.suptitle(title)
    return _save(fig, path)


def plot_signal_vs_gt(path, video_id, signals: dict[str, np.ndarray], gt_events, title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    _shade(ax, gt_events)
    for k, (name, s) in enumerate(signals.items()):
        ax.plot(np.arange(len(s)), s, color=SERIES[k], lw=1.8, label=name)
    ax.set_xlabel("frame"); ax.set_ylabel(ylabel); ax.set_title(f"{video_id}: {title}")
    ax.legend(loc="upper left")
    return _save(fig, path)


# ----------------------------------------------------------------------
# Objective 3
# ----------------------------------------------------------------------
def plot_score_histograms(path, dists: dict[str, np.ndarray], thresholds: dict[str, float], title):
    """Up to 3 score distributions, each a separate stacked panel (shared x)."""
    fig, axes = plt.subplots(len(dists), 1, figsize=(8, 1.7 * len(dists) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    allv = np.concatenate([v for v in dists.values() if len(v)])
    bins = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.8), 60)
    styles = ["--", ":", "-."]
    for k, (ax, (name, v)) in enumerate(zip(axes, dists.items())):
        ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, color=SERIES[k % 3], alpha=0.85,
                density=True, label=name)
        for j, (tn, tv) in enumerate(thresholds.items()):
            ax.axvline(tv, color=THRESH, ls=styles[j % 3], lw=1.3, label=tn if k == 0 else None)
        ax.set_ylabel("density"); ax.legend(loc="upper right", fontsize=8)
    axes[0].set_title(title); axes[-1].set_xlabel("smoothed anomaly score")
    return _save(fig, path)


def plot_tradeoff(path, curves: dict[str, tuple[np.ndarray, np.ndarray, list]], title, xlabel, ylabel):
    """curves: name -> (x, y, point_labels)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    markers = ["o", "s", "^"]
    for k, (name, (x, y, labs)) in enumerate(curves.items()):
        ax.plot(x, y, color=SERIES[k], lw=2, marker=markers[k], ms=7, label=name,
                markeredgecolor="white", markeredgewidth=1.5)
        for xi, yi, l in zip(x, y, labs):
            ax.annotate(str(l), (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(loc="lower right")
    ax.set_ylim(-0.02, 1.02)
    return _save(fig, path)
