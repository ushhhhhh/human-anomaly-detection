"""Two-fold split-sample check of the application's event rules on Avenue test videos.

Selection and evaluation use the SAME labelled test videos, so this is NOT a clean
held-out result. The check asks only whether a setting that wins on one half of the
videos also wins on the other half. Ped2 is excluded (its failure is structural).
"""
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_app import OUT, _app_predict, _avenue_scores, _evaluate  # noqa: E402


def main():
    videos, _ = _avenue_scores()
    # fixed, pre-declared split: videos sorted by name, alternate assignment
    fold_a = [v for i, v in enumerate(videos) if i % 2 == 0]
    fold_b = [v for i, v in enumerate(videos) if i % 2 == 1]
    grid = list(itertools.product([3.0, 3.5, 4.5], [1.0, 2.0], [1.0, 3.0], [1.0, 1.5]))
    rows = []
    for z, mn, merge, smooth in grid:
        def pred(raw, fps, z=z, mn=mn, merge=merge, smooth=smooth):
            import evaluate_app as ea
            old = ea.APP_MERGE_S
            ea.APP_MERGE_S = merge
            try:
                return _app_predict(raw, fps, z, mn, smooth_s=smooth)
            finally:
                ea.APP_MERGE_S = old
        name = f"z={z} min={mn}s merge={merge}s smooth={smooth}s"
        ra = _evaluate(name, fold_a, pred, tious=(0.5,))
        rb = _evaluate(name, fold_b, pred, tious=(0.5,))
        rall = _evaluate(name, videos, pred, tious=(0.5,))
        rows.append({"setting": name, "fold_a_event_f1": ra["event_f1_tiou0.5"],
                     "fold_b_event_f1": rb["event_f1_tiou0.5"], "all_event_f1": rall["event_f1_tiou0.5"],
                     "all_frame_f1": rall["frame_f1"], "all_frame_fpr": rall["frame_fpr"],
                     "all_false_alarm_events": rall["false_alarm_events_tiou0.5"]})
    rows.sort(key=lambda r: -(min(r["fold_a_event_f1"], r["fold_b_event_f1"])))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "avenue_split_selection.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows[:12]:
        print(f"{r['setting']:48s} foldA {r['fold_a_event_f1']:.3f} foldB {r['fold_b_event_f1']:.3f} "
              f"all {r['all_event_f1']:.3f} frameF1 {r['all_frame_f1']:.3f} FPR {r['all_frame_fpr']:.3f} FA {r['all_false_alarm_events']}")
    base = [r for r in rows if r["setting"] == "z=3.5 min=1.0s merge=1.0s smooth=1.5s"][0]
    print("BASELINE (app default):", {k: base[k] for k in ("fold_a_event_f1", "fold_b_event_f1", "all_event_f1")})


if __name__ == "__main__":
    main()
