"""Diagnostic for run_reference_scene.py: are held-out calibration clips representative of normal test frames?

For a 16-clip reference (seed 0), the threshold is the 99th percentile of calibration clips, so about 1 % of
calibration normal frames should be flagged. This script reports how many NORMAL TEST frames are flagged at
that same threshold. A large gap means the calibration clips do not represent the test normal frames.

    python experiments/reference_scene/diagnose_shift.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from experiments.reference_scene.run_reference_scene import CAL_FRACTION, OUT, _fit  # noqa: E402
from src.data.dataset_loader import get_adapter, split_train_val  # noqa: E402
from src.models.anomaly_scorer import process, score_videos  # noqa: E402
from src.utils import PROJECT_ROOT, load_config  # noqa: E402


def main():
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    post = cfg["postprocessing"]
    lines = []
    for ds in ["ucsd_ped2", "avenue"]:
        ad = get_adapter(ds, cfg)
        train, test = ad.train_videos(), ad.test_videos()
        order = list(range(len(train)))
        random.Random(0).shuffle(order)
        ref = [train[i] for i in order[:16]]
        fit, cal = split_train_val(ref, CAL_FRACTION, 0, n_val=3)
        model = _fit(fit, cfg)
        cal_s = np.concatenate([process(v.raw, post) for v in score_videos(model, cal, cfg)])
        thr = float(np.percentile(cal_s, post["threshold_percentile"]))
        ts = score_videos(model, test, cfg)
        normal = np.concatenate([process(v.raw, post)[v.labels == 0] for v in ts])
        anom = np.concatenate([process(v.raw, post)[v.labels == 1] for v in ts])
        lines += [f"{ds} (16 reference clips, seed 0, 3 calibration clips): threshold {thr:.3f}",
                  f"  flagged share - calibration normal {np.mean(cal_s >= thr):.3f} | "
                  f"test normal {np.mean(normal >= thr):.3f} | test anomalous {np.mean(anom >= thr):.3f}",
                  f"  median score  - calibration {np.median(cal_s):.3f} | test normal {np.median(normal):.3f} | "
                  f"test anomalous {np.median(anom):.3f}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shift_diagnostic.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
