"""Offline checks for the firearm experiment's metric code (no images, no network)."""
import pytest

from experiments.firearm_colab.firearm_metrics import iou, match, normalised_to_pixels, prf, sweep


def test_iou_known_values():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_normalised_box_order_and_scaling():
    # Open Images order is (xmin, xmax, ymin, ymax)
    assert normalised_to_pixels((0.1, 0.5, 0.2, 0.6), 200, 100) == pytest.approx((20, 20, 100, 60))


def test_match_counts_tp_fp_fn_one_to_one():
    truth = [(0, 0, 10, 10)]
    preds = [(0.9, (0, 0, 10, 10)), (0.8, (1, 1, 11, 11))]   # second is a duplicate -> FP
    assert match(preds, truth) == {"tp": 1, "fp": 1, "fn": 0}
    assert match([(0.9, (50, 50, 60, 60))], truth) == {"tp": 0, "fp": 1, "fn": 1}
    assert match([], truth) == {"tp": 0, "fp": 0, "fn": 1}


def test_prf_handles_empty_denominators():
    assert prf(1, 1, 1) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert prf(0, 0, 0)["precision"] is None


def test_sweep_moves_with_threshold():
    box = (0, 0, 10, 10)
    images = [([(0.9, box), (0.4, (50, 50, 60, 60))], [box])]   # one hit at 0.9, one low-score false box
    rows = {r["threshold"]: r for r in sweep(images, [0.3, 0.5])}
    assert rows[0.3]["fp"] == 1 and rows[0.5]["fp"] == 0
    assert rows[0.5]["tp"] == 1 and rows[0.5]["fn"] == 0
