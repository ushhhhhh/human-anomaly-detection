"""UCSD Ped2 ground truth, checked against the real dataset when it is present.

Two independent sources give the anomalous frames: the frame ranges in UCSDped2.m and the per-frame
pixel masks (TestXXX_gt/*.bmp). A frame is anomalous in the mask source when its mask has any
foreground pixel. The two must agree on every frame. Skipped when the dataset is not on disk.
"""
from pathlib import Path

import numpy as np
import pytest

from src.data import annotations as ann
from src.data.dataset_loader import VideoRecord
from src.data.preprocessing import list_image_files

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "datasets" / "UCSD_Ped2" / "UCSDped2" / "Test"
pytestmark = pytest.mark.skipif(not (TEST_DIR / "UCSDped2.m").is_file(),
                                reason="UCSD Ped2 dataset not present on this machine")


def _clips():
    return [TEST_DIR / f"Test{k:03d}" for k in range(1, 13)]


def test_m_file_ranges_match_pixel_masks_on_every_test_clip():
    ranges = ann.parse_ucsd_m_file(TEST_DIR / "UCSDped2.m")
    assert len(ranges) == 12
    for k, clip in enumerate(_clips()):
        n_frames = len(list_image_files(clip))
        from_m = ann.intervals_to_labels(ranges[k], n_frames)
        from_masks = ann.ucsd_labels_from_masks(TEST_DIR / f"{clip.name}_gt")
        assert len(from_masks) == n_frames, clip.name
        assert np.array_equal(from_m, from_masks), f"{clip.name}: ranges and masks disagree"


def test_test_set_totals_are_as_recorded():
    frames = anomalous = 0
    ranges = ann.parse_ucsd_m_file(TEST_DIR / "UCSDped2.m")
    for k, clip in enumerate(_clips()):
        n = len(list_image_files(clip))
        frames += n
        anomalous += int(ann.intervals_to_labels(ranges[k], n).sum())
    assert frames == 2010            # UCSD Ped2 test set
    assert anomalous == 1648         # from the .m ranges; agrees with the masks (see the test above)


def test_loader_labels_equal_the_m_file_labels_for_one_clip():
    clip = _clips()[0]
    n = len(list_image_files(clip))
    ranges = ann.parse_ucsd_m_file(TEST_DIR / "UCSDped2.m")
    rec = VideoRecord("ucsd_ped2", "test", clip.name, clip, annotation_type="interval",
                      gt_intervals=ranges[0], video_label=1)
    assert np.array_equal(rec.labels(n), ann.intervals_to_labels(ranges[0], n))
