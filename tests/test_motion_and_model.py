"""Objective 2 unit tests (motion feature) and the normality model."""
import numpy as np
import pytest

from src.features.extract import expand_to_all_frames
from src.features.motion import MotionExtractor, frame_difference, motion_descriptor
from src.models.baseline import NormalityModel


def test_static_scene_has_zero_motion():
    f = np.full((64, 64), 0.5, np.float32)
    d = motion_descriptor(frame_difference(f, f), grid_size=4)
    assert d.shape == (20,) and np.allclose(d, 0)


def test_motion_located_in_correct_grid_cell():
    a = np.zeros((64, 64), np.float32)
    b = a.copy(); b[2:10, 50:60] = 1.0          # change only in the top-right cell
    d = motion_descriptor(frame_difference(a, b), grid_size=4)
    assert np.argmax(d[:16]) == 3                 # row 0, col 3
    assert d[18] > 0                               # moving_fraction


def test_faster_motion_gives_more_energy():
    from tests.conftest import moving_square_clip
    m = MotionExtractor(resize=48, blur_kernel=3)
    slow, fast = moving_square_clip(3, speed=1), moving_square_clip(3, speed=6)
    e = lambda c: m(m.prepare(c[0]), m.prepare(c[1]))[16]   # global mean
    assert e(fast) > e(slow)


def _feats(rng, n, shift=0.0, motion_shift=0.0):
    return {"appearance": rng.normal(shift, 1, (n, 32)).astype(np.float32),
            "motion": rng.normal(motion_shift, 1, (n, 20)).astype(np.float32),
            "frame_indices": np.arange(n), "n_frames": n}


@pytest.mark.parametrize("fs", ["appearance", "motion", "appearance_motion"])
def test_model_scores_unfamiliar_frames_higher(fs):
    rng = np.random.default_rng(0)
    m = NormalityModel(fs, pca_components=8, knn_k=3).fit([_feats(rng, 300)])
    normal = m.score(_feats(rng, 50)).mean()
    shifted = m.score(_feats(rng, 50, shift=3.0, motion_shift=3.0)).mean()
    assert shifted > normal


def test_combined_features_actually_use_motion():
    rng = np.random.default_rng(1)
    m = NormalityModel("appearance_motion", pca_components=8, knn_k=3).fit([_feats(rng, 300)])
    assert m.transform(_feats(rng, 5)).shape[1] == 8 + 20
    f = _feats(rng, 50)
    only_motion_changed = dict(f, motion=f["motion"] + 4.0)
    assert m.score(only_motion_changed).mean() > m.score(f).mean()
    app_only = NormalityModel("appearance", pca_components=8, knn_k=3).fit([_feats(rng, 300)])
    assert np.allclose(app_only.score(only_motion_changed), app_only.score(f))   # blind to motion


def test_model_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    m = NormalityModel("appearance_motion", pca_components=8).fit([_feats(rng, 100)])
    m.save(tmp_path / "m.pkl", {"a": 1})
    m2, extra = NormalityModel.load(tmp_path / "m.pkl")
    f = _feats(rng, 10)
    assert extra == {"a": 1} and np.allclose(m.score(f), m2.score(f))


def test_memory_bank_subsampling_is_reproducible():
    rng = np.random.default_rng(3)
    f = [_feats(rng, 500)]
    a = NormalityModel("appearance", 8, max_memory=100, seed=7).fit(f)
    b = NormalityModel("appearance", 8, max_memory=100, seed=7).fit(f)
    assert len(a.memory) == 100 and np.array_equal(a.memory, b.memory)


def test_expand_to_all_frames_with_stride():
    out = expand_to_all_frames(np.array([1.0, 2.0, 3.0]), np.array([0, 4, 8]), 10)
    assert out.tolist() == [1, 1, 1, 1, 2, 2, 2, 2, 3, 3]
