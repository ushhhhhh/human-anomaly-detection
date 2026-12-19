"""The dashboard scores a frame the same way the research code does (real UCSD Ped2 frames).

The research path (src/features/extract.py) and the dashboard path (app/anomaly.py) both use the
same preprocessing, ResNet-18 features, frame-difference motion and NormalityModel checkpoint. This
test checks that they give the same raw k-NN distance for frames 1..N of a real Ped2 test video.

Known difference, documented and NOT asserted as equal: the research code copies frame 1's motion
onto frame 0 (it has no predecessor), while the dashboard has no previous frame at the start of an
upload and uses zero motion. Only the first sample of an uploaded video is affected.

Skipped when the Ped2 test folder or the Ped2 checkpoint is not on this machine. Read-only: nothing
is written to the dataset, the cache or the database."""
import numpy as np
import pytest

from src.data.preprocessing import FramePreprocessor, iter_frames
from src.features.appearance import get_appearance_extractor
from src.features.motion import MotionExtractor
from src.models.baseline import NormalityModel
from src.utils import load_config, resolve_path

CFG = load_config("configs/config.yaml")
CHECKPOINT = "outputs/checkpoints/ucsd_ped2_appearance_motion.pkl"
TEST_DIR = resolve_path(CFG["datasets"]["ucsd_ped2"]["root"]) / "UCSDped2" / "Test" / "Test001"
N_FRAMES = 12

needs_data = pytest.mark.skipif(
    not (TEST_DIR.is_dir() and resolve_path(CHECKPOINT).is_file()),
    reason="UCSD Ped2 test folder or the Ped2 checkpoint is not on this machine "
           "(see TEAMMATE_SETUP.md: datasets and checkpoints)")


def _frames():
    return [f for _, f in iter_frames(TEST_DIR, N_FRAMES + 1)]


@needs_data
def test_dashboard_scores_match_research_scores_on_real_frames():
    from app.anomaly import AnomalyScorer

    frames = _frames()
    assert len(frames) == N_FRAMES + 1

    # research path: the same steps as extract_video_features, then NormalityModel.score
    model, _ = NormalityModel.load(resolve_path(CHECKPOINT))
    pre = FramePreprocessor.from_config(CFG)
    mot = MotionExtractor.from_config(CFG)
    cnn = get_appearance_extractor(CFG)
    appearance = cnn(np.stack([pre(f) for f in frames]))
    gray = [mot.prepare(f) for f in frames]
    motion = np.stack([mot(gray[i - 1], gray[i]) for i in range(1, N_FRAMES + 1)]).astype(np.float32)
    research = model.score({"appearance": appearance[1:], "motion": motion})

    # dashboard path: AnomalyScorer.frame_features (previous frame at offset 1) + score_batch
    scorer = AnomalyScorer({"checkpoint": CHECKPOINT, "z_threshold": 3.5})
    feats = [scorer.frame_features(frames[i], frames[i - 1]) for i in range(1, N_FRAMES + 1)]
    dashboard = scorer.score_batch([f["chw"] for f in feats], [f["motion"] for f in feats])

    assert dashboard.shape == research.shape == (N_FRAMES,)
    assert np.all(np.isfinite(dashboard))
    np.testing.assert_allclose(dashboard, research, rtol=1e-4, atol=1e-4)


@needs_data
def test_the_first_uploaded_frame_has_zero_motion_by_design():
    from app.anomaly import AnomalyScorer

    frames = _frames()
    scorer = AnomalyScorer({"checkpoint": CHECKPOINT, "z_threshold": 3.5})
    first = scorer.frame_features(frames[0], None)
    assert first["motion"].shape == (MotionExtractor.from_config(CFG).dim,)
    assert np.all(first["motion"] == 0)
