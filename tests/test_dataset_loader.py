"""Adapters are tested on tiny directory trees that mimic each dataset's
official layout (built in a temp folder - no real data needed)."""
import numpy as np
import pytest

from src.data.dataset_loader import get_adapter, split_train_val
from src.data.preprocessing import FramePreprocessor, iter_frames
from src.utils import DatasetUnavailable
from tests.conftest import moving_square_clip, write_frames, write_video


def test_missing_dataset_is_reported_not_faked(cfg, tmp_path):
    cfg["datasets"]["ucsd_ped2"]["root"] = str(tmp_path / "nothing")
    a = get_adapter("ucsd_ped2", cfg)
    assert not a.is_available()
    with pytest.raises(DatasetUnavailable, match="svcl.ucsd.edu"):
        a.train_videos()


def test_ucsd_adapter_with_extra_archive_folder(cfg, tmp_path):
    base = tmp_path / "ucsd" / "UCSD_Anomaly_Dataset.v1p2" / "UCSDped2"
    for i in (1, 2):
        write_frames(base / "Train" / f"Train{i:03d}", moving_square_clip(6), ".tif")
    write_frames(base / "Test" / "Test001", moving_square_clip(10), ".tif")
    write_frames(base / "Test" / "Test001_gt", [np.zeros((48, 48, 3), np.uint8)] * 10, ".bmp")
    (base / "Test" / "UCSDped2.m").write_text("TestVideoFile{end+1}.gtFrame = [3:5];\n")
    cfg["datasets"]["ucsd_ped2"]["root"] = str(tmp_path / "ucsd")
    a = get_adapter("ucsd_ped2", cfg)
    assert a.is_available()
    assert [v.video_id for v in a.train_videos()] == ["Train001", "Train002"]
    test = a.test_videos()
    assert [v.video_id for v in test] == ["Test001"]          # *_gt folder is not a video
    assert test[0].labels(10).tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]


def test_shanghaitech_adapter_and_scene_filter(cfg, tmp_path):
    r = tmp_path / "sh" / "shanghaitech"
    write_video(r / "training" / "videos" / "01_001.avi", moving_square_clip(8))
    write_video(r / "training" / "videos" / "02_001.avi", moving_square_clip(8))
    write_frames(r / "testing" / "frames" / "01_0014", moving_square_clip(6), ".jpg")
    write_frames(r / "testing" / "frames" / "02_0015", moving_square_clip(6), ".jpg")
    (r / "testing" / "test_frame_mask").mkdir(parents=True)
    np.save(r / "testing" / "test_frame_mask" / "01_0014.npy", np.array([0, 0, 1, 1, 0, 0]))
    np.save(r / "testing" / "test_frame_mask" / "02_0015.npy", np.zeros(6))
    cfg["datasets"]["shanghaitech"].update(root=str(tmp_path / "sh"), scenes=["01"])
    a = get_adapter("shanghaitech", cfg)
    assert [v.video_id for v in a.train_videos()] == ["01_001"]
    t = a.test_videos()
    assert [v.video_id for v in t] == ["01_0014"] and t[0].scene == "01"
    assert t[0].labels(6).tolist() == [0, 0, 1, 1, 0, 0]


def test_avenue_adapter(cfg, tmp_path):
    from scipy.io import savemat
    r = tmp_path / "av"
    write_video(r / "Avenue Dataset" / "training_videos" / "01.avi", moving_square_clip(5))
    write_video(r / "Avenue Dataset" / "testing_videos" / "01.avi", moving_square_clip(4))
    masks = np.empty((1, 4), dtype=object)
    for i in range(4):
        masks[0, i] = np.full((3, 3), int(i == 2), np.uint8)
    (r / "ground_truth_demo" / "testing_label_mask").mkdir(parents=True)
    savemat(r / "ground_truth_demo" / "testing_label_mask" / "1_label.mat", {"volLabel": masks})
    cfg["datasets"]["avenue"]["root"] = str(r)
    a = get_adapter("avenue", cfg)
    assert a.is_available()
    assert a.test_videos()[0].labels(4).tolist() == [0, 0, 1, 0]


def test_ucf_crime_video_level_train_and_interval_test(cfg, tmp_path):
    r = tmp_path / "ucf"
    write_video(r / "Training_Normal_Videos_Anomaly" / "Normal_Videos001_x264.mp4", moving_square_clip(5))
    write_video(r / "Abuse" / "Abuse001_x264.mp4", moving_square_clip(5))
    write_video(r / "Abuse" / "Abuse028_x264.mp4", moving_square_clip(8))
    (r / "Anomaly_Train.txt").write_text("Abuse/Abuse001_x264.mp4\n"
                                         "Training_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4\n")
    (r / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text(
        "Abuse028_x264.mp4  Abuse  2  4  -1  -1\n")
    cfg["datasets"]["ucf_crime"].update(root=str(r), max_videos=None)
    a = get_adapter("ucf_crime", cfg)
    train = a.train_videos()
    assert [v.video_id for v in train] == ["Normal_Videos001_x264"]   # anomalous train video excluded
    assert train[0].annotation_type == "video"
    t = a.test_videos()[0]
    assert t.labels(8).tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_split_train_val_whole_videos_no_overlap(cfg, tmp_path):
    from src.data.dataset_loader import VideoRecord
    vids = [VideoRecord("x", "train", f"{i}", tmp_path) for i in range(10)]
    fit, val = split_train_val(vids, 0.2, seed=1)
    assert len(val) == 2 and len(fit) == 8
    assert not {v.video_id for v in fit} & {v.video_id for v in val}
    assert split_train_val(vids, 0.2, seed=1)[1][0].video_id == val[0].video_id   # reproducible


def test_iter_frames_folder_and_video_agree_on_count(tmp_path):
    frames = moving_square_clip(7)
    write_frames(tmp_path / "f", frames)
    write_video(tmp_path / "v.avi", frames)
    assert [i for i, _ in iter_frames(tmp_path / "f")] == list(range(7))
    assert len(list(iter_frames(tmp_path / "v.avi"))) == 7
    assert len(list(iter_frames(tmp_path / "f", max_frames=3))) == 3


def test_preprocessor_shape_and_normalisation():
    x = FramePreprocessor(32)(np.full((48, 60, 3), 255, np.uint8))
    assert x.shape == (3, 32, 32) and x.dtype == np.float32
    assert np.allclose(x[0], (1 - 0.485) / 0.229, atol=1e-4)   # channel 0 = R after BGR->RGB
