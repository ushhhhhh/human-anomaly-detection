import numpy as np
import pytest

from src.data import annotations as ann


def test_labels_intervals_roundtrip():
    lab = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    iv = ann.labels_to_intervals(lab)
    assert iv == [(1, 2), (5, 5), (7, 9)]
    assert (ann.intervals_to_labels(iv, len(lab)) == lab).all()
    assert ann.labels_to_intervals(np.zeros(5)) == []


def test_intervals_clipped_to_video_length():
    assert ann.intervals_to_labels([(8, 20)], 10).tolist() == [0] * 8 + [1, 1]


def test_fit_length_pads_and_truncates():
    assert ann.fit_length(np.array([1, 1]), 4).tolist() == [1, 1, 0, 0]
    assert ann.fit_length(np.array([1, 0, 1]), 2).tolist() == [1, 0]


def test_parse_ucsd_m_file_one_based_and_multi_range(tmp_path):
    m = tmp_path / "UCSDped1.m"
    m.write_text("TestVideoFile = {};\n"
                 "TestVideoFile{end+1}.gtFrame = [60:152];\n"
                 "TestVideoFile{end+1}.gtFrame = [5:90, 140:200];\n")
    v = ann.parse_ucsd_m_file(m)
    assert v == [[(59, 151)], [(4, 89), (139, 199)]]


def test_parse_ucsd_m_file_ped2_gt_frame_spelling(tmp_path):
    # the official UCSDped2.m uses `.gt_frame` and CRLF line endings
    m = tmp_path / "UCSDped2.m"
    m.write_bytes(b"TestVideoFile = {};\r\n"
                  b"TestVideoFile{end+1}.gt_frame = [61:180];\r\n"
                  b"TestVideoFile{end+1}.gt_frame = [1:146];\r\n")
    assert ann.parse_ucsd_m_file(m) == [[(60, 179)], [(0, 145)]]


def test_parse_ucsd_m_file_rejects_empty(tmp_path):
    m = tmp_path / "x.m"; m.write_text("nothing here")
    with pytest.raises(ValueError):
        ann.parse_ucsd_m_file(m)


def test_parse_avenue_mat(tmp_path):
    from scipy.io import savemat
    masks = np.empty((1, 4), dtype=object)
    for i in range(4):
        m = np.zeros((5, 5), np.uint8)
        if i in (1, 2):
            m[2, 2] = 1
        masks[0, i] = m
    savemat(tmp_path / "1_label.mat", {"volLabel": masks})
    assert ann.parse_avenue_mat(tmp_path / "1_label.mat").tolist() == [0, 1, 1, 0]


def test_parse_ucf_temporal_annotations(tmp_path):
    f = tmp_path / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    f.write_text("Arson011_x264.mp4  Arson  150  420  680  1267\n"
                 "Abuse028_x264.mp4  Abuse  165  240  -1  -1\n"
                 "Normal_Videos_003_x264.mp4  Normal  -1  -1  -1  -1\n")
    g = ann.parse_ucf_temporal_annotations(f)
    assert g["Arson011_x264.mp4"]["intervals"] == [(150, 420), (680, 1267)]
    assert g["Abuse028_x264.mp4"]["intervals"] == [(165, 240)]
    assert g["Normal_Videos_003_x264.mp4"]["intervals"] == []


def test_ucf_video_level_split(tmp_path):
    f = tmp_path / "Anomaly_Train.txt"
    f.write_text("Abuse/Abuse001_x264.mp4\nTraining_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4\n")
    rows = ann.parse_ucf_split_list(f)
    assert [ann.ucf_is_normal(r) for r in rows] == [False, True]
