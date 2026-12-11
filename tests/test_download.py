"""Offline tests for the archive-extraction safety checks (no network)."""
import io
import tarfile
import zipfile

import pytest

from src.data import download as dl


def _zip(path, entries):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def test_zip_extracts_regular_files_and_skips_macos_metadata(tmp_path):
    z = _zip(tmp_path / "a.zip", {"Avenue Dataset/training_videos/01.avi": b"x",
                                  "__MACOSX/._01.avi": b"junk", "ground/._x.mat": b"junk"})
    out = tmp_path / "out"
    assert dl.extract_zip_safe(z, out) == 1
    assert (out / "Avenue Dataset" / "training_videos" / "01.avi").read_bytes() == b"x"
    assert not (out / "__MACOSX").exists()


@pytest.mark.parametrize("bad", ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt"])
def test_zip_rejects_path_traversal(tmp_path, bad):
    z = _zip(tmp_path / "bad.zip", {bad: b"x"})
    with pytest.raises(IOError):
        dl.extract_zip_safe(z, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def _tar(path, entries):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_tar_extracts_only_requested_subset(tmp_path):
    t = _tar(tmp_path / "u.tar.gz", {"UCSD_Anomaly_Dataset.v1p2/UCSDped2/Train/Train001/001.tif": b"2",
                                     "UCSD_Anomaly_Dataset.v1p2/UCSDped1/Train/Train001/001.tif": b"1",
                                     "UCSD_Anomaly_Dataset.v1p2/UCSDped2/Test/._x.tif": b"junk"})
    out = tmp_path / "out"
    assert dl.extract_subset(t, out, "UCSDped2") == 1
    assert (out / "UCSDped2" / "Train" / "Train001" / "001.tif").read_bytes() == b"2"
    assert not (out / "UCSDped1").exists()


def test_tar_rejects_path_traversal(tmp_path):
    t = _tar(tmp_path / "bad.tar.gz", {"../UCSDped2/evil.tif": b"x"})
    with pytest.raises(IOError):
        dl.extract_subset(t, tmp_path / "out", "UCSDped2")
