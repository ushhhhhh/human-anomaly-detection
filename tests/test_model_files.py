"""Model file checks (app/model_files.py). Temporary folders only; nothing is downloaded."""
import hashlib
import re
from pathlib import Path

from app import model_files as mf


def test_manifest_entries_are_complete_and_hashes_are_well_formed():
    assert len(mf.MODELS) == 5
    for m in mf.MODELS:
        for key in ("name", "file", "location", "source", "licence", "expected_sha256"):
            assert m[key], (m.get("file"), key)
        assert m["location"] in {"torch hub cache", "project folder (git-ignored)"}
        assert re.fullmatch(r"[0-9a-f]{8}|[0-9a-f]{64}", m["expected_sha256"]), m["file"]


def test_torchvision_checksum_prefixes_are_the_ones_in_the_file_names():
    for m in mf.MODELS:
        if m["location"] == "torch hub cache":
            assert m["expected_sha256"] in m["file"], m["file"]


def test_project_files_have_full_hashes():
    full = {m["file"]: m["expected_sha256"] for m in mf.MODELS if len(m["expected_sha256"]) == 64}
    assert set(full) == {"outputs/checkpoints/ucsd_ped2_appearance_motion.pkl",
                         "models/pose/pose_landmarker_lite.task"}


def test_torch_hub_dir_follows_the_torch_home_variable(tmp_path):
    assert mf.torch_hub_dir({"TORCH_HOME": str(tmp_path)}) == tmp_path / "hub"
    assert mf.torch_hub_dir({"XDG_CACHE_HOME": str(tmp_path)}) == tmp_path / "torch" / "hub"


def _entry(name, content_hash_prefix, location="torch hub cache"):
    return {"name": name, "file": name, "location": location, "source": "s", "licence": "l",
            "expected_sha256": content_hash_prefix}


def test_missing_matching_and_mismatching_files_are_reported(tmp_path):
    hub = tmp_path / "hub"
    (hub / "checkpoints").mkdir(parents=True)
    good = b"good-weights"
    (hub / "checkpoints" / "good.pth").write_bytes(good)
    (hub / "checkpoints" / "bad.pth").write_bytes(b"something else")
    prefix = hashlib.sha256(good).hexdigest()[:8]
    models = [_entry("good.pth", prefix), _entry("bad.pth", prefix), _entry("gone.pth", prefix)]

    rows = {r["file"]: r for r in mf.check_all(models, project_root=tmp_path, hub=hub)}
    assert rows["good.pth"]["status"] == "ok" and rows["good.pth"]["size"] == len(good)
    assert rows["bad.pth"]["status"] == "hash mismatch"
    assert rows["gone.pth"]["status"] == "missing" and rows["gone.pth"]["sha256"] is None


def test_project_files_are_looked_up_in_the_project_folder(tmp_path):
    f = tmp_path / "outputs" / "checkpoints"
    f.mkdir(parents=True)
    data = b"checkpoint-bytes"
    (f / "ck.pkl").write_bytes(data)
    entry = _entry("outputs/checkpoints/ck.pkl", hashlib.sha256(data).hexdigest(), "project folder (git-ignored)")
    entry["file"] = "outputs/checkpoints/ck.pkl"
    rows = mf.check_all([entry], project_root=tmp_path, hub=tmp_path / "unused")
    assert rows[0]["status"] == "ok"
