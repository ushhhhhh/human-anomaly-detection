"""The ShanghaiTech per-scene experiment must stop cleanly, and write nothing, when the dataset is absent.

The dataset itself is never needed for these tests: the root is pointed at an empty temporary folder.
"""
import importlib

import pytest

exp = importlib.import_module("experiments.shanghaitech_scene_reference.run_shanghaitech_scene")


def test_missing_dataset_stops_with_instructions_and_writes_nothing(tmp_path):
    root = tmp_path / "no_such_shanghaitech"
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as info:
        exp.main(["--root", str(root), "--out", str(out)])
    message = str(info.value)
    assert "ShanghaiTech dataset not found" in message
    assert "svip-lab.github.io/dataset/campus_dataset.html" in message
    assert "Nothing was run" in message
    assert not out.exists(), "no output folder may be created when the dataset is missing"


def test_existing_results_are_never_overwritten(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as info:
        exp.main(["--root", str(tmp_path / "missing"), "--out", str(out)])
    assert "Refusing to overwrite" in str(info.value)
    assert (out / "results.json").read_text(encoding="utf-8") == "{}"


def test_pre_registered_design_constants_are_unchanged():
    # Changing any of these changes the pre-registered experiment; see outputs/shanghaitech_scene_reference_2026-12-19/.
    assert exp.FEATURE_SET == "appearance_motion"
    assert exp.N_REFERENCE == 8
    assert exp.SEEDS == [0, 1, 2, 3, 4]
    assert exp.CAL_FRACTION == 0.2
    assert exp.Z_THRESHOLD == 3.5
    assert exp.HYBRID_THRESHOLD == 1.0
