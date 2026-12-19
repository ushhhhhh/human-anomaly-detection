"""Colab recovery: the setup helpers, and the notebook cells that call them, run against fake Drive folders.

Nothing here touches Google Drive, Colab or the internet. Real local checkpoints are read (never written) when
they are present, so the constants in colab_setup are checked against the files they describe.
"""
import json
import zipfile
from pathlib import Path

import pytest

from experiments.person_avenue import colab_setup as S
from src.utils import PROJECT_ROOT

NB = PROJECT_ROOT / "experiments" / "person_avenue" / "avenue_person_experiment.ipynb"
LOCAL_CKPT = PROJECT_ROOT / "outputs" / "checkpoints"


def _cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell(marker):
    hits = [c for c in _cells() if marker in c]
    assert len(hits) == 1, f"expected one cell containing {marker!r}, found {len(hits)}"
    return hits[0]


# ----------------------------------------------------------------------------- environment
def test_python_older_than_3_12_is_refused_with_the_fix_in_the_message():
    with pytest.raises(RuntimeError, match="3.12"):
        S.check_python((3, 11, 9))
    assert S.check_python((3, 12, 3)) == "3.12.3"


def test_pin_is_the_checkpoint_version_and_mismatches_are_reported():
    assert S.PINNED == {"scikit-learn": "1.10.0"}
    assert S.pin_mismatches({"definitely-not-installed-pkg": "1.0"}) == {"definitely-not-installed-pkg": ("1.0", None)}


def test_checkpoint_constants_match_the_local_files_they_describe():
    for name, (size, digest) in S.CHECKPOINTS.items():
        path = LOCAL_CKPT / name
        if not path.is_file():
            pytest.skip(f"{name} is not on this machine")
        assert path.stat().st_size == size
        assert S.sha256_file(path) == digest


# ----------------------------------------------------------------------------- Drive and code
def test_project_folder_is_found_whatever_its_capitals(tmp_path):
    (tmp_path / "HAD_Anomaly").mkdir()
    (tmp_path / "Other").mkdir()
    assert S.find_drive_project(tmp_path).name == "HAD_Anomaly"


def test_missing_or_ambiguous_project_folder_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="MOUNT_DRIVE"):
        S.find_drive_project(tmp_path / "not_mounted")
    (tmp_path / "had_notes").mkdir()
    with pytest.raises(FileNotFoundError, match="had_notes"):
        S.find_drive_project(tmp_path)
    (tmp_path / "HAD_anomaly").mkdir()
    try:
        (tmp_path / "had_anomaly").mkdir()
    except FileExistsError:
        return   # a case-insensitive disk (Windows) cannot hold two such names; Colab's Linux disk can
    with pytest.raises(RuntimeError, match="More than one"):
        S.find_drive_project(tmp_path)


def _bundle(path, names):
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, "x")
    return path


def test_old_bundle_is_refused_and_the_message_says_how_to_fix_it(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    _bundle(code / "had_code.zip", ["src/data/colab_stage.py", "configs/colab.yaml"])
    with pytest.raises(FileNotFoundError, match="had_code_person_avenue.zip"):
        S.find_code_zip(tmp_path)


def test_new_bundle_is_chosen_over_the_old_name(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    _bundle(code / "had_code.zip", ["src/data/colab_stage.py"])
    good = _bundle(code / "had_code_person_avenue.zip", list(S.CODE_MARKERS))
    assert S.find_code_zip(tmp_path) == good


def test_code_is_unpacked_once_and_skipped_on_rerun(tmp_path):
    z = _bundle(tmp_path / "b.zip", list(S.CODE_MARKERS))
    dest = tmp_path / "had_code"
    assert S.restore_code(z, dest) == "unpacked"
    assert S.restore_code(z, dest) == "already unpacked"
    (dest / "configs" / "colab.yaml").unlink()          # a missing file forces a fresh unpack
    assert S.restore_code(z, dest) == "unpacked"


# ----------------------------------------------------------------------------- checkpoints
def test_checkpoints_are_copied_verified_and_not_copied_twice(tmp_path):
    if not all((LOCAL_CKPT / n).is_file() for n in S.CHECKPOINTS):
        pytest.skip("local Ped2 checkpoints are not on this machine")
    drive = tmp_path / "drive"
    drive.mkdir()
    for n in S.CHECKPOINTS:
        (drive / n).write_bytes((LOCAL_CKPT / n).read_bytes())
    dest = tmp_path / "code" / "outputs" / "checkpoints"
    rows = S.restore_checkpoints(drive, dest)
    assert [r["status"] for r in rows] == ["copied from Drive, verified"] * 2
    assert S.restore_checkpoints(drive, dest)[0]["status"] == "already in place, verified"


def test_a_different_checkpoint_on_drive_is_refused(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    for n in S.CHECKPOINTS:
        (drive / n).write_bytes(b"not the checkpoint")
    with pytest.raises(IOError, match="does not match"):
        S.restore_checkpoints(drive, tmp_path / "dest")


def test_missing_checkpoint_on_drive_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="ucsd_ped2_appearance"):
        S.restore_checkpoints(tmp_path, tmp_path / "dest")


# ----------------------------------------------------------------------------- Avenue dataset
def _avenue_archives(tmp_path):
    """Tiny stand-ins with the real layout: 16 training and 21 testing videos, 21 label masks."""
    datasets = tmp_path / "project" / "datasets"
    datasets.mkdir(parents=True)
    with zipfile.ZipFile(datasets / S.AVENUE_ARCHIVE, "w") as z:
        for i in range(1, 17):
            z.writestr(f"Avenue Dataset/training_videos/{i:02d}.avi", b"v")
        for i in range(1, 22):
            z.writestr(f"Avenue Dataset/testing_videos/{i:02d}.avi", b"v")
    with zipfile.ZipFile(datasets / S.LABEL_ARCHIVE, "w") as z:
        for i in range(1, 22):
            z.writestr(f"ground_truth_demo/testing_label_mask/{i}_label.mat", b"m")
        z.writestr("ground_truth_demo/testing_videos/01.avi", b"ignored")
    return tmp_path / "project", datasets


def test_complete_dataset_is_not_copied_or_extracted_again(tmp_path):
    project, datasets = _avenue_archives(tmp_path)
    root, work = tmp_path / "data", tmp_path / "work"
    first = S.restore_avenue(project, root, work)
    assert first["ready"] and first["counts"] == {"train": 16, "test": 21, "labels": 21}
    assert "SHA-256 checked: False" in first["log"][0]        # no SHA256SUMS on this fake Drive
    (datasets / S.AVENUE_ARCHIVE).unlink()                    # with a complete folder, the archive is not needed
    (datasets / S.LABEL_ARCHIVE).unlink()
    again = S.restore_avenue(project, root, work)
    assert again["ready"]
    assert all("already extracted" in line for line in again["log"])


def test_an_incomplete_folder_is_restaged_and_a_stale_marker_is_dropped(tmp_path):
    project, _ = _avenue_archives(tmp_path)
    root, work = tmp_path / "data", tmp_path / "work"
    S.restore_avenue(project, root, work)
    (root / "Avenue Dataset" / "testing_videos" / "05.avi").unlink()   # a partly deleted folder
    rep = S.restore_avenue(project, root, work)
    assert rep["ready"] and rep["counts"]["test"] == 21
    assert any("videos: staged" in line for line in rep["log"])


def test_missing_label_archive_is_reported_not_guessed(tmp_path):
    project, datasets = _avenue_archives(tmp_path)
    (datasets / S.LABEL_ARCHIVE).unlink()
    rep = S.restore_avenue(project, tmp_path / "data", tmp_path / "work")
    assert not rep["ready"]
    assert rep["counts"]["labels"] == 0
    assert any("labels: MISSING" in line and S.LABEL_ARCHIVE in line for line in rep["log"])


def test_missing_video_archive_stops_with_the_upload_instruction(tmp_path):
    project = tmp_path / "project"
    (project / "datasets").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Avenue_Dataset.zip"):
        S.restore_avenue(project, tmp_path / "data", tmp_path / "work")


# ----------------------------------------------------------------------------- weights and switches
def test_weights_missing_lists_only_the_absent_files(tmp_path):
    (tmp_path / "a.pth").write_bytes(b"x")
    assert S.weights_missing(tmp_path, ["a.pth", "b.pth"]) == ["b.pth"]


def test_undefined_switch_is_reported_by_name():
    with pytest.raises(NameError, match="RUN_TEST"):
        S.require_switches({"RUN_PRECHECK": False}, ["RUN_PRECHECK", "RUN_TEST"])


# ----------------------------------------------------------------------------- notebook cells
def test_switch_cell_is_first_and_defines_every_switch_used_later():
    code = _cells()
    switch_cell = code[0]
    assert "SWITCHES" in switch_cell
    defined = {line.split("=")[0].strip() for line in switch_cell.splitlines()
               if line and not line.startswith((" ", "#")) and "=" in line}
    for name in ("MOUNT_DRIVE", "INSTALL_DEPS", "SETUP_ENVIRONMENT", "DOWNLOAD_WEIGHTS", "RUN_PRECHECK",
                 "RUN_FEATURES", "RUN_FIT_FREEZE", "RUN_TEST", "SAVE_TO_DRIVE", "CODE_DIR", "DATA_DIR",
                 "RUN_DIR", "PROJECT_FOLDER", "DRIVE_MYDRIVE", "PROJECT_DIR"):
        assert name in defined, name
    for flag in ("MOUNT_DRIVE", "INSTALL_DEPS", "SETUP_ENVIRONMENT", "DOWNLOAD_WEIGHTS", "RUN_PRECHECK",
                 "RUN_FEATURES", "RUN_FIT_FREEZE", "RUN_TEST", "SAVE_TO_DRIVE"):
        assert f"{flag} = False" in switch_cell, flag


def test_stage_calls_appear_only_in_the_execution_cell_and_in_order():
    code = _cells()
    exe = _cell("Stage execution")
    order = [exe.index(f"main([\"{s}\"") for s in ("precheck", "features", "fit-freeze", "test")]
    assert order == sorted(order)
    for c in code:
        if "Stage execution" not in c:
            assert "run_avenue.main" not in c
    # the test stage (the only label reader) is called nowhere before the execution cell
    assert all('["test"' not in c for c in code[:code.index(exe)])


def test_drive_cell_finds_the_project_whatever_its_capitals(tmp_path):
    (tmp_path / "HAD_Anomaly").mkdir()
    ns = {"MOUNT_DRIVE": False, "DRIVE_MYDRIVE": str(tmp_path), "PROJECT_FOLDER": "HAD_anomaly", "PROJECT_DIR": None}
    exec(compile(_cell("Google Drive: mount"), "drive_cell", "exec"), ns)
    assert ns["PROJECT_DIR"].name == "HAD_Anomaly"


def test_unpack_cell_refuses_an_old_bundle_and_unpacks_the_new_one(tmp_path, capsys):
    code_cell = _cell("Unpack the code bundle")
    project = tmp_path / "HAD_Anomaly"
    (project / "code").mkdir(parents=True)
    old = _bundle(project / "code" / "had_code.zip", ["src/data/colab_stage.py"])
    dest = tmp_path / "had_code"

    def run():
        ns = {"SETUP_ENVIRONMENT": True, "PROJECT_DIR": project, "CODE_DIR": str(dest), "Path": Path}
        exec(compile(code_cell, "unpack_cell", "exec"), ns)

    with pytest.raises(FileNotFoundError, match="older bundle"):
        run()
    assert not dest.exists()

    _bundle(project / "code" / "had_code_person_avenue.zip", list(S.CODE_MARKERS))
    run()
    assert all((dest / m).is_file() for m in S.CODE_MARKERS)
    capsys.readouterr()                                      # drop the first run's output
    run()
    assert "already unpacked" in capsys.readouterr().out     # same ZIP again: nothing is extracted
    assert old.is_file()                                     # the old ZIP is not touched


def test_unpack_cell_lists_match_the_module_constants():
    code_cell = _cell("Unpack the code bundle")
    ns = {}
    exec(compile(code_cell.split("if SETUP_ENVIRONMENT:")[0], "head", "exec"), ns)
    assert tuple(ns["CODE_ZIPS"]) == tuple(S.CODE_ZIPS)
    assert tuple(ns["CODE_MARKERS"]) == tuple(S.CODE_MARKERS)


# ----------------------------------------------------------------------------- Python 3.13 and the restart rule
def test_python_313_is_accepted_and_is_a_verified_version():
    assert S.check_python((3, 13, 18)) == "3.13.18"
    assert (3, 13) in S.VERIFIED_PYTHON and (3, 12) in S.VERIFIED_PYTHON


def test_python_check_message_names_the_verified_versions():
    with pytest.raises(RuntimeError, match="3.13 are verified"):
        S.check_python((3, 10, 12))


def test_notebook_pins_scikit_learn_and_checks_the_version_before_any_sklearn_import():
    cells = _cells()
    pin_cell = next(c for c in cells if "Python and scikit-learn" in c)
    assert 'PIN = "1.10.0"' in pin_cell
    assert 'f"scikit-learn=={PIN}"' in pin_cell                  # the install is the pinned version
    assert "incompatible scikit-learn is already loaded" in pin_cell
    assert 'sys.modules["sklearn"].__version__ != PIN' in pin_cell
    # the restart check is not conditional on INSTALL_DEPS: it runs on every execution of the cell
    restart_line = pin_cell.index('sys.modules["sklearn"].__version__ != PIN')
    install_line = pin_cell.index("if INSTALL_DEPS:")
    assert restart_line < install_line
    # no cell before this one imports scikit-learn, and no cell imports it at top level before the pin cell
    all_cells = cells
    pin_index = all_cells.index(pin_cell)
    for c in all_cells[:pin_index]:
        assert "import sklearn" not in c and "from sklearn" not in c


def test_setup_imports_do_not_load_scikit_learn():
    import subprocess
    import sys
    code = ("import sys; sys.path.insert(0, %r); "
            "import experiments.person_avenue.colab_setup, experiments.person_avenue.weights, src.data.colab_stage; "
            "print('sklearn' in sys.modules)") % str(PROJECT_ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"
