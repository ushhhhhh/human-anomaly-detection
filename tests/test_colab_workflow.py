"""Google Colab workflow: config overlay, staging helpers, code bundle and notebook structure.

Uses temporary folders and tiny synthetic archives only. Never touches datasets/ or outputs/.
"""
import ast
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from colab import build_code_bundle as bundle
from src.data import colab_stage as cs
from src.data.dataset_loader import get_adapter
from src.utils import PROJECT_ROOT, load_config

NB = PROJECT_ROOT / "colab" / "HAD_research_colab.ipynb"
COLAB_FILES = [NB, PROJECT_ROOT / "colab" / "README.md", PROJECT_ROOT / "configs" / "colab.yaml",
               PROJECT_ROOT / "src" / "data" / "colab_stage.py", PROJECT_ROOT / "colab" / "build_code_bundle.py"]


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ config overlay
def test_colab_config_changes_only_storage_paths():
    base = _flat(load_config("configs/config.yaml"))
    colab = _flat(load_config("configs/colab.yaml"))
    changed = {k for k in set(base) | set(colab) if base.get(k) != colab.get(k)}
    assert changed == {"project.output_dir", "project.cache_dir",
                       "datasets.ucsd_ped2.root", "datasets.avenue.root"}
    assert colab["project.output_dir"].startswith("/content/")
    assert colab["datasets.ucsd_ped2.root"] == "/content/data/ucsd_ped2"
    assert colab["datasets.avenue.root"] == "/content/data/avenue"


def test_colab_config_keeps_research_settings_identical():
    base = _flat(load_config("configs/config.yaml"))
    colab = _flat(load_config("configs/colab.yaml"))
    for key in ("model.pca_components", "model.knn_k", "postprocessing.threshold_percentile",
                "event_evaluation.tiou_threshold", "objective_3.target", "appearance.backbone",
                "project.device", "datasets.ucsd_ped2.frame_stride"):
        assert colab[key] == base[key], key


# ------------------------------------------------------------------ staging helpers
def test_read_expected_sha256_handles_both_checksum_formats(tmp_path):
    h1, h2 = "a" * 64, "b" * 64
    multi = tmp_path / "SHA256SUMS"
    multi.write_text(f"{h1}  Avenue_Dataset.zip\n{h2}  ground_truth_demo.zip\n", encoding="utf-8")
    assert cs.read_expected_sha256(multi, "Avenue_Dataset.zip") == h1
    assert cs.read_expected_sha256(multi, "ground_truth_demo.zip") == h2
    assert cs.read_expected_sha256(multi, "missing.zip") is None
    single = tmp_path / "x.tar.gz.sha256"
    single.write_text(f"{h1}  x.tar.gz\n", encoding="utf-8")
    assert cs.read_expected_sha256(single, "x.tar.gz") == h1
    bare = tmp_path / "bare.sha256"
    bare.write_text(f"{h2}\n", encoding="utf-8")
    assert cs.read_expected_sha256(bare, "anything.zip") == h2


def test_copy_resumable_continues_a_partial_copy(tmp_path):
    src = tmp_path / "big.bin"
    data = bytes(range(256)) * 5000
    src.write_bytes(data)
    dst = tmp_path / "work" / "big.bin"
    dst.parent.mkdir()
    dst.write_bytes(data[:300_000])          # interrupted copy
    cs.copy_resumable(src, dst)
    assert dst.read_bytes() == data


def test_copy_resumable_restarts_when_partial_is_larger_than_source(tmp_path):
    src = tmp_path / "small.bin"
    src.write_bytes(b"abc" * 100)
    dst = tmp_path / "small_copy.bin"
    dst.write_bytes(b"x" * 10_000)            # not a prefix of the source
    cs.copy_resumable(src, dst)
    assert dst.read_bytes() == src.read_bytes()


def _avenue_zip(tmp_path: Path, payload: bytes) -> Path:
    arc = tmp_path / "Avenue_Dataset.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("Avenue Dataset/training_videos/01.avi", payload)
        z.writestr("Avenue Dataset/testing_videos/01.avi", payload)
    return arc


def test_stage_avenue_extracts_once_and_skips_on_rerun(tmp_path):
    payload = b"video-bytes" * 50
    arc = _avenue_zip(tmp_path, payload)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{_sha(arc.read_bytes())}  Avenue_Dataset.zip\n", encoding="utf-8")
    dest, work = tmp_path / "data" / "avenue", tmp_path / "archives"

    first = cs.stage_dataset("avenue", arc, dest, work, sums)
    assert first["status"] == "staged" and first["sha256_checked"] is True and first["files"] == 2
    assert (dest / "Avenue Dataset" / "training_videos" / "01.avi").read_bytes() == payload

    second = cs.stage_dataset("avenue", arc, dest, work, sums)
    assert second["status"] == "already staged, skipped"


def _gt_zip(tmp_path: Path) -> Path:
    """Stand-in for ground_truth_demo.zip: label masks plus a demo copy of the videos."""
    arc = tmp_path / "ground_truth_demo.zip"
    with zipfile.ZipFile(arc, "w") as z:
        for i in (1, 2, 3):
            z.writestr(f"ground_truth_demo/testing_label_mask/{i}_label.mat", b"mat%d" % i)
        z.writestr("ground_truth_demo/testing_videos/01.avi", b"demo-video")
        z.writestr("ground_truth_demo/Readme.txt", b"readme")
    return arc


def test_stage_avenue_labels_extracts_only_the_masks(tmp_path):
    arc = _gt_zip(tmp_path)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{_sha(arc.read_bytes())}  ground_truth_demo.zip\n", encoding="utf-8")
    dest, work = tmp_path / "data" / "avenue", tmp_path / "archives"

    first = cs.stage_avenue_labels(arc, dest, work, sums)
    assert first["status"] == "staged" and first["files"] == 3 and first["sha256_checked"] is True
    assert sorted(p.name for p in (dest / "testing_label_mask").iterdir()) == \
        ["1_label.mat", "2_label.mat", "3_label.mat"]
    assert not (dest / "ground_truth_demo").exists()      # demo videos and readme are not extracted

    second = cs.stage_avenue_labels(arc, dest, work, sums)
    assert second["status"] == "already staged, skipped"


def _write_avenue_tree(root: Path, with_labels: bool) -> None:
    """The layout Colab produces: Avenue_Dataset.zip extracted under root, so every folder sits
    inside 'Avenue Dataset/'. Labels (when present) are staged next to it as testing_label_mask/.
    Video files are empty: the loaders and checks only count them."""
    base = root / "Avenue Dataset"
    for sub, n in (("training_videos", 16), ("testing_videos", 21)):
        (base / sub).mkdir(parents=True)
        for i in range(1, n + 1):
            (base / sub / f"{i:02d}.avi").write_bytes(b"")
    for sub in ("training_vol", "testing_vol"):
        (base / sub).mkdir()
        (base / sub / "vol01.mat").write_bytes(b"")
    if with_labels:
        mask_dir = root / "testing_label_mask"
        mask_dir.mkdir(parents=True)
        for i in range(1, 22):
            vol = np.empty((1, 5), dtype=object)
            for f in range(5):
                # test video 01 has one anomalous frame (index 2); the others are normal
                vol[0, f] = np.ones((4, 4), np.uint8) if (i == 1 and f == 2) else np.zeros((4, 4), np.uint8)
            savemat(str(mask_dir / f"{i}_label.mat"), {"volLabel": vol})


def test_avenue_nested_colab_layout_is_ready_and_labels_are_read(tmp_path):
    cfg = load_config("configs/colab.yaml")
    root = tmp_path / "avenue"
    _write_avenue_tree(root, with_labels=True)
    cfg["datasets"]["avenue"]["root"] = str(root)

    row = cs.check_datasets(cfg, keys=("avenue",))[0]
    assert row["ready"] is True and row["train"] == 16 and row["test"] == 21, row
    assert row["note"] == ""

    test_video = get_adapter("avenue", cfg).test_videos()[0]
    assert test_video.video_id == "01"
    assert test_video.frame_labels.tolist() == [0, 0, 1, 0, 0]


def test_avenue_without_labels_says_the_labels_are_missing(tmp_path):
    cfg = load_config("configs/colab.yaml")
    root = tmp_path / "avenue"
    _write_avenue_tree(root, with_labels=False)
    cfg["datasets"]["avenue"]["root"] = str(root)

    row = cs.check_datasets(cfg, keys=("avenue",))[0]
    assert row["ready"] is False
    assert "testing_label_mask" in row["note"] and "ground_truth_demo.zip" in row["note"]


def test_stage_ucsd_extracts_only_ped2(tmp_path):
    arc = tmp_path / "UCSD_Anomaly_Dataset.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        for name in ("UCSD_Anomaly_Dataset/UCSDped2/Train/Train001/000.tif",
                     "UCSD_Anomaly_Dataset/UCSDped1/Train/Train001/000.tif"):
            data = b"frame"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sums = tmp_path / "UCSD_Anomaly_Dataset.tar.gz.sha256"
    sums.write_text(f"{_sha(arc.read_bytes())}  UCSD_Anomaly_Dataset.tar.gz\n", encoding="utf-8")
    dest = tmp_path / "data" / "ucsd_ped2"
    res = cs.stage_dataset("ucsd_ped2", arc, dest, tmp_path / "archives", sums)
    assert res["status"] == "staged" and res["files"] == 1
    assert (dest / "UCSDped2" / "Train" / "Train001" / "000.tif").is_file()
    assert not (dest / "UCSDped1").exists()


def test_checksum_mismatch_refuses_to_extract(tmp_path):
    arc = _avenue_zip(tmp_path, b"data")
    sums = tmp_path / "SHA256SUMS"
    sums.write_text(f"{'0' * 64}  Avenue_Dataset.zip\n", encoding="utf-8")
    dest = tmp_path / "data" / "avenue"
    with pytest.raises(IOError, match="SHA-256 mismatch"):
        cs.stage_dataset("avenue", arc, dest, tmp_path / "archives", sums)
    assert not (dest / "Avenue Dataset").exists()
    assert not (dest / ".staged_avenue.json").exists()
    assert not (tmp_path / "archives" / arc.name).exists()     # bad partial copy removed


def test_missing_archive_is_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="archive not found"):
        cs.stage_dataset("avenue", tmp_path / "nope.zip", tmp_path / "d", tmp_path / "w")


def test_drive_inputs_report_names_missing_files(tmp_path):
    present = tmp_path / "Avenue_Dataset.zip"
    present.write_bytes(b"x")
    lines = cs.drive_inputs_report({"Avenue": (present, None), "UCSD": (tmp_path / "gone.tar.gz", None)})
    assert lines[0].startswith("[OK]") and "no checksum file" in lines[0]
    assert lines[1].startswith("[MISSING]") and "gone.tar.gz" in lines[1]


def test_check_datasets_is_not_ready_for_empty_folders(tmp_path):
    cfg = load_config("configs/colab.yaml")
    cfg["datasets"]["ucsd_ped2"]["root"] = str(tmp_path / "empty_ped2")
    cfg["datasets"]["avenue"]["root"] = str(tmp_path / "empty_avenue")
    rows = cs.check_datasets(cfg)
    assert [r["ready"] for r in rows] == [False, False]
    assert all(r["train"] == 0 and r["test"] == 0 for r in rows)


def test_save_run_copies_results_without_cache_and_never_overwrites(tmp_path):
    out = tmp_path / "outputs"
    (out / "metrics" / "objective_1").mkdir(parents=True)
    (out / "metrics" / "objective_1" / "summary.md").write_text("summary", encoding="utf-8")
    (out / "checkpoints").mkdir()
    (out / "checkpoints" / "ckpt.pkl").write_bytes(b"model")
    (out / "cache").mkdir()
    (out / "cache" / "big.npz").write_bytes(b"cache")
    (out / "RESULTS.md").write_text("results", encoding="utf-8")
    runs = tmp_path / "runs"

    dest = cs.save_run_to_drive(out, runs, stamp="20261214_120000")
    assert dest.name == "run_20261214_120000"
    assert (dest / "metrics" / "objective_1" / "summary.md").read_text(encoding="utf-8") == "summary"
    assert (dest / "checkpoints" / "ckpt.pkl").exists()
    assert not (dest / "cache").exists()
    with pytest.raises(FileExistsError):
        cs.save_run_to_drive(out, runs, stamp="20261214_120000")
    assert (dest / "RESULTS.md").read_text(encoding="utf-8") == "results"


# ------------------------------------------------------------------ code bundle
def test_bundle_has_required_code_and_no_data(tmp_path):
    out = tmp_path / "had_code.zip"
    manifest = bundle.build(PROJECT_ROOT, out)
    names = zipfile.ZipFile(out).namelist()
    for required in ("main.py", "configs/config.yaml", "configs/colab.yaml", "src/utils.py",
                     "experiments/common.py", "experiments/objective_1/run_objective_1.py",
                     "experiments/objective_3/run_objective_3.py", "BUNDLE_MANIFEST.json"):
        assert required in names, required
    forbidden_top = {"datasets", "outputs", "outputs_synthetic", "app_data", "app", "tests", "models",
                     ".venv", ".pose-venv", ".git"}
    assert not [n for n in names if n.split("/")[0] in forbidden_top]
    assert not [n for n in names if n.lower().endswith((".pkl", ".pt", ".pth", ".tif", ".bmp", ".avi", ".mp4",
                                                        ".zip", ".csv", ".png", ".jpg", ".npz", ".mat"))]
    assert manifest["files"] == len(names) - 1          # every entry except the manifest itself


def test_bundle_reports_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="required file missing"):
        bundle.collect(tmp_path)


def test_bundle_imports_from_an_extracted_copy(tmp_path):
    out = tmp_path / "had_code.zip"
    bundle.build(PROJECT_ROOT, out)
    dest = tmp_path / "extracted"
    zipfile.ZipFile(out).extractall(dest)
    code = ("import main, src.training.train, src.data.colab_stage, experiments.common;"
            "import experiments.objective_1.run_objective_1, experiments.objective_2.run_objective_2,"
            "experiments.objective_3.run_objective_3; print('ok')")
    res = subprocess.run([sys.executable, "-c", code], cwd=dest, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr[-800:]


# ------------------------------------------------------------------ notebook and files
def test_notebook_is_valid_and_every_heavy_step_starts_disabled():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code_cells:
        ast.parse(src)                                            # every code cell is valid Python
    text = "\n".join(code_cells)
    # the flag assignments are the only lines that start with the flag name
    for flag in ("STAGE_DATASETS", "RUN_OBJECTIVES", "SAVE_TO_DRIVE"):
        assignments = re.findall(rf"^{flag}\s*=\s*(\w+)", text, flags=re.M)
        assert assignments == ["False"], (flag, assignments)
    assert "from google.colab import drive" in text and "drive.mount(" in text
    assert "configs/colab.yaml" in text


def test_colab_files_contain_no_email_address_or_credentials():
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    secrets = re.compile(r"(api[_-]?key|secret|access[_-]?token|ya29\.|AKIA[0-9A-Z]{12})", re.I)
    for path in COLAB_FILES:
        text = path.read_text(encoding="utf-8")
        assert not email.search(text), f"email-like text in {path.name}"
        assert not secrets.search(text), f"credential-like text in {path.name}"


def test_notebook_never_downloads_datasets_from_the_internet():
    text = NB.read_text(encoding="utf-8")
    for pattern in ("wget ", "curl ", "urlretrieve", "requests.get", "gdown", "kaggle "):
        assert pattern not in text, pattern


def test_bundle_includes_the_person_avenue_experiment_and_no_app_code(tmp_path):
    out = tmp_path / "had_code.zip"
    bundle.build(PROJECT_ROOT, out)
    names = zipfile.ZipFile(out).namelist()
    for required in ("experiments/person_avenue/evaluate.py", "experiments/person_avenue/run_avenue.py",
                     "experiments/person_avenue/avenue_person_experiment.ipynb",
                     "experiments/person_avenue/persons.py", "configs/person_avenue.yaml"):
        assert required in names, required
    assert not [n for n in names if n.split("/")[0] == "app"]
    assert not [n for n in names if "__pycache__" in n]


def test_bundle_imports_the_person_avenue_experiment_from_an_extracted_copy(tmp_path):
    out = tmp_path / "had_code.zip"
    bundle.build(PROJECT_ROOT, out)
    dest = tmp_path / "extracted_experiment"
    zipfile.ZipFile(out).extractall(dest)
    code = ("import experiments.person_avenue.protocol, experiments.person_avenue.masks, "
            "experiments.person_avenue.persons, experiments.person_avenue.app_rule, "
            "experiments.person_avenue.evaluate, experiments.person_avenue.features, "
            "experiments.person_avenue.run_avenue; print('ok')")
    res = subprocess.run([sys.executable, "-c", code], cwd=dest, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr[-800:]
