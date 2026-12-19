"""Tests for the Guns dataset-category context (app/dataset_context.py). Synthetic files only."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from app import dataset_context as dc


def _manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relative_path", "folder", "sha256"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _video(path, payload):
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_guns_row_matches_by_hash(tmp_path):
    v = tmp_path / "clip.mp4"
    sha = _video(v, b"guns-clip-bytes")
    m = _manifest(tmp_path / "m.csv", [{"relative_path": "x", "folder": "guns", "sha256": sha}])
    ctx = dc.compute(v, m)
    assert ctx["category"] == "guns"
    assert ctx["sha256"] == sha
    assert ctx["detector"] == "none"


def test_fights_and_walking_rows_do_not_match(tmp_path):
    v = tmp_path / "clip.mp4"
    sha = _video(v, b"fight-clip-bytes")
    m = _manifest(tmp_path / "m.csv", [
        {"relative_path": "f", "folder": "fights", "sha256": sha},
        {"relative_path": "w", "folder": "walking", "sha256": "ab" * 32},
    ])
    ctx = dc.compute(v, m)
    assert ctx["category"] is None
    assert ctx["matched_by"] is None


def test_filename_alone_never_marks_a_video_as_guns(tmp_path):
    v = tmp_path / "guns_named_clip.mp4"
    _video(v, b"unrelated-bytes")
    m = _manifest(tmp_path / "m.csv", [{"relative_path": "g", "folder": "guns", "sha256": "cd" * 32}])
    assert dc.compute(v, m)["category"] is None


def test_missing_manifest_gives_no_category(tmp_path):
    v = tmp_path / "clip.mp4"
    _video(v, b"bytes")
    assert dc.compute(v, tmp_path / "absent.csv")["category"] is None


def test_manifest_rows_without_hash_are_ignored(tmp_path):
    m = _manifest(tmp_path / "m.csv", [{"relative_path": "g", "folder": "guns", "sha256": ""}])
    assert dc.guns_hashes(m) == set()


def test_for_analysis_caches_and_leaves_other_files_alone(tmp_path):
    result_dir = tmp_path / "a1"
    result_dir.mkdir()
    sha = _video(result_dir / "vid.mp4", b"guns-bytes")
    m = _manifest(tmp_path / "m.csv", [{"relative_path": "g", "folder": "guns", "sha256": sha}])
    (result_dir / "result.json").write_text('{"keep": true}', encoding="utf-8")
    first = dc.for_analysis(result_dir, "vid.mp4", m)
    assert first["category"] == "guns"
    assert json.loads((result_dir / dc.CONTEXT_FILE).read_text(encoding="utf-8"))["category"] == "guns"
    # cached: the manifest is no longer needed
    assert dc.for_analysis(result_dir, "vid.mp4", tmp_path / "gone.csv")["category"] == "guns"
    assert (result_dir / "result.json").read_text(encoding="utf-8") == '{"keep": true}'


def test_for_analysis_without_video_returns_none(tmp_path):
    result_dir = tmp_path / "empty"
    result_dir.mkdir()
    assert dc.for_analysis(result_dir, "missing.mp4", tmp_path / "m.csv") is None


def _app_js_eval(expressions: str):
    """Load app/static/app.js into a stub DOM (Node, vm) and evaluate `expressions` in its scope."""
    import subprocess, os
    script = os.path.join(os.path.dirname(__file__), "..", "app", "static", "app.js")
    code = (
        "process.on('unhandledRejection',()=>{});const fs=require('fs'),vm=require('vm');"
        "const src=fs.readFileSync(process.argv[1],'utf8');"
        "const el=()=>({innerHTML:'',dataset:{},querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},classList:{add(){},remove(){},toggle(){}},focus(){},style:{},setAttribute(){},scrollIntoView(){}});"
        "const ctx={document:{querySelector:()=>el(),querySelectorAll:()=>[],addEventListener(){},getElementById:()=>null,createElement:el},window:{addEventListener(){}},location:{hash:''},fetch:async()=>({ok:true,json:async()=>[]}),console,setTimeout:()=>0,clearTimeout(){},setInterval:()=>0,clearInterval(){}};"
        "vm.createContext(ctx);vm.runInContext(src,ctx);"
        f"process.stdout.write(JSON.stringify({expressions}));"
    )
    try:
        out = subprocess.run(["node", "-e", code, script], capture_output=True, timeout=60)
    except FileNotFoundError:
        pytest.skip("node is not installed")
    assert out.stdout.strip(), out.stderr.decode("utf-8", "replace")[:500]
    return json.loads(out.stdout.decode("utf-8"))


def test_research_note_is_grey_informational_and_guns_only():
    data = _app_js_eval("{g:ctx.researchDatasetNote({category:'guns'}),n:ctx.researchDatasetNote({category:null}),"
                        "u:ctx.researchDatasetNote(undefined)}")
    assert data["n"] == "" and data["u"] == ""
    g = data["g"]
    assert "dataset-note research-only" in g and "Research only" in g
    assert "not a detection result" in g
    assert "firearm-alert" not in g and 'role="alert"' not in g
    assert "FIREARM" not in g.upper().replace("FIREARM DETECTOR", "")  # no red firearm alert wording


def test_red_firearm_alert_and_guns_wording_are_removed_from_the_dashboard():
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "app.js").read_text(encoding="utf-8")
    css = (Path(__file__).resolve().parents[1] / "app" / "static" / "app.css").read_text(encoding="utf-8")
    for token in ("FIREARM-RELATED", "firearm-alert", "gunsWording", "GUNS_LABEL", "firearmBanner"):
        assert token not in js and token not in css, token


def test_dataset_labels_are_off_by_default():
    from src.utils import load_config
    assert dc.labels_enabled(load_config("configs/app.yaml")) is False
    assert dc.labels_enabled({}) is False
    assert dc.labels_enabled({"research": {"dataset_labels": True}}) is True
