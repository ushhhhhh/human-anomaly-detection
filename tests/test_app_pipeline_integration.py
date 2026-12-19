"""Backend integration: upload handlers, queue, pipeline and the stored result.

The FastAPI handlers are called directly (no HTTP client is installed in this environment), with an
UploadFile wrapped around the bytes. The server is imported once per module against a temporary data
folder (HAD_APP_DATA_DIR), so no test touches app_data/app.db.
"""
import asyncio
import io
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException, UploadFile

from app import pipeline
from src.utils import PROJECT_ROOT, load_config

# Video analysis needs the UCSD Ped2 research checkpoint (git-ignored; trained by the teammate, see TEAMMATE_SETUP.md).
needs_ped2_checkpoint = pytest.mark.skipif(
    not (PROJECT_ROOT / "outputs" / "checkpoints" / "ucsd_ped2_appearance_motion.pkl").is_file(),
    reason="Ped2 research checkpoint not trained on this machine (see TEAMMATE_SETUP.md, section 6)")


def _upload(name: str, data: bytes) -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=name)


def _jpeg(h=120, w=160) -> bytes:
    img = np.full((h, w, 3), 128, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _clip_bytes(tmp_path: Path, n=60, fps=10, size=(160, 120), name="clip.avi") -> bytes:
    """A moving dark square on a grey background, long enough for the anomaly model (min 4 s)."""
    path = tmp_path / name
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for t in range(n):
        img = np.full((size[1], size[0], 3), 128, np.uint8)
        x = (5 + 2 * t) % (size[0] - 20)
        img[40:60, x:x + 20] = 30
        vw.write(img)
    vw.release()
    return path.read_bytes()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("integration_app_data")
    old = os.environ.get("HAD_APP_DATA_DIR")
    os.environ["HAD_APP_DATA_DIR"] = str(data_dir)
    sys.modules.pop("app.server", None)
    try:
        import app.server as srv
        yield srv
    finally:
        sys.modules.pop("app.server", None)
        if old is None:
            os.environ.pop("HAD_APP_DATA_DIR", None)
        else:
            os.environ["HAD_APP_DATA_DIR"] = old


def _newest(server, filename):
    rows = [r for r in server.STORE.list(1000) if r["filename"] == filename]
    assert rows, f"no analysis row for {filename}"
    return rows[0]


# ---------------------------------------------------------------- image failures
def test_unreadable_image_is_a_422_and_the_row_ends_failed(server):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_image_ep(file=_upload("bad_photo.jpg", b"not an image at all" * 20)))
    assert exc.value.status_code == 422
    row = _newest(server, "bad_photo.jpg")
    assert row["status"] == "failed"
    assert "not a readable image" in row["error"]


def test_unexpected_image_error_is_a_500_and_never_stays_running(server, monkeypatch):
    def exploding_analyze(*args, **kwargs):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(pipeline, "analyze_image", exploding_analyze)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_image_ep(file=_upload("crash_case.jpg", _jpeg())))
    assert exc.value.status_code == 500
    assert "detector exploded" in exc.value.detail
    row = _newest(server, "crash_case.jpg")
    assert row["status"] == "failed"                       # a final status, not "running"
    assert "detector exploded" in row["error"]


def test_empty_image_upload_is_rejected_without_creating_a_row(server):
    before = len(server.STORE.list(1000))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_image_ep(file=_upload("empty.jpg", b"")))
    assert exc.value.status_code == 400
    assert len(server.STORE.list(1000)) == before


def test_unsupported_image_type_is_415(server):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_image_ep(file=_upload("animation.gif", _jpeg())))
    assert exc.value.status_code == 415


def test_valid_image_completes_with_a_done_row_and_a_result(server):
    res = asyncio.run(server.analyze_image_ep(file=_upload("plain_scene.jpg", _jpeg())))
    assert res["status"] == "done", res.get("error")
    assert res["result"]["kind"] == "image"
    assert isinstance(res["result"]["decision"]["status"], str) and res["result"]["decision"]["status"]
    assert res["result"]["people_count"] == 0             # a flat grey image has no people in it


# ---------------------------------------------------------------- video failures
def test_corrupt_video_is_a_422_and_leaves_no_staged_file(server):
    staged_before = set(server.STORE.tmp_dir.iterdir())
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_video_ep(file=_upload("broken.mp4", b"\x00garbage" * 200)))
    assert exc.value.status_code == 422
    assert set(server.STORE.tmp_dir.iterdir()) - staged_before == set()


def test_empty_video_upload_is_rejected(server):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.analyze_video_ep(file=_upload("empty.mp4", b"")))
    assert exc.value.status_code == 400


@needs_ped2_checkpoint
def test_truncated_video_reports_where_decoding_stopped(tmp_path):
    data = _clip_bytes(tmp_path, n=60)
    cut = tmp_path / "truncated.avi"
    cut.write_bytes(data[: int(len(data) * 0.45)])        # the file ends early, as a damaged copy would
    cfg = load_config(PROJECT_ROOT / "configs" / "app.yaml")
    for lane in ("activity", "posture", "gesture", "camera"):   # keep the decode check fast: main path only
        cfg[lane]["enabled"] = False
    try:
        res = pipeline.analyze_video(cut, tmp_path / "out", cfg, progress=lambda p, m: None)
    except pipeline.AnalysisError as exc:
        # acceptable only if the file cannot be opened at all, and then the user gets a clear message
        assert "could not be opened" in str(exc) or "No frames" in str(exc)
        return
    assert res["decode_warning"] is not None
    assert "Decoding stopped at frame" in res["decode_warning"]
    assert res["frames_analysed"] < 60


# ---------------------------------------------------------------- full workflow
@needs_ped2_checkpoint
def test_video_upload_is_analysed_end_to_end_through_the_queue(server, tmp_path, monkeypatch):
    light_cfg = server._video_cfg

    def without_experimental_lanes(options):
        cfg = light_cfg(options)
        cfg["activity"]["enabled"] = False       # slow on CPU; covered by its own tests
        cfg["posture"]["enabled"] = False
        return cfg

    monkeypatch.setattr(server, "_video_cfg", without_experimental_lanes)
    data = _clip_bytes(tmp_path, n=60, name="walk.avi")
    resp = asyncio.run(server.analyze_video_ep(file=_upload("walk.avi", data), speed="fast", sensitivity="default"))
    aid = resp["id"]
    assert resp["status"] == "queued" and resp["video"]["fps"] > 0

    deadline = time.time() + 300
    row = server.STORE.get(aid)
    while row["status"] not in ("done", "failed", "cancelled") and time.time() < deadline:
        time.sleep(0.5)
        row = server.STORE.get(aid)
    assert row["status"] == "done", row.get("error")

    res = server.STORE.result(aid)
    assert res["kind"] == "video"
    assert res["decision"]["status"]                       # a decision was produced
    assert res["anomaly"]["status"] in ("ok", "insufficient_evidence")
    assert res["decode_warning"] is None                   # the clip is intact
    assert res["frames_analysed"] == 60

    detail = server.get_analysis(aid)                     # what the frontend polls
    assert detail["status"] == "done" and detail["result"]["kind"] == "video"
    assert isinstance(detail["alerts"], list)
    csv_resp = server.report_csv(aid)
    assert csv_resp.media_type == "text/csv"
    assert server.delete_analysis(aid) == {"deleted": aid}
    assert server.STORE.get(aid) is None
