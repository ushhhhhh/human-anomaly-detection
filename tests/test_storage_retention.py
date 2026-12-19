"""Image analyses are kept until the user explicitly deletes them.

These tests use a temporary data folder only; they never open app_data/app.db.
"""
from app.decision import decide_image
from app.storage import Store


def _image_result(people: int, concern: list[dict]) -> dict:
    d = decide_image(people, concern)
    return {"kind": "image", "people_count": people, "concern_objects": concern,
            "annotated": "annotated.jpg", "decision": d}


def _finished_image(st: Store, aid: str, people: int, concern: list[dict]) -> None:
    st.create(aid, "image", f"{aid}.jpg", {})
    st.result_dir(aid).mkdir(parents=True, exist_ok=True)
    st.finish(aid, _image_result(people, concern))


def test_image_analysis_survives_store_restart(tmp_path):
    st = Store(tmp_path)
    _finished_image(st, "img000000001", 2, [])
    _finished_image(st, "img000000002", 0, [{"label": "knife", "score": 0.7, "box": [0, 0, 1, 1]}])

    restarted = Store(tmp_path)   # same folder, as after a server restart
    rows = {r["id"]: r for r in restarted.list(100)}
    assert {"img000000001", "img000000002"} <= set(rows)
    assert rows["img000000001"]["status"] == "done"
    assert rows["img000000001"]["kind"] == "image"
    assert rows["img000000001"]["decision"] == "normal"
    assert rows["img000000002"]["decision"] == "potentially_suspicious"
    assert restarted.result("img000000001")["kind"] == "image"          # result.json kept
    assert [a["analysis_id"] for a in restarted.alerts()] == ["img000000002"]  # alert kept


def test_restart_does_not_touch_finished_images(tmp_path):
    st = Store(tmp_path)
    _finished_image(st, "img000000003", 1, [])
    before = dict(st.get("img000000003"))
    Store(tmp_path)               # repeated start-up
    Store(tmp_path)
    after = dict(Store(tmp_path).get("img000000003"))
    assert after == before


def test_only_explicit_delete_removes_an_image_analysis(tmp_path):
    st = Store(tmp_path)
    _finished_image(st, "img000000004", 0, [])
    Store(tmp_path)               # a restart in between removes nothing
    assert st.get("img000000004") is not None
    st.delete("img000000004")
    assert Store(tmp_path).get("img000000004") is None
