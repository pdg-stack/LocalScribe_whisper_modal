"""Job history database: snapshots, events, pruning, restart handling."""

from __future__ import annotations

import json

from backend import job_store
from tests.conftest import PHASES, make_snapshot


def test_create_and_read_back_snapshot(store):
    store.create_job("j1", make_snapshot(), PHASES)
    job = store.get_job("j1")
    assert job["status"] == "running"
    assert job["file_count"] == 2
    assert job["total_bytes"] == 1_500
    assert job["snapshot"]["folder_path"] == "D:\\media"
    assert job["phases"]["total"]["sec"] == 10.0


def test_unknown_job(store):
    assert store.get_job("nope") is None
    assert not store.job_exists("nope")


def test_events_round_trip_in_order(store):
    store.create_job("j1", make_snapshot(), PHASES)
    for i in range(5):
        store.append_event("j1", i, {"event": "log", "text": f"line {i}"})
    texts = [e["text"] for e in store.get_events("j1")]
    assert texts == [f"line {i}" for i in range(5)]
    assert [e["text"] for e in store.get_events("j1", after_seq=2)] == ["line 3", "line 4"]


def test_progress_events_are_batched_but_never_lost_or_reordered(store):
    store.create_job("j1", make_snapshot(), PHASES)
    store.append_event("j1", 0, {"event": "log", "text": "start"})
    store.append_event("j1", 1, {"event": "progress", "percent": 1})
    store.append_event("j1", 2, {"event": "progress", "percent": 2})
    # Not yet written to disk (batched)...
    raw = store._conn.execute("SELECT COUNT(*) FROM job_events").fetchone()[0]
    assert raw < 3
    # ...but a reader still sees all of them, in order.
    assert [e.get("percent", e.get("text")) for e in store.get_events("j1")] == ["start", 1, 2]
    # A non-progress event flushes everything buffered before it.
    store.append_event("j1", 3, {"event": "progress", "percent": 3})
    store.append_event("j1", 4, {"event": "log", "text": "end"})
    assert store._conn.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 5


def test_finish_job_records_status_and_result(store):
    store.create_job("j1", make_snapshot(), PHASES)
    store.append_event("j1", 0, {"event": "progress", "percent": 50})
    store.finish_job("j1", "completed", {"succeeded": 2})
    job = store.get_job("j1")
    assert job["status"] == "completed"
    assert job["finished_at"]
    assert job["result"] == {"succeeded": 2}
    assert len(store.get_events("j1")) == 1  # buffered progress was flushed


def test_list_is_newest_first(store):
    for i in range(3):
        store.create_job(f"j{i}", make_snapshot(), PHASES)
    assert [j["id"] for j in store.list_jobs()] == ["j2", "j1", "j0"]
    assert [j["id"] for j in store.list_jobs(limit=2)] == ["j2", "j1"]


def test_prunes_to_max_jobs_and_deletes_their_events(tmp_path):
    s = job_store.JobStore(tmp_path / "p.db", max_jobs=3)
    try:
        for i in range(5):
            s.create_job(f"j{i}", make_snapshot(), PHASES)
            s.append_event(f"j{i}", 0, {"event": "log", "text": "x"})
            s.finish_job(f"j{i}", "completed", {})
        ids = [j["id"] for j in s.list_jobs()]
        assert ids == ["j4", "j3", "j2"]
        assert s.get_events("j0") == []
        assert s._conn.execute("SELECT COUNT(DISTINCT job_id) FROM job_events").fetchone()[0] == 3
    finally:
        s.close()


def test_pruning_never_removes_a_running_job(tmp_path):
    s = job_store.JobStore(tmp_path / "p.db", max_jobs=2)
    try:
        s.create_job("old_running", make_snapshot(), PHASES)  # never finished
        for i in range(4):
            s.create_job(f"j{i}", make_snapshot(), PHASES)
            s.finish_job(f"j{i}", "completed", {})
        ids = {j["id"] for j in s.list_jobs()}
        assert "old_running" in ids
        assert "j0" not in ids
    finally:
        s.close()


def test_restart_marks_running_jobs_interrupted(store):
    store.create_job("j1", make_snapshot(), PHASES)
    store.append_event("j1", 0, {"event": "log", "text": "working"})
    store.create_job("j2", make_snapshot(), PHASES)
    store.finish_job("j2", "completed", {})

    assert store.mark_interrupted() == 1

    assert store.get_job("j1")["status"] == "interrupted"
    assert store.get_job("j2")["status"] == "completed"
    assert store.get_events("j1")[-1]["event"] == "interrupted"
    assert store.running_ids() == []
    assert store.mark_interrupted() == 0  # idempotent


def test_history_survives_reopening_the_database(tmp_path):
    path = tmp_path / "reopen.db"
    s = job_store.JobStore(path)
    s.create_job("j1", make_snapshot(), PHASES)
    s.append_event("j1", 0, {"event": "log", "text": "hello"})
    s.finish_job("j1", "completed", {"succeeded": 1})
    s.close()

    s2 = job_store.JobStore(path)
    try:
        assert s2.get_job("j1")["status"] == "completed"
        assert s2.get_events("j1")[0]["text"] == "hello"
    finally:
        s2.close()


def test_no_token_can_reach_the_database(store):
    from backend.main import build_snapshot
    from backend.models import TranscribeRequest

    req = TranscribeRequest(
        folder_path="D:\\media", files=[], model="small", formats=["txt"], execution="modal", gpu="L4",
        modal_token_id="TOKEN_ID_SECRET", modal_token_secret="TOKEN_SECRET_VALUE", hf_token="HF_TOKEN_VALUE",
    )
    store.create_job("j1", build_snapshot(req, []), PHASES)
    dump = json.dumps(store.get_job("j1"))
    for secret in ("TOKEN_ID_SECRET", "TOKEN_SECRET_VALUE", "HF_TOKEN_VALUE"):
        assert secret not in dump
