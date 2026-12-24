"""GET /api/jobs, /api/jobs/running, /api/jobs/{id}."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from backend import jobs, main
from tests.conftest import PHASES, done_event, make_snapshot


def test_list_is_newest_first_with_summary_fields(store):
    for i, status in enumerate(["completed", "cancelled", "failed"]):
        store.create_job(f"j{i}", make_snapshot(), PHASES)
        store.finish_job(f"j{i}", status, done_event(total_sec=10 + i))
    with TestClient(main.app) as client:
        body = client.get("/api/jobs").json()
    assert [j["id"] for j in body["jobs"]] == ["j2", "j1", "j0"]
    first = body["jobs"][0]
    assert first["status"] == "failed"
    assert first["file_count"] == 2
    assert first["total_bytes"] == 1_500
    assert first["model"] == "small" and first["execution"] == "local"
    assert first["result"]["total_sec"] == 12
    assert "snapshot" not in first  # the list stays light
    assert body["max_running"] == 3


def test_running_endpoint_is_not_mistaken_for_a_job_id(store):
    with TestClient(main.app) as client:
        res = client.get("/api/jobs/running")
    assert res.status_code == 200
    assert res.json() == {"count": 0, "ids": [], "max": 3}


def test_running_endpoint_counts_live_jobs(store, monkeypatch):
    async def fake_run(job, *a, **k):
        await asyncio.Event().wait()

    monkeypatch.setattr(main, "run_job_safe", fake_run)
    monkeypatch.setattr(main, "compute_steps", lambda *a, **k: [])
    monkeypatch.setattr(main, "aggregate_phases", lambda *a, **k: [])
    body = {"folder_path": "D:\\m", "files": [{"path": "a.mp3", "type": "audio", "duration_sec": 1, "size_bytes": 5}],
            "model": "small", "formats": ["txt"], "execution": "local"}
    with TestClient(main.app) as client:
        job_id = client.post("/api/transcribe", json=body).json()["job_id"]
        running = client.get("/api/jobs/running").json()
        detail = client.get(f"/api/jobs/{job_id}").json()
    assert running["count"] == 1 and running["ids"] == [job_id]
    assert detail["live"] is True
    assert detail["status"] == "running"


def test_job_detail_has_snapshot_phases_and_result(store):
    store.create_job("j1", make_snapshot(), PHASES)
    store.finish_job("j1", "completed", done_event())
    with TestClient(main.app) as client:
        body = client.get("/api/jobs/j1").json()
    assert body["snapshot"]["files"][0]["path"] == "a.mp4"
    assert body["phases"]["total"]["sec"] == 10.0
    assert body["result"]["succeeded"] == 2
    assert body["live"] is False


def test_unknown_job_detail_is_404(store):
    with TestClient(main.app) as client:
        assert client.get("/api/jobs/nope").status_code == 404
