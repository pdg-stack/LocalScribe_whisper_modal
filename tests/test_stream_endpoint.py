"""GET /api/jobs/{id}/stream: live replay, finished-job replay, 404."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend import jobs
from backend.main import app
from tests.conftest import PHASES, done_event, make_snapshot


def _parse(sse_text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in sse_text.splitlines() if line.startswith("data: ")]


def test_unknown_job_is_404(store):
    with TestClient(app) as client:
        assert client.get("/api/jobs/does-not-exist/stream").status_code == 404


def test_finished_job_is_replayed_from_history(store):
    store.create_job("past", make_snapshot(), PHASES)
    store.append_event("past", 0, {"event": "log", "text": "hello"})
    store.append_event("past", 1, done_event())
    store.finish_job("past", "completed", done_event())

    with TestClient(app) as client:
        res = client.get("/api/jobs/past/stream")
    assert res.status_code == 200
    assert [e["event"] for e in _parse(res.text)] == ["log", "done"]


def test_interrupted_job_replay_ends_with_interrupted_event(store):
    store.create_job("old", make_snapshot(), PHASES)
    store.append_event("old", 0, {"event": "log", "text": "working"})
    # TestClient as a context manager runs the app's startup, which marks
    # jobs left "running" by a previous server process as interrupted.
    with TestClient(app) as client:
        res = client.get("/api/jobs/old/stream")
    assert [e["event"] for e in _parse(res.text)] == ["log", "interrupted"]
    assert store.get_job("old")["status"] == "interrupted"
