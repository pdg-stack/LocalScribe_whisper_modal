"""3-job cap, same-file guard, and their HTTP behaviour."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from backend import jobs, main
from tests.conftest import PHASES, done_event, make_snapshot


def _file(path, size=100):
    return {"path": path, "type": "audio", "duration_sec": 10.0, "size_bytes": size}


# ---------- file_key / find_file_conflicts ----------

def test_file_key_ignores_extension_case_and_slashes():
    k = jobs.file_key
    assert k("D:\\media", "clip.mp4") == k("D:\\media", "clip.mp3")
    assert k("D:\\media", "Clip.MP4") == k("d:/media", "clip.mp4")
    assert k("D:\\media", "sub\\a.mp4") == k("D:\\media", "sub/a.wav")
    assert k("D:\\media", "a.b.mp4") != k("D:\\media", "a.mp4")  # only the last extension is dropped
    assert k("D:\\media", "a.mp4") != k("D:\\other", "a.mp4")


def test_conflicts_only_with_running_jobs(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(files=[_file("x.mp3"), _file("y.mp4")]), PHASES)
        conflicts = jobs.find_file_conflicts("D:\\media", ["x.mp4", "z.mp3", "Y.MP3"])
        assert conflicts == [
            {"path": "x.mp4", "job_id": job.id},
            {"path": "Y.MP3", "job_id": job.id},
        ]
        job.emit(done_event())
        await asyncio.sleep(0.01)
        assert jobs.find_file_conflicts("D:\\media", ["x.mp4"]) == []  # job ended, files free again

    asyncio.run(scenario())


# ---------- HTTP ----------

@pytest.fixture
def client(store, monkeypatch):
    # The pipeline itself is not under test here -- just job creation.
    async def fake_run_job_safe(job, *a, **k):
        await asyncio.Event().wait()  # a job that never finishes

    monkeypatch.setattr(main, "run_job_safe", fake_run_job_safe)
    monkeypatch.setattr(main, "compute_steps", lambda *a, **k: [])
    monkeypatch.setattr(main, "aggregate_phases", lambda *a, **k: [])
    with TestClient(main.app) as c:
        yield c


def _body(files, folder="D:\\media"):
    return {
        "folder_path": folder, "files": files, "model": "small", "formats": ["txt"],
        "execution": "local", "cleanup": False,
    }


def test_fourth_job_is_rejected_with_429(client):
    for i in range(3):
        res = client.post("/api/transcribe", json=_body([_file(f"f{i}.mp3")]))
        assert res.status_code == 200, res.text
    res = client.post("/api/transcribe", json=_body([_file("another.mp3")]))
    assert res.status_code == 429
    body = res.json()
    assert "3 jobs are already running" in body["detail"]
    assert len(body["running_job_ids"]) == 3


def test_cap_counts_modal_jobs_too(client):
    modal = _body([_file("m.mp3")]) | {"execution": "modal", "gpu": "L4",
                                      "modal_token_id": "a", "modal_token_secret": "b"}
    assert client.post("/api/transcribe", json=modal).status_code == 200
    for i in range(2):
        assert client.post("/api/transcribe", json=_body([_file(f"l{i}.mp3")])).status_code == 200
    assert client.post("/api/transcribe", json=_body([_file("l9.mp3")])).status_code == 429


def test_same_file_is_rejected_with_409_listing_files(client):
    assert client.post("/api/transcribe", json=_body([_file("a.mp3"), _file("b.mp3")])).status_code == 200
    res = client.post("/api/transcribe", json=_body([_file("A.mp4"), _file("c.mp3"), _file("b.wav")]))
    assert res.status_code == 409
    assert [c["path"] for c in res.json()["conflicts"]] == ["A.mp4", "b.wav"]


def test_preview_reports_conflicts(client):
    client.post("/api/transcribe", json=_body([_file("a.mp3")]))
    res = client.post("/api/preview", json=_body([_file("a.mp3"), _file("free.mp3")]))
    assert res.status_code == 200
    assert [c["path"] for c in res.json()["conflicts"]] == ["a.mp3"]
    res = client.post("/api/preview", json=_body([_file("free.mp3")]))
    assert res.json()["conflicts"] == []


def test_slot_frees_up_when_a_job_ends(client, store):
    ids = []
    for i in range(3):
        ids.append(client.post("/api/transcribe", json=_body([_file(f"f{i}.mp3")])).json()["job_id"])
    assert client.post("/api/transcribe", json=_body([_file("n.mp3")])).status_code == 429

    # Simulate one job finishing (its done event is processed on the loop).
    job = jobs.get_job(ids[0])
    job.finished = True
    jobs._jobs.pop(ids[0])
    assert client.post("/api/transcribe", json=_body([_file("n.mp3")])).status_code == 200
