"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from backend import job_store, jobs


@pytest.fixture
def store(tmp_path):
    """A fresh, empty job history database for one test, plus a clean job
    registry -- so tests never see each other's jobs or the real
    job_history.db."""
    s = job_store.configure(tmp_path / "history.db")
    jobs._jobs.clear()
    yield s
    jobs._jobs.clear()
    job_store.configure(None)


def make_snapshot(files=None, **overrides):
    """A job snapshot like main.build_snapshot produces (no secrets)."""
    snap = {
        "folder_path": "D:\\media",
        "files": files if files is not None else [
            {"path": "a.mp4", "type": "video", "duration_sec": 60.0, "size_bytes": 1_000},
            {"path": "b.mp3", "type": "audio", "duration_sec": 30.0, "size_bytes": 500},
        ],
        "model": "small",
        "formats": ["txt"],
        "execution": "local",
        "gpu": None,
        "cleanup": True,
        "language": "en",
        "translate": False,
    }
    snap.update(overrides)
    return snap


PHASES = {"phases": [{"name": "Transcription", "sec": 10.0, "cost": 0.0}], "total": {"sec": 10.0, "cost": 0.0}}


def done_event(**overrides):
    ev = {
        "event": "done", "succeeded": 2, "failed": 0, "skipped": 0, "cancelled": False,
        "total_sec": 5.0, "total_cost": 0.0, "per_file_sec": 2.5, "per_file_cost": 0.0,
        "per_minute_sec": 3.0, "per_minute_cost": 0.0,
    }
    ev.update(overrides)
    return ev
