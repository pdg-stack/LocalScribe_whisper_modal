"""Job registry: replayable streams, status, persistence, running list."""

from __future__ import annotations

import asyncio

from backend import jobs
from tests.conftest import PHASES, done_event, make_snapshot


def _collect(job):
    async def run():
        return [e async for e in job.stream()]
    return run()


def test_stream_replays_everything_for_a_late_viewer(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)
        job.emit({"event": "log", "text": "one"})
        job.emit({"event": "log", "text": "two"})
        await asyncio.sleep(0)  # let the emits land
        job.emit(done_event())
        return [e async for e in job.stream()]  # attaches only now

    events = asyncio.run(scenario())
    assert [e["event"] for e in events] == ["log", "log", "done"]


def test_stream_follows_live_events_and_supports_several_viewers(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)
        job.emit({"event": "log", "text": "early"})
        v1 = asyncio.create_task(_collect(job))
        v2 = asyncio.create_task(_collect(job))
        await asyncio.sleep(0.01)  # both viewers are now waiting for more
        job.emit({"event": "log", "text": "live"})
        await asyncio.sleep(0.01)
        job.emit(done_event())
        return await v1, await v2

    a, b = asyncio.run(scenario())
    assert [e.get("text") for e in a] == ["early", "live", None]
    assert a == b


def test_events_and_result_are_persisted(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)
        job.emit({"event": "log", "text": "hello"})
        job.emit({"event": "progress", "percent": 40})
        job.emit(done_event())
        await asyncio.sleep(0.01)
        return job.id

    job_id = asyncio.run(scenario())
    saved = store.get_job(job_id)
    assert saved["status"] == "completed"
    assert saved["result"]["succeeded"] == 2
    assert [e["event"] for e in store.get_events(job_id)] == ["log", "progress", "done"]


def test_finished_job_leaves_the_live_registry(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)
        assert jobs.get_job(job.id) is job
        assert jobs.running_job_ids() == [job.id]
        job.emit(done_event())
        await asyncio.sleep(0.01)
        return job.id

    job_id = asyncio.run(scenario())
    assert jobs.get_job(job_id) is None
    assert jobs.running_job_ids() == []


def test_emit_from_a_worker_thread_keeps_order(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)

        def work():
            for i in range(50):
                job.emit({"event": "log", "text": str(i)})
            job.emit(done_event())

        await asyncio.to_thread(work)
        return [e async for e in job.stream()]

    events = asyncio.run(scenario())
    assert [e["text"] for e in events[:-1]] == [str(i) for i in range(50)]


def test_history_failure_does_not_break_the_job(store, monkeypatch):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)

        def boom(*a, **k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(store, "append_event", boom)
        job.emit({"event": "log", "text": "still works"})
        job.emit(done_event())
        return [e async for e in job.stream()]

    events = asyncio.run(scenario())
    assert events[0]["text"] == "still works"


def test_derive_status():
    d = jobs.derive_status
    assert d(done_event(), False, False) == "completed"
    assert d(done_event(cancelled=True), False, False) == "cancelled"
    assert d(done_event(failed=1), False, False) == "completed_with_failures"
    assert d(done_event(succeeded=0, failed=2), False, False) == "failed"
    assert d(done_event(), True, False) == "failed"    # fatal_error emitted
    assert d(done_event(), False, True) == "failed"    # pipeline crashed


def test_cancel_flag(store):
    async def scenario():
        job = jobs.create_job(make_snapshot(), PHASES)
        assert jobs.request_cancel(job.id)
        assert job.cancel_requested
        assert not jobs.request_cancel("unknown")

    asyncio.run(scenario())
