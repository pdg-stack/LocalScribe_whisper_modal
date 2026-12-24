"""In-memory registry of running jobs, plus a cooperative cancel flag
checked between pipeline steps/files.

Every event a job emits is appended to an ordered list (and written to the
SQLite job history, see job_store.py) instead of being consumed from a
queue. That is what makes the stream *replayable*: any number of viewers
can attach at any time -- including long after the job started -- and
receive every event from the beginning, then keep following live ones.
Once a job finishes it leaves this registry; its history lives only in the
database from then on.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

from backend.job_store import get_store

logger = logging.getLogger(__name__)

# At most this many jobs run at once (local and Modal.com together).
MAX_RUNNING_JOBS = 3

# Statuses a job can end with (plus "running" while it lives, and
# "interrupted" which only the store sets, at server start).
COMPLETED = "completed"
COMPLETED_WITH_FAILURES = "completed_with_failures"
CANCELLED = "cancelled"
FAILED = "failed"


class StepCancelled(Exception):
    """Raised from inside a running step (ffmpeg extraction, local Whisper
    inference, a Modal RPC) when it notices job.cancel_requested mid-flight
    and has stopped itself early, rather than running to completion."""


def derive_status(result: dict, fatal: bool, crashed: bool) -> str:
    """Final status from the job's `done` event.

    fatal   -- a job-ending error event was emitted (e.g. upload too big,
               Modal.com session lost): the job did not do its work.
    crashed -- the pipeline itself raised (see run_job_safe).
    """
    if crashed or fatal:
        return FAILED
    if result.get("cancelled"):
        return CANCELLED
    failed = result.get("failed", 0)
    if failed > 0:
        return FAILED if result.get("succeeded", 0) == 0 else COMPLETED_WITH_FAILURES
    return COMPLETED


@dataclass
class Job:
    id: str
    events: list[dict] = field(default_factory=list)
    cancel_requested: bool = False
    finished: bool = False
    fatal: bool = False    # a fatal_error event was emitted
    crashed: bool = False  # set by run_job_safe when the pipeline itself raised
    status: str = "running"
    # file_key() of every file this job works on -- what the same-file
    # guard compares against (see find_file_conflicts).
    file_keys: dict[str, str] = field(default_factory=dict)  # key -> path shown to the user
    # Captured in create_job() (called from the async route handler, so a
    # loop is always running then) -- emit() is called both from run_job
    # itself (on the loop) and, far more often, from the worker threads
    # asyncio.to_thread runs each pipeline step in (progress callbacks
    # alone fire roughly every 0.5s during Transcription/Audio
    # Extraction). Everything that touches shared state (the events list,
    # waiting readers, the database) is therefore funneled through
    # call_soon_threadsafe so it always runs on the loop's own thread, in
    # emit() call order -- no locks needed around the events list.
    _loop: asyncio.AbstractEventLoop | None = field(default=None, repr=False)
    _waiters: list = field(default_factory=list, repr=False)

    def emit(self, event: dict) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._push, event)
        else:
            self._push(event)

    def _push(self, event: dict) -> None:
        seq = len(self.events)
        self.events.append(event)
        self._persist(get_store().append_event, self.id, seq, event)

        kind = event.get("event")
        if kind == "fatal_error":
            self.fatal = True
        if kind == "done":
            self.status = derive_status(event, self.fatal, self.crashed)
            self.finished = True
            self._persist(get_store().finish_job, self.id, self.status, event)

        waiters, self._waiters = self._waiters, []
        for fut in waiters:
            if not fut.done():
                fut.set_result(None)

        if self.finished:
            # Done and persisted: later viewers read it from the database.
            # Viewers already attached keep their reference to this object.
            _jobs.pop(self.id, None)

    def _persist(self, fn, *args) -> None:
        # History is best-effort: a database problem (disk full, locked
        # file) must never stop or crash a running transcription.
        try:
            fn(*args)
        except Exception:  # noqa: BLE001
            logger.exception("Job %s: could not write job history", self.id)

    async def stream(self) -> AsyncIterator[dict]:
        """Yields every event from the beginning, then live ones, ending
        after the job's `done` event."""
        i = 0
        while True:
            while i < len(self.events):
                event = self.events[i]
                i += 1
                yield event
                if event.get("event") == "done":
                    return
            fut = asyncio.get_running_loop().create_future()
            self._waiters.append(fut)
            await fut


_jobs: dict[str, Job] = {}


def create_job(snapshot: dict, phases: dict) -> Job:
    """Registers a new running job and records it in the job history.
    `snapshot` and `phases` are what the Job Explorer later shows; the
    snapshot must not contain secrets."""
    job = Job(id=str(uuid.uuid4()))
    job.file_keys = {
        file_key(snapshot["folder_path"], f["path"]): f["path"] for f in snapshot.get("files", [])
    }
    job._loop = asyncio.get_running_loop()
    _jobs[job.id] = job
    job._persist(get_store().create_job, job.id, snapshot, phases)
    return job


def get_job(job_id: str) -> Job | None:
    """The live job, or None if it is unknown or already finished (finished
    jobs are read from the job store)."""
    return _jobs.get(job_id)


def running_job_ids() -> list[str]:
    """Ids of jobs executing right now in this server process, local and
    Modal.com alike (oldest first)."""
    return [j.id for j in _jobs.values() if not j.finished]


def file_key(folder_path: str, rel_path: str) -> str:
    """Identity of a file for the same-file guard.

    The extension is dropped on purpose: extraction and outputs are written
    next to the source file under its *name stem* (clip.mp4 and clip.mp3
    both produce clip.wav and clip.txt), so two jobs touching either would
    overwrite each other. normcase makes the comparison case-insensitive
    and slash-agnostic on Windows (a no-op elsewhere).
    """
    full = os.path.normpath(Path(folder_path) / rel_path)
    stem = os.path.splitext(full)[0]
    return os.path.normcase(stem)


def find_file_conflicts(folder_path: str, rel_paths: list[str]) -> list[dict]:
    """Which of these files are already held by a running job.

    Returns [{"path": <the file as selected>, "job_id": <running job>}],
    one entry per conflicting file, in the order given.
    """
    holders: dict[str, str] = {}
    for job in _jobs.values():
        if job.finished:
            continue
        for key in job.file_keys:
            holders.setdefault(key, job.id)
    conflicts = []
    for rel in rel_paths:
        job_id = holders.get(file_key(folder_path, rel))
        if job_id is not None:
            conflicts.append({"path": rel, "job_id": job_id})
    return conflicts


def request_cancel(job_id: str) -> bool:
    job = _jobs.get(job_id)
    if job is None:
        return False
    job.cancel_requested = True
    return True
