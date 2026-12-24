"""Persistent job history in one SQLite file (job_history.db, gitignored).

Why SQLite: the workload is many small writes (a job's start, its status,
a progress event every ~0.5s) plus "latest 50" and single-job lookups --
exactly what SQLite is built for, it ships with Python (no new
dependency), and WAL mode lets the UI read history while jobs write.

Two tables:
  jobs        one row per job: the *snapshot* of what was run (folder,
              files, options -- never any token), its steps/estimate table,
              status, timings, and the final result counts.
  job_events  every event a job emitted (log lines, step changes, progress),
              in order, so a past job's screen can be rebuilt by replaying
              them exactly like a live run.

Only the MAX_JOBS most recent jobs are kept; a running job is never pruned.
Writes are best-effort from the caller's point of view (see jobs.py): a
history failure must never stop a transcription.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "job_history.db"
MAX_JOBS = 50

# Progress events arrive ~2x/second per running job and carry no lasting
# information, so they are buffered and written in small batches. Every
# other event (log line, step start/finish, done...) flushes immediately,
# which also flushes any buffered progress ahead of it, keeping order.
PROGRESS_EVENTS = frozenset({"progress", "step_progress"})
FLUSH_INTERVAL_SEC = 0.5
FLUSH_MAX_BUFFERED = 100

RUNNING = "running"
INTERRUPTED = "interrupted"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL,
    snapshot     TEXT NOT NULL,
    phases       TEXT NOT NULL,
    result       TEXT,
    file_count   INTEGER NOT NULL,
    total_bytes  INTEGER NOT NULL,
    model        TEXT NOT NULL,
    execution    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs (created_at);
CREATE TABLE IF NOT EXISTS job_events (
    job_id   TEXT NOT NULL,
    seq      INTEGER NOT NULL,
    payload  TEXT NOT NULL,
    PRIMARY KEY (job_id, seq)
) WITHOUT ROWID;
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Thread-safe wrapper around one SQLite connection.

    Example:
        store = JobStore(Path("job_history.db"))
        store.create_job("abc", snapshot, phases)
        store.append_event("abc", 0, {"event": "log", "text": "hi"})
        store.finish_job("abc", "completed", result)
    """

    def __init__(self, path: Path, max_jobs: int = MAX_JOBS) -> None:
        self._max_jobs = max_jobs
        # One connection shared by the event loop thread and worker threads,
        # serialized by _lock (SQLite connections are not safe for
        # concurrent use). isolation_level=None = autocommit, so explicit
        # BEGIN/COMMIT below control exactly what is one transaction.
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._buffers: dict[str, list[tuple[int, str]]] = {}
        self._last_flush: dict[str, float] = {}
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)

    # ---------- writes ----------

    def create_job(self, job_id: str, snapshot: dict, phases: dict) -> None:
        """Records a new running job, then prunes history to max_jobs.

        `snapshot` must already be free of secrets (see main.py's
        build_snapshot) -- this layer stores exactly what it is given.
        """
        files = snapshot.get("files", [])
        total_bytes = sum(int(f.get("size_bytes") or 0) for f in files)
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (id, created_at, status, snapshot, phases, file_count,"
                " total_bytes, model, execution) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    job_id, _now(), RUNNING, json.dumps(snapshot), json.dumps(phases),
                    len(files), total_bytes, snapshot.get("model", ""), snapshot.get("execution", ""),
                ),
            )
            self._prune_locked()

    def import_job(
        self, job_id: str, *, created_at: str, finished_at: str | None, status: str,
        snapshot: dict, phases: dict, result: dict | None, events: list[dict],
        file_count: int, total_bytes: int,
    ) -> bool:
        """Adds a job that ran *before* job history existed (rebuilt from its
        old log file by legacy_import.py), with its original timestamps.
        Returns False (and changes nothing) if that job id is already stored,
        so importing twice is harmless."""
        with self._lock:
            if self._conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                return False
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    "INSERT INTO jobs (id, created_at, finished_at, status, snapshot, phases, result,"
                    " file_count, total_bytes, model, execution) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        job_id, created_at, finished_at, status, json.dumps(snapshot), json.dumps(phases),
                        json.dumps(result) if result is not None else None, file_count, total_bytes,
                        snapshot.get("model", ""), snapshot.get("execution", ""),
                    ),
                )
                self._conn.executemany(
                    "INSERT INTO job_events (job_id, seq, payload) VALUES (?,?,?)",
                    [(job_id, i, json.dumps(e)) for i, e in enumerate(events)],
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._prune_locked()
            return True

    def append_event(self, job_id: str, seq: int, event: dict) -> None:
        with self._lock:
            buf = self._buffers.setdefault(job_id, [])
            buf.append((seq, json.dumps(event)))
            now = time.monotonic()
            due = (
                event.get("event") not in PROGRESS_EVENTS
                or len(buf) >= FLUSH_MAX_BUFFERED
                or now - self._last_flush.get(job_id, 0.0) >= FLUSH_INTERVAL_SEC
            )
            if due:
                self._flush_locked(job_id)

    def flush(self, job_id: str) -> None:
        with self._lock:
            self._flush_locked(job_id)

    def finish_job(self, job_id: str, status: str, result: dict | None) -> None:
        """Marks a job finished; all its buffered events are written first."""
        with self._lock:
            self._flush_locked(job_id)
            self._conn.execute(
                "UPDATE jobs SET status=?, finished_at=?, result=? WHERE id=?",
                (status, _now(), json.dumps(result) if result is not None else None, job_id),
            )
            self._buffers.pop(job_id, None)
            self._last_flush.pop(job_id, None)

    def mark_interrupted(self) -> int:
        """Run once at server start: any job still `running` in the file
        belongs to a previous server process that is gone (restart, crash,
        PC shutdown), so it can never finish -- mark it Interrupted and
        give its replay a closing event. Returns how many were marked."""
        with self._lock:
            ids = [r["id"] for r in self._conn.execute("SELECT id FROM jobs WHERE status=?", (RUNNING,))]
            for job_id in ids:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(seq), -1) AS m FROM job_events WHERE job_id=?", (job_id,)
                ).fetchone()
                event = {
                    "event": INTERRUPTED,
                    "text": "The server stopped while this job was running, so it did not finish.",
                }
                self._conn.execute(
                    "INSERT INTO job_events (job_id, seq, payload) VALUES (?,?,?)",
                    (job_id, row["m"] + 1, json.dumps(event)),
                )
                self._conn.execute(
                    "UPDATE jobs SET status=?, finished_at=? WHERE id=?", (INTERRUPTED, _now(), job_id)
                )
            return len(ids)

    # ---------- reads ----------

    def job_exists(self, job_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone() is not None

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._detail(row) if row else None

    def list_jobs(self, limit: int | None = None) -> list[dict]:
        """Summaries, newest first (what the Job Explorer table shows)."""
        sql = "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC"
        params: tuple = ()
        if limit:
            sql += " LIMIT ?"
            params = (limit,)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._summary(r) for r in rows]

    def running_ids(self) -> list[str]:
        with self._lock:
            return [r["id"] for r in self._conn.execute("SELECT id FROM jobs WHERE status=?", (RUNNING,))]

    def get_events(self, job_id: str, after_seq: int = -1) -> list[dict]:
        """Stored events with seq > after_seq, in order. Buffered progress
        not yet written is flushed first so a reader never misses it."""
        with self._lock:
            self._flush_locked(job_id)
            rows = self._conn.execute(
                "SELECT payload FROM job_events WHERE job_id=? AND seq>? ORDER BY seq", (job_id, after_seq)
            ).fetchall()
        return [json.loads(r["payload"]) for r in rows]

    def close(self) -> None:
        with self._lock:
            for job_id in list(self._buffers):
                self._flush_locked(job_id)
            self._conn.close()

    # ---------- internals ----------

    def _flush_locked(self, job_id: str) -> None:
        buf = self._buffers.get(job_id)
        if not buf:
            return
        self._conn.execute("BEGIN")
        try:
            self._conn.executemany(
                "INSERT OR REPLACE INTO job_events (job_id, seq, payload) VALUES (?,?,?)",
                [(job_id, seq, payload) for seq, payload in buf],
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        buf.clear()
        self._last_flush[job_id] = time.monotonic()

    def _prune_locked(self) -> None:
        """Keeps the max_jobs newest jobs; deletes older *finished* ones
        (and their events) in one transaction. A running job is never
        deleted, however old."""
        stale = [
            r["id"]
            for r in self._conn.execute(
                "SELECT id FROM jobs WHERE status != ? AND id NOT IN "
                "(SELECT id FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (RUNNING, self._max_jobs),
            )
        ]
        if not stale:
            return
        marks = ",".join("?" * len(stale))
        self._conn.execute("BEGIN")
        try:
            self._conn.execute(f"DELETE FROM job_events WHERE job_id IN ({marks})", stale)
            self._conn.execute(f"DELETE FROM jobs WHERE id IN ({marks})", stale)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _summary(row: sqlite3.Row) -> dict:
        result = json.loads(row["result"]) if row["result"] else None
        snapshot = json.loads(row["snapshot"])
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
            "status": row["status"],
            "file_count": row["file_count"],
            "total_bytes": row["total_bytes"],
            "model": row["model"],
            "execution": row["execution"],
            "gpu": snapshot.get("gpu"),
            "result": result,
        }

    @classmethod
    def _detail(cls, row: sqlite3.Row) -> dict:
        detail = cls._summary(row)
        detail["snapshot"] = json.loads(row["snapshot"])
        detail["phases"] = json.loads(row["phases"])
        return detail


_store: JobStore | None = None
_store_lock = threading.Lock()


def get_store() -> JobStore:
    """The process-wide store, opened on first use."""
    global _store
    with _store_lock:
        if _store is None:
            _store = JobStore(DB_PATH)
        return _store


def configure(path: Path | None, max_jobs: int = MAX_JOBS) -> JobStore | None:
    """Points the process-wide store at `path` (closing any previous one).
    Used by tests; pass None to just close it."""
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = JobStore(path, max_jobs) if path is not None else None
        return _store
