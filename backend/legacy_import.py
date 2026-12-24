"""One-time import of jobs that ran *before* job history existed.

Older versions kept only a per-job log under logs/<stamp>_<id>.jsonl (the
detailed troubleshooting log, still written today). This rebuilds a job
record from each such log so it shows up in the Job Explorer:

    uv run python -m backend.legacy_import            # import every real log
    uv run python -m backend.legacy_import --dry-run  # just show what would happen

What the logs *do* contain is imported faithfully: job id, start/end time,
file count, model, execution mode, GPU, cleanup flag, language/translate
(newer logs), the file paths that were processed, each log line, failures,
and the final result (succeeded/failed/skipped, cancelled, seconds, cost).

What they never recorded -- the folder, file sizes and durations, output
formats, the steps estimate -- is left empty and the job is flagged
`imported`, so the UI says "not recorded" instead of inventing values.
A log with no "finished" line (the server died or the job was killed) is
imported as Interrupted. Logs whose job id is not a real UUID (old test
fixtures) are skipped. Running it again is harmless: known jobs are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from backend.config import VIDEO_EXTENSIONS
from backend.job_store import JobStore, get_store
from backend.jobs import derive_status
from backend.logging_utils import LOGS_DIR

_START = re.compile(r"^Job (?P<id>\S+) starting: (?P<n>\d+) file\(s\), (?P<opts>.*)$")
_FINISH = re.compile(
    r"^Job (?P<id>\S+) finished: succeeded=(?P<ok>\d+) failed=(?P<failed>\d+) skipped=(?P<skipped>\d+) "
    r"cancelled=(?P<cancelled>\w+) total_sec=(?P<sec>[\d.]+) total_cost=(?P<cost>[\d.]+)$"
)
_FILE_LINES = (
    re.compile(r"^Extracting audio: (?P<path>.+)$"),
    re.compile(r"^Transcribing \([^)]*\): (?P<path>.+)$"),
    re.compile(r"^Failed during .+ on (?P<path>.+)$"),
)
_FAILED = re.compile(r"^Failed during (?P<step>.+?) on (?P<path>.+)$")

NOT_RECORDED_NOTE = "Imported from an old log file — the folder, file sizes, durations, output formats and steps estimate were not recorded then."


@dataclass
class ImportOutcome:
    log_name: str
    job_id: str | None
    status: str  # imported | already_imported | skipped
    detail: str = ""


def _parse_options(opts: str) -> dict:
    out = {}
    for part in opts.split(", "):
        key, _, value = part.partition("=")
        out[key.strip()] = value.strip()
    return out


def _bool(text: str | None) -> bool | None:
    return None if text is None else text == "True"


def _file_type(path: str) -> str:
    return "video" if Path(path).suffix.lower() in VIDEO_EXTENSIONS else "audio"


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def parse_log(path: Path) -> dict | None:
    """Rebuilds one job record from a log file, or None if it is not a real job log."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn last line from a hard kill -- ignore it
    if not rows:
        return None
    start = _START.match(rows[0]["message"])
    if not start:
        return None
    job_id = start["id"]
    try:
        uuid.UUID(job_id)
    except ValueError:
        return None  # old test fixtures ("test-job-2") -- not real runs

    opts = _parse_options(start["opts"])
    files: list[str] = []
    events: list[dict] = []
    finish = None
    fatal = crashed = False

    for row in rows:
        msg, level = row["message"], row["level"]
        if _START.match(msg):
            continue
        m = _FINISH.match(msg)
        if m:
            finish = (m, row["timestamp"])
            continue
        if msg.startswith(f"Job {job_id} aborted"):
            fatal = True
        if "crashed unexpectedly" in msg:
            crashed = True
        for pattern in _FILE_LINES:
            fm = pattern.match(msg)
            if fm and fm["path"] not in files:
                files.append(fm["path"])
        fail = _FAILED.match(msg)
        if fail and level == "ERROR":
            reason = _last_line(row.get("exception", "")) or "failed"
            events.append({"event": "log", "text": f"Failed: {fail['path']} — {reason}", "fail": True})
        else:
            events.append({"event": "log", "text": msg, "fail": level == "ERROR"})

    gpu = opts.get("gpu")
    snapshot = {
        "folder_path": "",
        "files": [{"path": p, "type": _file_type(p), "duration_sec": None, "size_bytes": None} for p in files],
        "model": opts.get("model", ""),
        "formats": [],
        "execution": opts.get("execution", "local"),
        "gpu": None if gpu in (None, "None") else gpu,
        "cleanup": _bool(opts.get("cleanup")),
        "language": opts.get("language"),       # only newer logs recorded these two
        "translate": _bool(opts.get("translate")),
        "imported": True,
        "imported_note": NOT_RECORDED_NOTE,
    }

    if finish:
        m, finished_ts = finish
        ok, failed, skipped = int(m["ok"]), int(m["failed"]), int(m["skipped"])
        total_sec, total_cost = float(m["sec"]), float(m["cost"])
        processed = (ok + failed) or 1  # same arithmetic the live pipeline uses
        result = {
            "event": "done", "succeeded": ok, "failed": failed, "skipped": skipped,
            "cancelled": m["cancelled"] == "True", "total_sec": total_sec, "total_cost": total_cost,
            "per_file_sec": total_sec / processed, "per_file_cost": total_cost / processed,
            # needs file durations, which old logs never recorded
            "per_minute_sec": None, "per_minute_cost": None,
        }
        status = derive_status(result, fatal, crashed)
        if status == "completed":
            events.append({"event": "progress", "percent": 100})
        events.append(result)
        finished_at = finished_ts
    else:
        result = None
        status = "interrupted"
        finished_at = rows[-1]["timestamp"]
        events.append({
            "event": "interrupted",
            "text": "This job's log ends without a result — the server was probably stopped while it was running.",
        })

    return {
        "job_id": job_id, "created_at": rows[0]["timestamp"], "finished_at": finished_at,
        "status": status, "snapshot": snapshot, "phases": {"phases": [], "total": {"sec": 0.0, "cost": 0.0}},
        "result": result, "events": events,
        # The log states the real file count even when not every path was logged.
        "file_count": int(start["n"]), "total_bytes": 0,
    }


def import_logs(store: JobStore, logs_dir: Path, dry_run: bool = False) -> list[ImportOutcome]:
    outcomes = []
    for path in sorted(logs_dir.glob("*_*.jsonl")):
        try:
            record = parse_log(path)
        except (OSError, KeyError, ValueError) as exc:
            outcomes.append(ImportOutcome(path.name, None, "skipped", f"unreadable: {exc}"))
            continue
        if record is None:
            outcomes.append(ImportOutcome(path.name, None, "skipped", "not a real job log (test fixture or empty)"))
            continue
        job_id = record["job_id"]
        if store.job_exists(job_id):
            outcomes.append(ImportOutcome(path.name, job_id, "already_imported"))
            continue
        if not dry_run:
            store.import_job(**record)
        outcomes.append(ImportOutcome(path.name, job_id, "imported", f"{record['status']}, {record['file_count']} file(s)"))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import jobs from old logs/*.jsonl into the job history.")
    ap.add_argument("--logs", type=Path, default=LOGS_DIR, help="folder holding the old job logs (default: logs/)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be imported, change nothing")
    args = ap.parse_args(argv)

    outcomes = import_logs(get_store(), args.logs, args.dry_run)
    for o in outcomes:
        print(f"{o.status:17} {o.log_name}  {o.detail}")
    n = sum(1 for o in outcomes if o.status == "imported")
    print(f"\n{'Would import' if args.dry_run else 'Imported'} {n} job(s); "
          f"{sum(1 for o in outcomes if o.status == 'already_imported')} already present, "
          f"{sum(1 for o in outcomes if o.status == 'skipped')} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
