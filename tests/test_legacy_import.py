"""Importing jobs from the old logs/*.jsonl files into the job history."""

from __future__ import annotations

import json

from backend import legacy_import

JOB = "11111111-2222-4333-8444-555555555555"


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _row(msg, level="INFO", ts="2026-09-14T07:02:24+00:00", **extra):
    return {"timestamp": ts, "level": level, "message": msg, **extra}


def _completed_log(tmp_path, job=JOB, name="20260914-123224_11111111.jsonl", **start_extra):
    opts = "model=small, execution=modal, gpu=L4, cleanup=True" + start_extra.get("tail", "")
    _write(tmp_path / name, [
        _row(f"Job {job} starting: 3 file(s), {opts}"),
        _row("Extracting audio: sub\\a.mp4"),
        _row("Transcribing (modal, small): sub\\a.mp4"),
        _row("Transcribing (modal, small): b.mp3"),
        _row(f"Job {job} finished: succeeded=2 failed=1 skipped=0 cancelled=False total_sec=100.00 total_cost=1.5000",
             ts="2026-09-14T07:12:24+00:00"),
    ])


def test_parse_completed_log(tmp_path):
    _completed_log(tmp_path)
    rec = legacy_import.parse_log(next(tmp_path.glob("*.jsonl")))
    assert rec["job_id"] == JOB
    assert rec["created_at"] == "2026-09-14T07:02:24+00:00"
    assert rec["finished_at"] == "2026-09-14T07:12:24+00:00"
    assert rec["file_count"] == 3  # from the log's own count, even though only 2 paths were logged
    snap = rec["snapshot"]
    assert [f["path"] for f in snap["files"]] == ["sub\\a.mp4", "b.mp3"]
    assert [f["type"] for f in snap["files"]] == ["video", "audio"]
    assert snap["model"] == "small" and snap["execution"] == "modal" and snap["gpu"] == "L4"
    assert snap["imported"] is True
    assert snap["folder_path"] == ""           # never recorded -> left empty, not invented
    assert snap["language"] is None
    assert rec["result"]["succeeded"] == 2 and rec["result"]["total_cost"] == 1.5
    assert rec["result"]["per_minute_sec"] is None
    assert rec["status"] == "completed_with_failures"
    assert rec["events"][-1]["event"] == "done"


def test_newer_log_records_language(tmp_path):
    _completed_log(tmp_path, tail=", language=ta, translate=True")
    snap = legacy_import.parse_log(next(tmp_path.glob("*.jsonl")))["snapshot"]
    assert snap["language"] == "ta" and snap["translate"] is True


def test_log_without_finish_line_is_interrupted(tmp_path):
    _write(tmp_path / "20260914-123224_x.jsonl", [
        _row(f"Job {JOB} starting: 1 file(s), model=tiny, execution=local, gpu=None, cleanup=False"),
        _row("Loading tiny model (downloading if not already cached)", ts="2026-09-14T07:03:00+00:00"),
    ])
    rec = legacy_import.parse_log(next(tmp_path.glob("*.jsonl")))
    assert rec["status"] == "interrupted"
    assert rec["result"] is None
    assert rec["finished_at"] == "2026-09-14T07:03:00+00:00"
    assert rec["snapshot"]["gpu"] is None
    assert rec["events"][-1]["event"] == "interrupted"


def test_failure_line_uses_the_exception_reason(tmp_path):
    _write(tmp_path / "20260914-123224_x.jsonl", [
        _row(f"Job {JOB} starting: 1 file(s), model=tiny, execution=local, gpu=None, cleanup=False"),
        _row("Failed during Transcription on a.mp3", level="ERROR",
             exception="Traceback (most recent call last):\n  File x\nRuntimeError: boom\n"),
        _row(f"Job {JOB} finished: succeeded=0 failed=1 skipped=0 cancelled=False total_sec=1.00 total_cost=0.0000"),
    ])
    rec = legacy_import.parse_log(next(tmp_path.glob("*.jsonl")))
    assert rec["events"][0] == {"event": "log", "text": "Failed: a.mp3 — RuntimeError: boom", "fail": True}
    assert rec["status"] == "failed"


def test_cancelled_log(tmp_path):
    _write(tmp_path / "20260914-123224_x.jsonl", [
        _row(f"Job {JOB} starting: 5 file(s), model=small, execution=modal, gpu=L4, cleanup=True"),
        _row(f"Job {JOB} finished: succeeded=0 failed=0 skipped=5 cancelled=True total_sec=4.00 total_cost=0.0000"),
    ])
    assert legacy_import.parse_log(next(tmp_path.glob("*.jsonl")))["status"] == "cancelled"


def test_test_fixture_and_junk_logs_are_skipped(tmp_path):
    _write(tmp_path / "20260914-125149_test-job.jsonl", [
        _row("Job test-job-2 starting: 1 file(s), model=tiny, execution=local, gpu=None, cleanup=True"),
    ])
    (tmp_path / "20260914-000000_empty.jsonl").write_text("", encoding="utf-8")
    assert legacy_import.parse_log(tmp_path / "20260914-125149_test-job.jsonl") is None
    assert legacy_import.parse_log(tmp_path / "20260914-000000_empty.jsonl") is None


def test_import_logs_is_idempotent_and_supports_dry_run(store, tmp_path):
    _completed_log(tmp_path)
    _write(tmp_path / "20260914-125149_test-job.jsonl", [
        _row("Job test-job-2 starting: 1 file(s), model=tiny, execution=local, gpu=None, cleanup=True"),
    ])

    dry = legacy_import.import_logs(store, tmp_path, dry_run=True)
    assert [o.status for o in dry] == ["imported", "skipped"] or {o.status for o in dry} == {"imported", "skipped"}
    assert store.list_jobs() == []  # dry run changed nothing

    first = legacy_import.import_logs(store, tmp_path)
    assert sorted(o.status for o in first) == ["imported", "skipped"]
    job = store.get_job(JOB)
    assert job["status"] == "completed_with_failures"
    assert job["file_count"] == 3 and job["total_bytes"] == 0
    assert job["created_at"] == "2026-09-14T07:02:24+00:00"  # original time, not "now"
    assert [e["event"] for e in store.get_events(JOB)][-1] == "done"

    second = legacy_import.import_logs(store, tmp_path)
    assert sorted(o.status for o in second) == ["already_imported", "skipped"]
    assert len(store.list_jobs()) == 1
