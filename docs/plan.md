# Plan: Job Explorer, job history and parallel jobs

## Goal

Let the user browse every past transcription job, reopen any of them on the main screen
(files, options, steps, progress, logs), follow a still-running job live, and run up to
3 jobs in parallel.

## Scope

1. A **Job Explorer** page listing past jobs, newest first.
2. A **job view** on the main page that shows a selected job's full snapshot and logs.
3. **Parallel jobs**, capped at 3 running at once (local and Modal.com jobs count together).
4. **Navigation** between the main page and the Job Explorer.
5. A **same-file guard** so two running jobs never work on the same media file.
6. Project tooling moved to `uv` with a `pyproject.toml`.

## Definitions

- **Running job:** a job executing in the current server process, regardless of
  execution mode (local or Modal.com).
- **Interrupted job:** a job that ended without finishing, cancelled by the user or by the
  system (for example a server restart). It is not running and does not count toward the cap.
- **Job statuses shown to the user:** Running, Completed, Completed with failures,
  Cancelled, Failed, Interrupted.

## Backend design

### Persistent job store (`backend/job_store.py`)

- One SQLite database, `job_history.db` (gitignored), using the standard-library `sqlite3`
  in WAL mode, so jobs can write while the UI reads.
- Table `jobs`: one row per job with the folder path, selected files (with sizes and types),
  scope, model, formats, execution mode, GPU, language, translate flag, cleanup flag, the
  preview's steps table and totals, status, start and end time, and result counts, total
  seconds and cost.
- Table `job_events`: `(job_id, seq, json)`, every event a job emits, in order. `seq` lets a
  stream resume from any point.
- Modal.com and Hugging Face tokens are never written to the database.
- Progress events are written in small batches (about every 0.5 seconds) rather than one
  disk sync per event.
- On server start, any job still marked running is marked Interrupted.
- Only the 50 most recent jobs are kept. Pruning runs when a job is created, deletes the
  oldest finished jobs and their events in one transaction, and never removes a running job.
- The per-job process logs under `logs/*.jsonl` are unchanged; they remain the full
  troubleshooting trail, and can be queried directly with DuckDB if wanted.

### Replayable event stream

- A running job keeps its full ordered event list in memory (and in `job_events`) instead of a single consumable queue.
- `GET /api/jobs/{id}/stream` sends all stored events from the beginning, then follows
  live events until the job ends. Any number of viewers can attach at any time.
- For jobs not in memory (past jobs), the stream is served from `job_events`.

### Concurrency cap

- `POST /api/transcribe` returns HTTP 429 when 3 jobs are already running, with the
  running job IDs in the response body.

### Same-file guard

- Two files conflict when they are in the same folder and share a name stem, because
  extraction and outputs are written next to the source file under that stem
  (`clip.mp4` and `clip.mp3` both produce `clip.wav` and `clip.txt`). Comparison is
  case-insensitive on Windows.
- `POST /api/preview` returns a `conflicts` list (file path and the job ID that holds it).
- `POST /api/transcribe` re-checks and returns HTTP 409 listing the conflicting files.

### Sleep prevention

- `sleep_guard` becomes reference-counted: the machine is allowed to sleep only when the
  last running job ends.

### API additions

| Endpoint | Purpose |
|---|---|
| `GET /api/jobs` | Job list, newest first, with summary fields |
| `GET /api/jobs/{id}` | One job's snapshot and status |
| `GET /api/jobs/running` | Running count and IDs (navigation badge, cap checks) |
| `GET /api/jobs/{id}/stream` | Replay then live events (extended) |
| `POST /api/jobs/{id}/cancel` | Cancel a running job (unchanged) |

`FileRef` gains an optional `size_bytes` so the Size column holds real data.

## Frontend design

### Navigation

- A shared top bar on both pages: Home and Job Explorer, plus a live "N running" badge.
- Shared helpers (formatters, navigation, running badge) move to `common.js`.

### Job Explorer (`jobs.html`)

- Table sorted newest first. Columns: Job ID (short form with copy button), Date, Status,
  Files, Size (GB), Summary (succeeded / failed / skipped, model, execution, cost),
  Duration.
- Refreshes every few seconds while any job is running.
- Selecting a row opens the main page at `/?job=<id>`.

### Job view on the main page

- Folder, file selection and options sections show the job's snapshot, locked and read-only.
- The steps table, progress bar and execution log are rebuilt by replaying the job's events.
- A running job keeps updating live and can be cancelled from this view.
- A "New job" button returns to a blank main page.
- The event handling currently inside the Begin click handler becomes a reusable function
  shared by live runs and replays.

### Preview and conflicts

- On Preview, files that conflict with a running job are listed in a warning, with the job
  each belongs to. Begin is not offered until the user removes those files from the selection.

### Cap dialog

- Pressing Begin with 3 jobs already running shows a dialog stating that 3 jobs are running
  and the user must wait. Buttons: **View All Jobs** (opens the Job Explorer) and **Close**.

## Tooling

- Migrate to `uv`: `pyproject.toml`, `uv.lock`, `.python-version` (3.12). Runtime
  dependencies move from `requirements.txt` into `pyproject.toml`; `requirements.txt` is removed.
- Dev dependencies: `pytest`, `pytest-cov`.
- `LocalScribe.bat` and the README quick start use `uv` commands.

## Testing

- pytest covers: job store (write, read, update, prune to 50, restart marks Interrupted, no tokens stored), replayable stream, the 3-job cap, the same-file conflict rules, and the
  `sleep_guard` reference count.
- Coverage target: 80% on new code.
- Manual check in the browser: start three jobs, confirm the fourth is blocked with the
  dialog, reopen a running job, reopen a finished job, and confirm the conflict warning.

## Documentation (updated in the same pull request)

- `README.md`: quick start with `uv`, Job Explorer, parallel jobs.
- `docs/PRD.md`: new requirements.
- `docs/code-tree.md`: annotated folder tree.

## Delivery

- One feature branch `feat/<LINEAR-ID>-job-explorer`, one Linear feature with its tasks.
- Pull request into `main` once all tasks are Done and tests pass.

## Risks

- Several jobs transcribing locally at once share the CPU, so each runs slower.
- Event files for long jobs can be large; the 50-job cap bounds total disk use.
