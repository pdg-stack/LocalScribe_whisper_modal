# Code tree

Annotated map of the repository (one line per important file or folder).

```text
LocalScribe_whisper_modal/
├── pyproject.toml            project + dependency list (managed with `uv add`); pytest config
├── uv.lock                   locked dependency versions (commit it)
├── .python-version           pinned Python (3.12)
├── LocalScribe.bat           double-click launcher: starts the server and opens the browser
├── uvicorn_log_config.json   timestamps for uvicorn's console/server log lines
├── README.md                 what/why, setup, usage, job history, links to docs
├── backend/
│   ├── main.py               FastAPI app: static frontend + every /api route (scan, preview,
│   │                         transcribe, jobs list/detail/running/stream/cancel, prefs)
│   ├── jobs.py               live job registry: replayable event list, 3-job cap constant,
│   │                         same-file guard (file_key / find_file_conflicts), status rules
│   ├── job_store.py          SQLite job history (job_history.db): jobs + job_events tables,
│   │                         pruning to 50, "interrupted" marking at startup
│   ├── legacy_import.py      one-time import of jobs from old logs/*.jsonl into the history
│   ├── pipeline.py           phase-wise job runner (extract → setup → upload → transcribe → cleanup)
│   ├── estimator.py          per-phase time/cost estimates for Preview
│   ├── calibration.py        learns real speed (RTF) from past runs to improve estimates
│   ├── scanner.py            recursive folder walk + media classification + ffprobe metadata
│   ├── ffmpeg_utils.py       locate ffmpeg/ffprobe, audio extraction with progress/cancel
│   ├── sleep_guard.py        keeps Windows awake while any job runs (reference-counted)
│   ├── logging_utils.py      per-job JSON-line process logs under logs/
│   ├── system_info.py        CPU/RAM detection for the Local execution hint
│   ├── config.py             models, GPU rates, languages, decode options
│   ├── models.py             pydantic request schemas
│   └── transcription/
│       ├── engine.py         local faster-whisper wrapper (model cache, ref-counted)
│       ├── modal_app.py      Modal.com GPU execution
│       └── writers.py        segments → txt/srt/vtt/json/tsv
├── frontend/                 plain HTML/CSS/JS, no build step
│   ├── index.html + app.js   Home: scan, select, options, preview, run
│   ├── job.html              Job details page (Job Explorer tab): same cards as index.html,
│   │                         read-only; app.js replays/follows the job (job.html?id=<id>)
│   ├── jobs.html + jobs.js   Job Explorer table (newest first, auto-refresh while running)
│   ├── common.js             shared formatters, status badges, top nav + "N running" badge
│   └── style.css             all styles (light/dark)
├── tests/                    pytest suite (`uv run pytest`)
│   ├── test_job_store.py     history DB: snapshot, events, pruning, restart, no tokens
│   ├── test_jobs.py          registry: replay, live follow, persistence, status rules
│   ├── test_parallel_guards.py  3-job cap, same-file conflicts, HTTP 429/409
│   ├── test_jobs_api.py      /api/jobs, /running, /{id}
│   ├── test_stream_endpoint.py  /stream live + replay + interrupted
│   ├── test_legacy_import.py importing old logs (parsing, interrupted, idempotent)
│   └── test_sleep_guard.py   reference counting
└── docs/
    ├── PRD.md                product requirements
    ├── plan.md               approved plan for the Job Explorer / parallel jobs feature
    ├── code-tree.md          this file
    └── social-preview.png    repository social image

Runtime data (gitignored, never committed): job_history.db, logs/, user_prefs.json, rtf_calibration.json
```
