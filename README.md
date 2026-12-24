# LocalScribe_whisper_modal

![LocalScribe — point it at a folder of videos, get back GPU-transcribed subtitles](docs/social-preview.png)

A locally-hosted web app that scans a folder for audio/video files and
transcribes the ones you pick, using [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
either on your own machine (CPU) or on [Modal.com](https://modal.com) GPUs.

## Features

- Point it at a folder; it scans recursively and shows video/audio counts,
  sizes, and durations both for that folder alone and including
  subfolders.
- Pick exactly which files to transcribe from a nested, accordion-driven
  selection table.
- Choose a Whisper model (`tiny` … `large-v3-turbo`), one or more output
  formats (`txt`, `srt`, `vtt`, `json`, `tsv`), and where it runs — your
  own CPU, or a Modal.com GPU.
- Preview estimated time/cost per phase before committing — estimates
  self-calibrate against your own machine's/GPU's real measured
  performance over time, not just a static guess.
- Choose the spoken language (default **English**; or Auto-detect, or any
  of Whisper's 100 languages) and optionally **Translate to English**
  (not available for `large-v3-turbo`). Pinning the language avoids
  Whisper's occasional mis-detection; the language actually used is
  logged for every file.
- Run with a live progress bar, a per-phase status icon next to each row
  (spinner → green check, red cross, or yellow for a partial mix of
  success/failure), and a status log.
- **Cancel** interrupts the step currently in flight immediately, rather
  than waiting for the current file to finish.
- A diagnostics summary (real measured time/cost, not just the estimate)
  once a run finishes.
- Optionally deletes the intermediate audio file it extracts from video,
  never a file you already had — cleanup still runs even if a later
  phase failed or the job was cancelled.
- **Job Explorer**: every recent job (the 50 latest) in one table —
  ID, date, status, file count, size in GB, a summary, cost (Modal.com
  jobs), and how long it took. Open any job to see exactly what was selected and which options
  it used, plus its steps, progress and full log; a job that is still
  running keeps updating live.
- **Up to 3 jobs at once** (local and Modal.com combined). Starting a
  fourth shows a "too many jobs running" dialog with a shortcut to the
  Job Explorer. Two jobs never touch the same file: Preview lists any
  selected file another running job already holds, and Begin stays
  hidden until you remove them from the selection.

## Setup

1. **Install uv and sync the environment** (never install into system
   Python). `uv` reads `pyproject.toml` / `uv.lock`, creates `.venv`, and
   installs the pinned Python 3.12 and every dependency in one step:

   ```bash
   uv sync
   ```

   Python 3.12 is pinned deliberately — `ctranslate2`/`faster-whisper`
   wheel availability for very recent Python releases isn't guaranteed,
   and `uv` fetches 3.12 automatically if it isn't already installed.

2. **ffmpeg** must be on `PATH` (provides both `ffmpeg` and `ffprobe`).
   `scoop install ffmpeg`, `choco install ffmpeg`, or see
   [ffmpeg.org/download](https://ffmpeg.org/download.html).

3. **Run it**:

   ```bash
   uv run uvicorn backend.main:app
   ```

   Then open `http://localhost:8000`. (Or double-click `LocalScribe.bat`.)

4. **Run the tests** (dev dependencies are installed by `uv sync`):

   ```bash
   uv run pytest
   ```

   Add a dependency with `uv add <pkg>` (or `uv add --dev <pkg>` for
   test/lint tools); never edit the dependency lists by hand.

## Using it

1. Paste a folder path and click **Analyze**.
2. Pick a scope (current folder, or including subfolders) with the radio
   buttons, then expand Video/Audio to select individual files (or use
   the type-level checkbox to select all of that type at once).
3. Choose a model, output format(s), and execution (Local or Modal.com).
4. Click **Preview** to see estimated time/cost per phase, then **Begin**.
5. Watch progress; **Cancel** interrupts the step currently in flight
   immediately (it doesn't wait for the current file to finish) — Cleanup
   still runs afterward for any file that got an intermediate WAV
   extracted, so "Cancelling…" can take a few seconds to settle while that
   finishes.
6. Review the diagnostics summary once it's done.
7. Open **Job Explorer** (top bar) any time to find a past or running
   job. Click a row to open its details page (still under the Job
   Explorer tab); **← Back to Job Explorer** returns to the list. The top
   bar shows how many of the 3 job slots are in use.

Output files land next to the source file with the same base name (e.g.
`clip.mp4` → `clip.txt`, `clip.srt`, …). If "delete intermediate audio
files" is checked, the WAV extracted from a video file is removed once
transcription succeeds — an audio file you already had is never touched.

## Modal.com (optional GPU execution)

To run transcription on a Modal.com GPU instead of locally:

1. Sign up at [modal.com](https://modal.com) and create an API token at
   [modal.com/settings/tokens](https://modal.com/settings/tokens) — this
   gives you a **Token ID** and **Token Secret**.
2. In the app, select **Modal.com** as the execution mode, pick a GPU
   type (rates shown are approximate — verify current pricing at
   [modal.com/pricing](https://modal.com/pricing); **L4** is recommended
   as the best cost/throughput balance for Whisper inference), and paste
   in the Token ID/Secret.
3. Your Token ID/Secret are saved in `user_prefs.json` so you don't have
   to re-enter them each time. **This means they're stored in plaintext
   on your local disk.** The file is gitignored (never committed) and the
   credentials are never sent anywhere but Modal itself, but be aware of
   this if you share this machine or that file with anyone.

No prior `modal deploy` or `modal token set` is needed for the app itself
— it builds and runs an ephemeral Modal app per request using the
credentials you enter in the UI. (If you separately use the `modal` CLI
for other things, note that a manually-configured local profile is
overridden by whatever credentials the app sends for its own requests.)

Model weights are cached across runs, so each model size is downloaded
once: locally into the project's `models/` folder (set
`LOCALSCRIBE_MODEL_DIR` to move it), and for Modal.com into its own
separate Modal Volume (`localscribe-whisper-model-cache`). Optionally, add
a [Hugging Face token](https://huggingface.co/settings/tokens) in the
Options panel (applies to both Local and Modal execution) to raise the
download rate limit for that first download — unauthenticated requests
are capped lower and can occasionally get rate-limited.

## Job history

Jobs are recorded in a local SQLite file, `job_history.db` (created at
runtime, gitignored, never committed): what each job was run with, its
steps, and every progress/log event, so a finished job can be replayed
exactly. Only the **50 most recent** jobs are kept; a running job is never
pruned. Modal.com and Hugging Face tokens are **never** stored with a job.
If the server stops while a job is running, that job shows as
**Interrupted** the next time it starts.

**Jobs from before job history existed** can be brought in from their old
log files (one-time, safe to re-run):

```bash
uv run python -m backend.legacy_import --dry-run   # preview
uv run python -m backend.legacy_import             # import
```

Old logs never recorded the folder, file sizes/durations, output formats or
the steps estimate, so those show as "not recorded" for imported jobs; the
file list, log, result, time and cost are the real ones. Stop the server
before running it with `uv run` (uv re-syncs the environment the server is
using), or call `.venv\Scripts\python.exe -m backend.legacy_import` directly.

Handy for your own analysis — e.g. with [DuckDB](https://duckdb.org)
(not required by the app):
`duckdb -c "select * from read_json('logs/*.jsonl')"` reads the detailed
per-job process logs directly.

## Logs

Every transcription job writes a JSON-line log file to
`logs/<timestamp>_<short-job-id>.jsonl` (created at runtime, gitignored,
never committed), timestamped so the most recent run is easy to spot,
with full detail — including full tracebacks for failures — for
troubleshooting beyond the short, friendly message shown in the UI.

## Project structure

See [docs/code-tree.md](docs/code-tree.md) for the annotated tree. In short:

```text
backend/     FastAPI app, job registry + SQLite history, pipeline, transcription engines
frontend/    index.html + app.js (Home), jobs.html + jobs.js (Job Explorer),
             common.js (shared helpers + nav), style.css -- no build step
tests/       pytest suite (uv run pytest)
docs/        PRD, plan, code tree
```

## License

MIT — see [LICENSE](LICENSE).
