# PRD — LocalScribe_whisper_modal

## 1. Overview

A locally-hosted web app that scans a folder (recursively) for audio/video
files, lets the user pick which ones to transcribe with an open-source
Whisper model, and runs the transcription either on the user's own machine
(CPU) or on Modal.com GPUs. Output transcripts are written next to the
source files in the user's chosen formats.

**Problem:** transcribing a batch of local media files today means manually
running ffmpeg and a Whisper CLI per file, tracking costs/time by hand, and
having no single place to see progress or failures across a folder tree.

**Goal:** a single local page where the user points at a folder, picks
files and settings, previews estimated time/cost, and gets transcripts with
a clear progress view and an end-of-run diagnostics summary.

## 2. Users & scope

Single local user running the app on their own machine (no auth, no
multi-tenant concerns). Out of scope: cloud hosting of the app itself,
support for engines other than faster-whisper, translation (transcription
only), streaming/live audio.

## 3. User flow

1. Paste a folder path, click **Analyze**.
2. Review file counts/size/duration for **Current folder** vs **Including
   subfolders**, pick a scope, expand Video/Audio to select individual
   files (or select-all per type).
3. Choose Whisper model, output formats, execution mode (Local or
   Modal.com — with GPU type + Modal credentials if remote), and whether to
   delete intermediate audio files afterward.
4. Click **Preview** to see estimated time/cost per phase, then **Begin**.
5. Watch a progress bar and concise status log; **Cancel** if needed —
   interrupts the in-flight step immediately, then Cleanup still runs for
   any file with an extracted intermediate WAV.
6. Review the diagnostics summary (succeeded/failed counts, actual
   time/cost totals) once the run ends.

## 4. Functional requirements

### 4.1 Folder scan
- Recursive walk of the given folder; classify files as video/audio by
  extension.
- Report count, total size, total duration **both** for files directly in
  the folder and for the folder + all subfolders combined.
- Duration/size sourced via `ffprobe`/filesystem stat.

### 4.2 File selection UI
- One table, heading "Select the files to transcribe".
- Two folder-level scopes ("Current folder" / "Including subfolders") as
  **radio buttons** — always both enabled, so the user is never stuck
  unable to switch scope. Only one scope's file lists are selectable at a
  time; the other scope's Video/Audio rows (and their files, once
  expanded) are visibly greyed out and non-interactive.
- Under the active scope, Video and Audio each get an **accordion toggle**
  (left of a **tri-state checkbox** that selects/deselects all files of
  that type). Expanding lists individual files with their path relative to
  the scanned folder, duration, and size, each with its own checkbox.
- A live summary line below the table: "Selected: N files — ⟨size⟩,
  ⟨duration⟩".

### 4.3 Options
- Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`,
  `large-v3-turbo`.
- Both of these sit directly under the Hugging Face token field, in this
  order:
  1. **Translate to English** checkbox (default off). Whisper's translate
     task only ever outputs English (any language → English; no other
     targets). Disabled and unticked for models that can't translate
     (`large-v3-turbo`, fine-tuned without translation data — it ignores
     the task and emits source-language text); the backend rejects that
     combination with a 400 as well. When ticked, the language dropdown
     below is set to **English and disabled**; unticking re-enables it and
     restores its previous value. Because forcing `language=en` would make
     Whisper skip translating, the backend auto-detects the *source*
     language whenever translate is on. (In all cases the audio's real
     language is auto-detected and logged — see 4.5.)
  2. **Transcription script** (language) dropdown: **English (default)**,
     **Auto-detect**, and all 100 languages faster-whisper supports (list
     served by `GET /api/language-options`, defined in
     `backend/config.py`; if it can't load, the page says to restart the
     server). Whisper writes each language in its own native script, so
     this is also the script choice. A pinned language skips detection;
     Auto can mis-detect (e.g. English speech with a silent/noisy intro
     coming out as Tamil/Telugu), which is why English is the default.
- Output formats (multi-select): `txt`, `srt`, `vtt`, `json`, `tsv`.
- Execution: **Local** (CPU) or **Modal.com** (GPU).
  - Modal.com reveals a GPU type dropdown (T4/L4/A10G/A100/H100, each
    showing $/hr) with **L4 recommended and pre-selected by default**, and
    two credential fields — **Modal Token ID** and **Modal Token Secret**
    (password inputs).
- "Delete intermediate audio files when done" checkbox.
- Model/language/translate/formats/execution/GPU/credential selections
  persist across
  sessions in `user_prefs.json`, at the user's explicit request (revised
  from the original "credentials never persist" design) — the Token
  ID/Secret are stored there in **plaintext**; the file stays gitignored
  and the credentials are never transmitted anywhere but Modal itself.

### 4.4 Preview → Begin → Cancel
- **Preview** is enabled only once all required inputs are present; it
  renders an inline 3-phase estimate table (Audio Extraction /
  Transcription / Cleanup) with time + cost per phase and a total, then
  reveals **Begin**.
- **Begin** starts the job: overall progress bar, capped-height
  auto-scrolling status log, and a **Cancel** button.
- **Cancel** interrupts the in-flight step immediately rather than
  letting it run to completion: it kills an in-flight ffmpeg extraction,
  stops a local Whisper transcription between segments (the earliest
  point a lazily-computed segment generator can be checked), and cancels
  an in-flight Modal RPC (terminating the remote container, which also
  stops billing for it). Cleanup then still runs unconditionally
  afterward for every file that has an extracted intermediate WAV on
  disk, whether or not that file's later phase completed or failed — so
  "Cancelling…" can take a few seconds to settle while Cleanup finishes,
  even though the step that was actually running stopped immediately.

### 4.4a Job history, Job Explorer and parallel jobs
- **Job history.** Every job is recorded in a local SQLite file
  (`job_history.db`, gitignored): a snapshot of what it was run with
  (folder, selected files with sizes, options, steps estimate — never any
  token), its status, timings and result counts, and every event it
  emitted. The 50 most recent jobs are kept; a running job is never
  pruned. A job still marked running when the server starts belongs to a
  previous process and is marked **Interrupted**.
- **Statuses:** Running, Completed, Completed with failures, Cancelled,
  Failed, Interrupted. Interrupted and Cancelled jobs are not running.
- **Job Explorer page** (`/jobs.html`): table, newest first — Job ID, date,
  status, file count, size (GB), a summary (succeeded/failed/skipped,
  model, execution), cost (real cost of finished Modal.com jobs; "—" for
  local, running or interrupted jobs) and duration. Refreshes while any job runs.
- **Job details page** (`/job.html?id=<id>`, part of the Job Explorer tab,
  with a **← Back to Job Explorer** button): the job's snapshot (folder,
  selected files, options) read-only, its steps table, progress bar and
  full log, rebuilt by replaying the job's events. A running job
  continues live and can be cancelled. Old `/?job=<id>` links redirect here.
- **Navigation:** a top bar on both pages (Home, Job Explorer) with a live
  "N of 3 running" badge.
- **Parallel jobs:** at most **3** running at once, local and Modal.com
  counted together. Begin with 3 running is refused (HTTP 429) and shows a
  dialog with **View All Jobs** and **Close**. Sleep prevention is
  reference-counted so the PC stays awake until the last job ends.
- **Same-file guard:** two running jobs may not work on the same file.
  Files collide when they share folder and base name (extraction and
  outputs are written next to the source under that name), compared
  case-insensitively on Windows. Preview lists every selected file already
  held by a running job (with a link to that job) and withholds Begin until
  they are removed from the selection; the server enforces this too (HTTP 409).

### 4.5 Per-file pipeline
1. Extract audio via ffmpeg to a 16kHz mono WAV (same basename/folder as
   source), skipped for files that are already audio.
2. Transcribe (local faster-whisper, or an ephemeral Modal.com GPU
   function) → segments, using the selected language/task and the
   accuracy settings in 4.8. The audio's real spoken language is **always
   auto-detected** (VAD-filtered, up to 4 windows) and logged per file with
   its confidence, alongside what the output was (translated to English /
   written in a given script). Warnings are logged when detection
   confidence is below 60%, and when a forced non-English script differs
   from the detected language (the text is then written in that script,
   i.e. transliterated, not translated).
3. Write one output file per selected format (same basename/folder).
4. If cleanup is checked, delete the WAV generated in step 1 only (never a
   pre-existing original audio file).

Each stage emits a progress event; failures are caught per-file and shown
as a short plain-language message, with full detail written to the log
file.

### 4.6 Diagnostics
- On completion (finished or cancelled): a one-line summary ("N files
  processed — X succeeded, Y failed") plus a small Total / Per file / Per
  minute-of-media table for Processing time and Cost (actual measured
  values, not estimates). No per-file breakdown in the UI — full detail
  lives in the log files.

### 4.7 Model storage
- **Local**: weights are downloaded once into a fixed project folder,
  `models/` (gitignored; override with the `LOCALSCRIBE_MODEL_DIR` env
  var), passed to faster-whisper as `download_root`. Every later job and
  server restart reuses them. (This app does not run in Docker; if you
  containerize it, mount a persistent volume at that path.)
- **Modal.com**: a separate Modal Volume, `localscribe-whisper-model-cache`,
  mounted in the container at `/cache` and committed after model load so
  a first download persists. It is independent of the local folder and
  of the short-lived `localscribe-audio-uploads` Volume.

### 4.8 Accuracy settings (not exposed in the UI)
Shared by local and Modal via `build_decode_options()` in
`backend/config.py`: Silero VAD filter (drops silence/music before
decoding), `condition_on_previous_text=False` (stops one bad segment or
wrong-language run from poisoning later ones), temperature fallback with
compression-ratio / log-prob / no-speech thresholds pinned to Whisper's
reference values, word timestamps + `hallucination_silence_threshold=2s`,
beam size 5, and — for Auto only — language detection over up to 4
windows with a 0.5 probability threshold.

### 4.9 Logging
- JSON-line process logs written locally under `logs/` (gitignored,
  private — never committed).

## 5. Non-functional requirements
- No build step for the frontend (plain HTML/CSS/JS) — keeps the app
  simple to run (`uv sync` + `uvicorn`) with nothing else to install.
  Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`); `av`
  is pinned below 19 because `faster-whisper` 1.2.x is incompatible with it.
- No secrets committed to the repo — `user_prefs.json` is gitignored.
  Modal credentials *are* written there in plaintext (see 4.3), at the
  user's request, for convenience; never transmitted anywhere but Modal.
- Runs fully locally; the only outbound network call is to Modal.com when
  that execution mode is explicitly chosen.

## 6. Non-goals
- Multi-user access control, cloud deployment of the app itself,
  translation to any language other than English (Whisper limitation),
  live/streaming transcription, engines other than faster-whisper.

## 7. Open questions / risks
- `ctranslate2`/`faster-whisper` wheel availability on very recent Python
  versions (mitigated by pinning the project venv to Python 3.12 via
  `uv`).
- Modal.com GPU pricing changes over time — the in-app rate table is
  labeled "approximate, verify at modal.com/pricing".

## 8. Delivery plan

Six phases, each ending in a local git commit (after a secret/PII sweep),
tracked in Linear as project **LocalScribe_whisper_modal**
(1 phase = 1 milestone, since Linear Cycles can't be created via the
available API — milestones are the closest creatable "sprint" analog):

1. Frontend Prototype (mock data) — PDG-5..PDG-10
2. Backend Foundation & Folder Scan — PDG-11..PDG-15
3. Local Transcription Pipeline — PDG-16..PDG-22
4. Modal.com GPU Execution — PDG-23..PDG-26
5. Preferences, Diagnostics & Logging Polish — PDG-27..PDG-30
6. Packaging, Docs & QA — PDG-31..PDG-34

Full architecture, API surface, and rationale for each design decision
live in the engineering plan (see project history / Linear project
description); this PRD tracks the product-level requirements those
decisions satisfy.
