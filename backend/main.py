"""FastAPI app: serves the frontend and the API used by it."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    AUTO_LANGUAGE, DEFAULT_LANGUAGE, TRANSLATE_UNSUPPORTED_MODELS, WHISPER_LANGUAGES,
    validate_language_options,
)
from backend.estimator import UploadSizeExceededError, aggregate_phases, compute_steps
from backend.ffmpeg_utils import FfmpegNotFoundError
from backend.job_store import get_store
from backend.jobs import MAX_RUNNING_JOBS, create_job, find_file_conflicts, get_job, request_cancel, running_job_ids
from backend.models import PreferencesModel, PreviewRequest, ScanRequest, TranscribeRequest
from backend.pipeline import run_job_safe
from backend.scanner import FolderNotFoundError, scan_folder
from backend.system_info import get_local_resources

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
PREFS_PATH = PROJECT_ROOT / "user_prefs.json"

_prefs_lock = threading.Lock()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Any job still marked "running" in the history belongs to a previous
    # server process that is gone -- it can never finish, so say so.
    try:
        count = get_store().mark_interrupted()
        if count:
            logger.info("Marked %d job(s) from a previous run as interrupted", count)
    except Exception:  # noqa: BLE001 -- history problems must not stop the app starting
        logger.exception("Could not read the job history at startup")
    yield


app = FastAPI(title="LocalScribe_whisper_modal", lifespan=lifespan)


@app.middleware("http")
async def no_cache(request: Request, call_next):
    # This app has no build step or cache-busting filenames -- editing
    # frontend/app.js takes effect immediately on disk, but browsers cache
    # static files by default, so an already-open tab (or even a plain
    # reload) can keep running a stale copy after an update. Since this
    # is a single-user local tool, unconditionally disabling caching costs
    # nothing and removes an entire class of "I fixed it but the browser
    # didn't notice" confusion.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/scan")
def api_scan(req: ScanRequest):
    try:
        return scan_folder(req.folder_path)
    except FolderNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except NotADirectoryError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FfmpegNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/preferences")
def get_preferences():
    if not PREFS_PATH.exists():
        return {}
    try:
        return json.loads(PREFS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


@app.post("/api/preferences")
def save_preferences(prefs: PreferencesModel):
    # Includes modal_token_id/modal_token_secret at the user's request --
    # written in plaintext to PREFS_PATH (gitignored, local-only).
    # Merged into whatever's already on disk rather than overwriting the
    # whole file -- callers legitimately send partial updates (e.g. just
    # folder_history after a scan, separately from the options form's
    # full save), and a full overwrite would silently drop every field
    # that particular caller didn't happen to know about.
    #
    # exclude_unset=True (not "if v is not None") is what makes this
    # correct: it merges in only the fields this specific request body
    # actually included, whether their value is a real value or an
    # explicit null -- so a request that omits a field leaves it alone,
    # but a request that explicitly sends e.g. modal_token_id: null (the
    # frontend's way of saying "the field was cleared") actually clears
    # it, instead of the old value silently surviving forever because a
    # merge can never overwrite anything with a filtered-out None.
    #
    # Serialized by a lock and written atomically (temp file + replace):
    # the page fires several saves at once, and without this one request
    # could read the file while another was mid-write, see it as empty,
    # and write back only its own fields -- silently erasing everything
    # else (tokens, folder history). An unreadable file is therefore never
    # treated as "empty": the save is refused so nothing gets overwritten.
    with _prefs_lock:
        existing = {}
        if PREFS_PATH.exists():
            try:
                existing = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raise HTTPException(
                    status_code=500,
                    detail="user_prefs.json could not be read, so nothing was saved (to avoid overwriting it). "
                           "Fix or restore the file and try again.",
                )
        existing.update(prefs.model_dump(exclude_unset=True))
        tmp_path = PREFS_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        os.replace(tmp_path, PREFS_PATH)
    return existing


@app.post("/api/browse-folder")
def browse_folder():
    # Opens a native OS folder-picker on the machine running the server --
    # only reasonable because this is a single-user, localhost-only tool
    # where the server and the browser are always the same machine.
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        raise HTTPException(status_code=501, detail="Native folder browser is not available on this system.")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        path = filedialog.askdirectory()
    finally:
        root.destroy()
    return {"path": path or None}


@app.get("/api/local-resources")
def api_local_resources():
    return get_local_resources()


@app.get("/api/language-options")
def api_language_options():
    # Single source of truth for the Options step's language dropdown and
    # the translate checkbox's disabled-model list (see config.py).
    return {
        "default": DEFAULT_LANGUAGE,
        "auto": AUTO_LANGUAGE,
        "languages": [{"code": c, "name": n} for c, n in sorted(WHISPER_LANGUAGES.items(), key=lambda kv: kv[1])],
        "translate_unsupported_models": sorted(TRANSLATE_UNSUPPORTED_MODELS),
    }


@app.post("/api/preview")
def api_preview(req: PreviewRequest):
    if req.execution == "modal" and not req.gpu:
        raise HTTPException(status_code=400, detail="GPU type is required for Modal.com execution.")
    try:
        validate_language_options(req.model, req.language, req.translate)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    files = [f.model_dump() for f in req.files]
    try:
        steps = compute_steps(files, req.model, req.execution, req.gpu, req.cleanup)
    except UploadSizeExceededError as e:
        raise HTTPException(status_code=400, detail=str(e))
    phases = aggregate_phases(steps, req.execution, req.cleanup)
    total_sec = sum(p["sec"] for p in phases)
    total_cost = sum(p["cost"] for p in phases)
    # Files another running job is already working on. The frontend lists
    # them and withholds Begin until they are removed from the selection.
    conflicts = find_file_conflicts(req.folder_path, [f["path"] for f in files])
    return {"phases": phases, "total": {"sec": total_sec, "cost": total_cost}, "conflicts": conflicts}


@app.post("/api/transcribe")
async def api_transcribe(req: TranscribeRequest):
    if req.execution == "modal" and not (req.modal_token_id and req.modal_token_secret):
        raise HTTPException(status_code=400, detail="Modal Token ID and Token Secret are required for Modal.com execution.")
    try:
        validate_language_options(req.model, req.language, req.translate)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    files = [f.model_dump() for f in req.files]
    try:
        # Defense in depth -- Begin never appears without a successful
        # Preview first (which already runs this same check), but this
        # endpoint could in principle be called directly.
        steps = compute_steps(files, req.model, req.execution, req.gpu, req.cleanup)
    except UploadSizeExceededError as e:
        raise HTTPException(status_code=400, detail=str(e))
    phases = aggregate_phases(steps, req.execution, req.cleanup)

    # The cap and same-file checks run with no `await` between them and
    # create_job() below, so on the single event loop two simultaneous
    # requests can never both pass the check and then both start.
    running = running_job_ids()
    if len(running) >= MAX_RUNNING_JOBS:
        return JSONResponse(status_code=429, content={
            "detail": f"{len(running)} jobs are already running (the limit is {MAX_RUNNING_JOBS}). "
                      "Wait for one to finish, then start this job.",
            "running_job_ids": running,
        })
    conflicts = find_file_conflicts(req.folder_path, [f["path"] for f in files])
    if conflicts:
        return JSONResponse(status_code=409, content={
            "detail": f"{len(conflicts)} selected file(s) are already being processed by a running job. "
                      "Remove them from the selection to continue.",
            "conflicts": conflicts,
        })

    job = create_job(
        build_snapshot(req, files),
        {"phases": phases, "total": {"sec": sum(p["sec"] for p in phases), "cost": sum(p["cost"] for p in phases)}},
    )
    asyncio.create_task(run_job_safe(
        job, req.folder_path, files, req.model, req.formats, req.execution, req.gpu, req.cleanup,
        req.modal_token_id, req.modal_token_secret, req.hf_token,
        req.language, req.translate,
    ))
    return {"job_id": job.id}


def build_snapshot(req: TranscribeRequest, files: list[dict]) -> dict:
    """What a job was run with, as shown later in the Job Explorer. Built
    field by field (never by dumping the request) so the Modal.com and
    Hugging Face tokens can never end up in the job history."""
    return {
        "folder_path": req.folder_path,
        "files": files,
        "model": req.model,
        "formats": req.formats,
        "execution": req.execution,
        "gpu": req.gpu,
        "cleanup": req.cleanup,
        "language": req.language,
        "translate": req.translate,
    }


@app.get("/api/jobs")
async def api_list_jobs():
    """Every kept job (the 50 most recent), newest first -- the Job
    Explorer table. `running_count` lets the page show the cap."""
    jobs_list = await asyncio.to_thread(get_store().list_jobs)
    return {"jobs": jobs_list, "running_count": len(running_job_ids()), "max_running": MAX_RUNNING_JOBS}


# Declared before /api/jobs/{job_id} so "running" isn't read as a job id.
@app.get("/api/jobs/running")
def api_running_jobs():
    """Cheap poll for the navigation badge."""
    ids = running_job_ids()
    return {"count": len(ids), "ids": ids, "max": MAX_RUNNING_JOBS}


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str):
    """One job's snapshot (what it was run with), steps table, status and
    result -- everything the main page needs to show it, except the
    event log, which comes from /stream."""
    job = await asyncio.to_thread(get_store().get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    job["live"] = get_job(job_id) is not None
    return job


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.get("/api/jobs/{job_id}/stream")
async def api_job_stream(job_id: str):
    """Server-sent events for one job: every event from the beginning, then
    live ones until it ends. Works for a running job (any number of
    viewers, attached at any time) and for a finished one (replayed from
    the job history)."""
    job = get_job(job_id)
    if job is None and not await asyncio.to_thread(get_store().job_exists, job_id):
        raise HTTPException(status_code=404, detail="Unknown job id.")

    async def event_source():
        if job is not None:
            async for event in job.stream():
                yield _sse(event)
        else:
            for event in await asyncio.to_thread(get_store().get_events, job_id):
                yield _sse(event)

    return StreamingResponse(event_source(), media_type="text/event-stream")


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str):
    if not request_cancel(job_id):
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return {"ok": True}


# Mounted last so it doesn't shadow the /api/* routes above.
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
