"""Local web interface for the meeting minutes pipeline."""

import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

import mom_pipeline

# Use the previously downloaded Whisper model for web runs.
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
ARTIFACTS = {
    "meeting_minutes.pdf": "Minutes of meeting · PDF",
    "meeting_minutes.docx": "Minutes of meeting · Word",
    "original_transcript.txt": "Original transcript",
    "english_transcript.txt": "English transcript",
    "transcript_with_timestamps.txt": "Timestamped transcript",
    "summary.txt": "Meeting summary",
    "summary.json": "Meeting summary data",
    "meeting_intelligence.json": "Meeting intelligence",
    "processed_audio.wav": "Processed audio",
    "stage1_result.json": "Transcription data",
    "mom_data.json": "Minutes data",
    "run_info.json": "Run information",
}
PREVIEWS = {"original_transcript.txt", "english_transcript.txt", "summary.txt", "meeting_minutes.pdf"}

app = FastAPI(title="MoM Generator")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/frontend", StaticFiles(directory=ROOT / "frontend"), name="frontend")
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meeting")
jobs = {}
logger = logging.getLogger(__name__)


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


def process(run_id, source, output):
    status = jobs[run_id]

    def update(stage):
        jobs[run_id] = {**status, "state": "running", "stage": stage}

    try:
        if mom_pipeline.LLM_PROVIDER != "ollama":
            raise RuntimeError("Set LLM_PROVIDER to ollama in mom_pipeline.py for local web processing.")
        mom_pipeline.run_pipeline(source, output, on_stage=update)
        if any(not (output / name).is_file() for name in ARTIFACTS):
            raise RuntimeError("The pipeline did not generate every expected output file.")
    except Exception as error:
        logger.exception("Meeting run %s failed", run_id)
        jobs[run_id] = {
            **jobs[run_id], "state": "failed", "error": str(error),
            "ended": time.monotonic(),
        }
    else:
        jobs[run_id] = {
            **status, "state": "complete", "stage": "Minutes ready",
            "ended": time.monotonic(),
        }
    finally:
        source.unlink(missing_ok=True)
        source.parent.rmdir()


@app.post("/api/runs", status_code=202)
def submit(request: Request, file: UploadFile):
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "Upload recordings from the local app.")
    filename = Path((file.filename or "").replace("\\", "/")).name
    if Path(filename).suffix.lower() not in mom_pipeline.SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "Choose a supported recording format such as WAV, MP3, or M4A.")
    if file.size == 0:
        raise HTTPException(400, "The recording is empty. Choose another file.")

    run_id = uuid4()
    run = RUNS / str(run_id)
    upload = run / "upload"
    upload.mkdir(parents=True)
    source = upload / filename
    try:
        with source.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
        jobs[run_id] = {"state": "queued", "stage": "Waiting to process", "started": time.monotonic()}
        worker.submit(process, run_id, source, run / "outputs")
    except Exception:
        jobs.pop(run_id, None)
        shutil.rmtree(run)
        raise
    return {"id": str(run_id)}


@app.get("/api/runs/{run_id}")
def status(run_id: UUID):
    job = jobs.get(run_id)
    output = RUNS / str(run_id) / "outputs"
    if job is None:
        if not all((output / name).is_file() for name in ARTIFACTS):
            raise HTTPException(404, "This run is unavailable. Start a new upload.")
        result = {"state": "complete", "stage": "Minutes ready"}
    else:
        result = {
            "state": job["state"], "stage": job["stage"],
            "elapsed_seconds": round(job.get("ended", time.monotonic()) - job["started"]),
        }
        if "error" in job:
            result["error"] = job["error"]
    if result["state"] == "complete":
        result["files"] = [
            {"name": name, "label": label, "size": (output / name).stat().st_size,
             "download_url": f"/api/runs/{run_id}/files/{name}"}
            for name, label in ARTIFACTS.items()
        ]
    return result


@app.get("/api/runs/{run_id}/files/{name}")
def artifact(run_id: UUID, name: str, preview: bool = False):
    path = RUNS / str(run_id) / "outputs" / name
    if name not in ARTIFACTS or not path.is_file() or (preview and name not in PREVIEWS):
        raise HTTPException(404, "This file is unavailable.")
    return FileResponse(path, filename=name, content_disposition_type="inline" if preview else "attachment")
