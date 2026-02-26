"""FastAPI application – REST + WebSocket for D&D Session Transcriber."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Dict

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from models import (
    JobCreateRequest,
    JobState,
    JobStatus,
    PipelineStep,
    PreprocessingOptions,
    SpeakerRenameRequest,
    WSEvent,
)
from utils_subprocess import check_ffmpeg
from worker import JOBS_DIR, get_job_dir, run_pipeline, request_cancel


def _get_hf_token() -> str | None:
    """Get HuggingFace token: env var first, then huggingface-cli login cache."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
VIDEOS_DIR = Path(os.environ.get("VIDEOS_DIR", str(Path(__file__).parent.parent / "videos")))
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".webm", ".mov", ".flv", ".wav", ".mp3", ".flac", ".ogg", ".m4a"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# In-memory job store
jobs: Dict[str, JobState] = {}

# WebSocket connections per job
ws_connections: Dict[str, list[WebSocket]] = {}


# ──────────────────────────────────────────────────────────────
# Lifespan (startup / shutdown)
# ──────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Videos folder: %s", VIDEOS_DIR.resolve())
    if not check_ffmpeg():
        logger.error("ffmpeg not found on PATH! Audio extraction will fail.")
    else:
        logger.info("ffmpeg found ✓")
    hf = _get_hf_token()
    if hf:
        logger.info("HuggingFace token found ✓ – diarization available")
    else:
        logger.warning("No HuggingFace token found – diarization will be disabled")
        logger.warning("  Fix: run 'huggingface-cli login' or set HF_TOKEN env var")

    # Load persisted job states
    if JOBS_DIR.exists():
        for jd in JOBS_DIR.iterdir():
            state_file = jd / "job_state.json"
            if state_file.exists():
                try:
                    with open(state_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    jobs[data["job_id"]] = JobState(**data)
                except Exception as e:
                    logger.warning("Failed to load job state %s: %s", jd.name, e)

    yield  # App runs here
    # ── Shutdown ── (nothing to clean up)


# ──────────────────────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────────────────────
app = FastAPI(title="D&D Session Transcriber", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────
# Helper: broadcast WS event
# ──────────────────────────────────────────────────────────────
def make_event_callback(job_id: str):
    def callback(event: WSEvent):
        conns = ws_connections.get(job_id, [])
        data = event.model_dump()
        for ws in conns:
            try:
                asyncio.get_event_loop().create_task(ws.send_json(data))
            except Exception:
                pass
    return callback


# ──────────────────────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "ffmpeg": check_ffmpeg(),
        "hf_token": bool(_get_hf_token()),
        "videos_dir": str(VIDEOS_DIR.resolve()),
    }


@app.get("/api/videos")
async def list_videos():
    """List video/audio files in the local videos folder."""
    files = []
    if VIDEOS_DIR.exists():
        for f in sorted(VIDEOS_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
                stat = f.stat()
                files.append({
                    "name": f.name,
                    "size_mb": round(stat.st_size / 1024 / 1024, 1),
                    "modified": stat.st_mtime,
                })
    return {"videos_dir": str(VIDEOS_DIR.resolve()), "files": files}


from pydantic import BaseModel as _BaseModel

class _JobStartRequest(_BaseModel):
    filename: str
    language: str = "de"
    diarization: bool = True
    expected_speakers: int = 6
    dynamic_speakers: bool = False
    normalize: bool = True
    compressor: bool = True
    demucs: bool = True
    highpass: bool = False
    lowpass: bool = False


@app.post("/api/jobs")
async def create_job(req: _JobStartRequest):
    """Start a transcription job from a local video file."""
    input_path = VIDEOS_DIR / req.filename
    if not input_path.exists() or not input_path.is_file():
        raise HTTPException(404, f"File not found: {req.filename}")
    if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {input_path.suffix}")

    job_id = uuid.uuid4().hex[:12]

    # Create job state
    job = JobState(
        job_id=job_id,
        filename=req.filename,
        language=req.language,
        diarization=req.diarization,
        expected_speakers=req.expected_speakers,
        dynamic_speakers=req.dynamic_speakers,
        preprocessing=PreprocessingOptions(
            normalize=req.normalize,
            compressor=req.compressor,
            demucs=req.demucs,
            highpass=req.highpass,
            lowpass=req.lowpass,
        ),
    )
    jobs[job_id] = job

    # Start pipeline in background – reads directly from videos folder
    asyncio.create_task(run_pipeline(job, input_path, make_event_callback(job_id)))

    return {"job_id": job_id, "status": job.status.value}


@app.get("/api/jobs")
async def list_jobs():
    """List all jobs."""
    return [
        {
            "job_id": j.job_id,
            "status": j.status.value,
            "filename": j.filename,
            "progress": j.progress,
            "current_step": j.current_step.value,
            "created_at": j.created_at,
        }
        for j in sorted(jobs.values(), key=lambda x: x.created_at, reverse=True)
    ]


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Get full job state."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job.model_dump()


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job and its files."""
    job = jobs.pop(job_id, None)
    if not job:
        raise HTTPException(404, "Job not found")
    job_dir = JOBS_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    return {"deleted": True}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Request cancellation of a running job."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != JobStatus.RUNNING:
        raise HTTPException(400, f"Job is not running (status: {job.status.value})")
    request_cancel(job_id)
    return {"status": "cancel_requested", "job_id": job_id}


@app.get("/api/jobs/{job_id}/files/{filename}")
async def download_file(job_id: str, filename: str):
    """Download an output file."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    file_path = JOBS_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(
        file_path,
        media_type="application/octet-stream",
        filename=filename,
    )


@app.post("/api/jobs/{job_id}/speakers")
async def rename_speakers(job_id: str, req: SpeakerRenameRequest):
    """Update speaker name mapping and re-export."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    job.speaker_map = req.speaker_map
    job_dir = JOBS_DIR / job_id

    # Persist mapping
    with open(job_dir / "speaker_map.json", "w", encoding="utf-8") as f:
        json.dump(req.speaker_map, f, ensure_ascii=False, indent=2)

    # Re-export with new names if we have segments
    if job.segments:
        from worker import step_export

        def log_cb(msg: str):
            job.log.append(msg)

        # Rebuild result dict from segments
        result = {
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text, "speaker": s.speaker}
                for s in job.segments
            ]
        }
        await step_export(job, result, job_dir, log_cb)

    return {"status": "ok", "speaker_map": job.speaker_map}


# ──────────────────────────────────────────────────────────────
# WebSocket for live progress
# ──────────────────────────────────────────────────────────────

@app.websocket("/api/jobs/{job_id}/ws")
async def job_websocket(websocket: WebSocket, job_id: str):
    await websocket.accept()

    if job_id not in ws_connections:
        ws_connections[job_id] = []
    ws_connections[job_id].append(websocket)

    try:
        # Send current state immediately
        job = jobs.get(job_id)
        if job:
            await websocket.send_json({
                "event": "state",
                "step": job.current_step.value,
                "progress": job.progress,
                "message": f"Current step: {job.current_step.value}",
            })

        # Keep connection alive, relay any client messages
        while True:
            try:
                _ = await asyncio.wait_for(websocket.receive_text(), timeout=30)
            except asyncio.TimeoutError:
                # Send ping
                await websocket.send_json({"event": "ping"})
            except WebSocketDisconnect:
                break
    except Exception:
        pass
    finally:
        if job_id in ws_connections:
            ws_connections[job_id] = [
                ws for ws in ws_connections[job_id] if ws != websocket
            ]


# ──────────────────────────────────────────────────────────────
# Serve frontend static files (built React app)
# ──────────────────────────────────────────────────────────────
FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    async def root():
        return JSONResponse({
            "message": "D&D Session Transcriber API. Frontend not built yet.",
            "hint": "Run 'cd frontend && npm install && npm run build' to build the frontend.",
        })


# ──────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
