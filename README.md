# D&D Session Transcriber

![screenshot](docs/screenshot.png)
![screenshot](docs/screenshot2.png)
![screenshot](docs/screenshot3.png)

Local video/audio transcription app with speaker diarization, optimized for recordings of your tabletop RPG sessions.  
Uses **WhisperX** on NVIDIA GPU for fast, accurate German transcription with speaker labels.

## Requirements

- **Python 3.11+**
- **NVIDIA GPU** with CUDA support (tested on RTX 5080 (you may need to adjust your pytorch version for non-blackwell arch.))
- **ffmpeg** installed and on PATH ([download](https://ffmpeg.org/download.html))
- **Node.js 18+** (for frontend dev; not needed if using pre-built static files)
- **HuggingFace Token** (optional, for speaker diarization via pyannote)

## Quick Start

### 1. Backend Setup

The easiest way is to use the start script (`start.bat` / `start.sh`) which handles everything automatically.

For manual setup:

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Install PyTorch with CUDA FIRST (adjust cu128 to match your GPU/CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Then install the rest
pip install -r requirements.txt
```

> **Note:** PyTorch must be installed separately before `requirements.txt` because it needs
> the `--index-url` flag to pull the CUDA-enabled build. The default PyPI version is CPU-only.
> If you have a non-Blackwell GPU, change `cu128` to match your CUDA version (e.g. `cu121`, `cu124`).

### 2. HuggingFace Token (required for speaker diarization)

Log in via the CLI (recommended — token is cached automatically):
```bash
huggingface-cli login
```

Or set an environment variable:
```bash
set HF_TOKEN=hf_your_token_here        # Windows
export HF_TOKEN=hf_your_token_here     # Linux/Mac
```

> **Important:** You must accept the license/conditions on **all three** of these HuggingFace model pages for diarization to work:
> 1. [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) — the diarization pipeline used by WhisperX
> 2. [pyannote/segmentation](https://huggingface.co/pyannote/segmentation) — required dependency of the diarization pipeline
> 3. [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) — additional segmentation model
>
> Sign in with the same HuggingFace account your token belongs to, then click "Agree and access repository" on each page.

### 3. Frontend Setup

```bash
cd frontend
npm install
npm run build    # Build static files served by backend
```

### 4. Run

```bash
# Terminal 1: Backend (serves API + built frontend)
cd backend
venv\Scripts\activate
python main.py

# Open http://localhost:8000 in your browser
```

#### Development Mode (hot reload)

```bash
# Terminal 1: Backend
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Frontend dev server
cd frontend
npm run dev
```

## Features

- **Drag & Drop** video/audio files (mp4, mkv, wav, mp3, etc.)
- **Audio Preprocessing**: loudnorm, compression, Demucs vocal separation, highpass/lowpass filters
- **WhisperX** transcription with CUDA acceleration (float16)
- **Speaker Diarization** via pyannote (requires HF_TOKEN)
- **Live Progress** via WebSocket (step, percent, log streaming)
- **Export**: TXT (speaker blocks), JSON (raw segments), SRT subtitles
- **Speaker Rename**: Map SPEAKER_00 → "Thomas/DM" etc.
- **Search** through transcript segments

## Architecture

```
backend/
  main.py              # FastAPI app, routes, WebSocket
  worker.py            # Processing pipeline (async)
  models.py            # Pydantic models
  utils_subprocess.py  # Subprocess runner with streaming
  requirements.txt
frontend/
  src/
    App.jsx            # Main React component
    ...
  package.json
  vite.config.js
jobs/                  # Created at runtime, one folder per job
```

## Notes

- All processing is local – no data leaves your machine.
- Demucs is optional; if not installed, it will be skipped with a warning.
- ffmpeg is required; the app checks on startup and shows a clear error if missing.
- Max upload size is configurable via `MAX_UPLOAD_MB` env var (default: 10000 MB).
