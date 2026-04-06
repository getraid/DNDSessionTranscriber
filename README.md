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
- **Anti-repetition**: `repetition_penalty` tuned to prevent Whisper looping on silence without discarding real segments
- **Speaker Diarization** via pyannote (requires HF_TOKEN)
- **Speaker Profiles**: enroll real voices, auto-label speakers by name using voice embeddings
- **Live Progress** via WebSocket (step, percent, log streaming)
- **Export**: TXT (speaker blocks), JSON (raw segments), SRT subtitles
- **Speaker Rename**: Map SPEAKER_00 → "Thomas/DM" etc.
- **Search** through transcript segments

## Speaker Profiles

The **Speakers** tab lets you enroll real voices so the transcriber can replace generic `SPEAKER_00` labels with actual names.

### How it works

1. Add a speaker (e.g. "Thomas_DM") in the Speakers tab
2. Upload 1–5 clean audio clips of that person speaking alone (WAV/MP3, 5–10s each)
3. Click **Generate Embeddings** — this runs the `pyannote/wespeaker-voxceleb-resnet34-LM` model to produce a 256-dim voice fingerprint
4. Enable **Use Speaker Profiles** when starting a transcription job

After diarization, the pipeline groups all segments per diarizer cluster (SPEAKER_00, SPEAKER_01…), scores every segment's embedding against all enrolled profiles, and assigns the name with the highest averaged cosine similarity to the whole cluster (**weighted cluster vote**). This means one noisy short segment can't override the consensus of a 20-segment cluster.

### Matching modes

| Mode | Behaviour |
|---|---|
| **Threshold + margin** (default) | Cluster must exceed similarity threshold AND beat second place by the margin gap, otherwise stays as SPEAKER_XX |
| **Always pick highest score** (greedy) | Same cluster vote, but always assigns the winner — no threshold/margin rejection. Every cluster gets a name. Useful when you want no SPEAKER_XX left over. |

### Tuning tips

- **Threshold** (default 0.75): raise if wrong speakers are being matched, lower if correct speakers keep getting rejected
- **Min margin** (default 0.05): raise if two similar voices are being confused with each other
- Enroll clips taken from the **same recording setup** as the session — mic distance and room acoustics affect the embedding significantly
- More clips = more robust average; 3–5 diverse clips (different energy levels, sentence types) is better than one long one

### Debug CSV

When speaker profiles are used, a `speaker_debug.csv` is available for download in the results view. Columns: `start`, `end`, `diarizer_label`, `assigned`, one score column per enrolled speaker, `text`. Use this to diagnose why a cluster was or wasn't matched.

## Architecture

```
backend/
  main.py              # FastAPI app, routes, WebSocket
  worker.py            # Processing pipeline (async)
  models.py            # Pydantic models
  speaker_profiles.py  # Speaker enrollment, embedding generation, cosine matching
  utils_subprocess.py  # Subprocess runner with streaming
  requirements.txt
frontend/
  src/
    App.jsx            # Main React component
    ...
  package.json
  vite.config.js
jobs/                  # Created at runtime, one folder per job
speakers/              # Speaker profile folders (clips + embedding.npy per speaker)
```

## Notes

- All processing is local – no data leaves your machine.
- Demucs is optional; if not installed, it will be skipped with a warning.
- ffmpeg is required; the app checks on startup and shows a clear error if missing.
- Max upload size is configurable via `MAX_UPLOAD_MB` env var (default: 10000 MB).
- Speaker embedding model (`wespeaker-voxceleb-resnet34-LM`) requires accepting the model license on HuggingFace and having `HF_TOKEN` set.
