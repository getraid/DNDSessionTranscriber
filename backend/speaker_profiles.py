"""Speaker profile management: audio clips → embeddings → identity matching."""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

SPEAKERS_DIR = Path(__file__).parent.parent / "speakers"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".weba", ".webm"}

# Minimum cosine-similarity to accept a speaker match.
# Tuned for pyannote/wespeaker-voxceleb-resnet34-LM (typical range 0.5-0.9).
SIMILARITY_THRESHOLD = 0.65

# ──────────────────────────────────────────────────────────────
# Lazy-loaded inference model
# ──────────────────────────────────────────────────────────────
_inference = None  # pyannote.audio.Inference instance


def _get_inference(hf_token: str | None = None):
    """Return (possibly cached) Inference object for wespeaker embeddings."""
    global _inference
    if _inference is None:
        from pyannote.audio import Model, Inference
        import torch

        load_kwargs: dict = {}
        if hf_token:
            load_kwargs["use_auth_token"] = hf_token

        model = Model.from_pretrained(
            "pyannote/wespeaker-voxceleb-resnet34-LM",
            **load_kwargs,
        )

        # Fall back to CPU if CUDA is unavailable or out of memory
        if torch.cuda.is_available():
            try:
                torch.cuda.mem_get_info()  # raises if device is unusable
                device = torch.device("cuda")
            except Exception:
                device = torch.device("cpu")
        else:
            device = torch.device("cpu")

        _inference = Inference(model, window="whole", device=device)
    return _inference


def _safe_name(name: str) -> str:
    """Sanitize speaker name so it is safe to use as a directory name."""
    return re.sub(r"[^\w\-_. ]", "_", name).strip()


# ──────────────────────────────────────────────────────────────
# Directory helpers
# ──────────────────────────────────────────────────────────────

def get_speaker_dir(name: str) -> Path:
    return SPEAKERS_DIR / _safe_name(name)


def list_speakers() -> list[dict]:
    """Return info dicts for all speaker profiles."""
    results = []
    if not SPEAKERS_DIR.exists():
        return results
    for entry in sorted(SPEAKERS_DIR.iterdir()):
        if not entry.is_dir():
            continue
        clips = [
            f.name
            for f in sorted(entry.iterdir())
            if f.suffix.lower() in AUDIO_EXTENSIONS
        ]
        has_embedding = (entry / "embedding.npy").exists()
        results.append(
            {"name": entry.name, "clips": clips, "has_embedding": has_embedding}
        )
    return results


def create_speaker(name: str) -> dict:
    """Create empty speaker directory. Returns speaker info dict."""
    safe = _safe_name(name)
    if not safe:
        raise ValueError("Speaker name is empty after sanitization")
    speaker_dir = SPEAKERS_DIR / safe
    speaker_dir.mkdir(parents=True, exist_ok=True)
    return {"name": safe, "clips": [], "has_embedding": False}


def save_clip(name: str, filename: str, data: bytes) -> Path:
    """Save a raw audio file to the speaker's folder."""
    # Only allow safe filenames and known audio extensions
    safe_filename = re.sub(r"[^\w\-_. ()]", "_", Path(filename).name)
    if Path(safe_filename).suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {Path(filename).suffix}")
    speaker_dir = get_speaker_dir(name)
    speaker_dir.mkdir(parents=True, exist_ok=True)
    clip_path = speaker_dir / safe_filename
    clip_path.write_bytes(data)
    return clip_path


def delete_clip(name: str, clip_name: str) -> None:
    """Delete a specific audio clip (rejects path traversal)."""
    speaker_dir = get_speaker_dir(name)
    clip_path = (speaker_dir / clip_name).resolve()
    # Guard against path traversal
    if not str(clip_path).startswith(str(speaker_dir.resolve())):
        raise ValueError("Invalid clip path")
    if clip_path.exists() and clip_path.suffix.lower() in AUDIO_EXTENSIONS:
        clip_path.unlink()


def delete_speaker(name: str) -> None:
    """Remove a speaker's folder and all its contents."""
    speaker_dir = get_speaker_dir(name)
    if speaker_dir.exists():
        shutil.rmtree(speaker_dir)


# ──────────────────────────────────────────────────────────────
# Audio loading helpers (bypass pyannote's broken AudioDecoder)
# ──────────────────────────────────────────────────────────────

def _load_waveform(path: Path) -> dict:
    """
    Load a full audio file via torchaudio and return a pyannote-compatible
    dict {"waveform": (C, T) tensor, "sample_rate": int}.
    """
    import torch
    import torchaudio
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.dtype != torch.float32:
        waveform = waveform.to(torch.float32)
    return {"waveform": waveform, "sample_rate": sample_rate}


def _load_waveform_segment(path: Path, start: float, end: float) -> dict:
    """Load a time-bounded segment via torchaudio frame-accurate seeking."""
    import torch
    import torchaudio
    info = torchaudio.info(str(path))
    sr = info.sample_rate
    frame_offset = max(0, int(start * sr))
    num_frames = max(1, int((end - start) * sr))
    waveform, sample_rate = torchaudio.load(
        str(path), frame_offset=frame_offset, num_frames=num_frames
    )
    if waveform.dtype != torch.float32:
        waveform = waveform.to(torch.float32)
    return {"waveform": waveform, "sample_rate": sample_rate}


# ──────────────────────────────────────────────────────────────
# Embedding generation
# ──────────────────────────────────────────────────────────────

def generate_embedding(name: str, hf_token: str | None = None) -> tuple[np.ndarray, dict]:
    """
    Extract mean speaker embedding from all audio clips and save as embedding.npy.
    Returns (L2-normalised embedding, info dict with clip stats).
    """
    import logging
    log = logging.getLogger(__name__)

    speaker_dir = get_speaker_dir(name)
    clips = [
        p for p in sorted(speaker_dir.iterdir())
        if p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if not clips:
        raise ValueError(f"No audio clips found for speaker '{name}'")

    log.info("[%s] Loading inference model...", name)
    inference = _get_inference(hf_token)
    embeddings: list[np.ndarray] = []
    clip_info: list[dict] = []

    for clip_path in clips:
        try:
            import torchaudio
            info = torchaudio.info(str(clip_path))
            duration_s = info.num_frames / info.sample_rate
            log.info("[%s] Processing %s (%.1fs, %dHz, %dch)",
                     name, clip_path.name, duration_s, info.sample_rate, info.num_channels)
            audio = _load_waveform(clip_path)
            emb = inference(audio)
            arr = np.array(emb).flatten()
            embeddings.append(arr)
            clip_info.append({"file": clip_path.name, "duration_s": round(duration_s, 2), "emb_dim": arr.size})
            log.info("[%s]   → embedding dim=%d  norm=%.4f", name, arr.size, float(np.linalg.norm(arr)))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to extract embedding from {clip_path.name}: {exc}"
            ) from exc

    mean_emb: np.ndarray = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_emb)
    if norm > 0:
        mean_emb = mean_emb / norm

    np.save(speaker_dir / "embedding.npy", mean_emb)
    log.info("[%s] Saved embedding — %d clips, dim=%d, final norm=%.4f",
             name, len(clips), mean_emb.size, float(np.linalg.norm(mean_emb)))
    return mean_emb, {"clips_processed": len(clips), "clip_details": clip_info, "embedding_dim": mean_emb.size}


# ──────────────────────────────────────────────────────────────
# Profile loading & matching
# ──────────────────────────────────────────────────────────────

def load_profile(name: str) -> Optional[np.ndarray]:
    """Load stored embedding for a speaker, or None if not generated yet."""
    emb_path = get_speaker_dir(name) / "embedding.npy"
    if not emb_path.exists():
        return None
    return np.load(emb_path)


def load_all_profiles() -> dict[str, np.ndarray]:
    """Return {name: embedding} for every speaker that has a generated embedding."""
    profiles: dict[str, np.ndarray] = {}
    if not SPEAKERS_DIR.exists():
        return profiles
    for entry in SPEAKERS_DIR.iterdir():
        if not entry.is_dir():
            continue
        emb = load_profile(entry.name)
        if emb is not None:
            profiles[entry.name] = emb
    return profiles


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def best_match(
    embedding: np.ndarray,
    profiles: dict[str, np.ndarray],
    threshold: float = SIMILARITY_THRESHOLD,
    margin: float = 0.10,
) -> tuple[Optional[str], float, float]:
    """
    Return (speaker_name, best_sim, second_sim) for the best matching profile.
    Returns (None, best_sim, second_sim) if:
      - best score is below threshold, OR
      - gap between best and second-best is below margin (too ambiguous).
    """
    scores = sorted(
        [(name, cosine_similarity(embedding, emb)) for name, emb in profiles.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    if not scores:
        return None, 0.0, 0.0
    best_name, best_sim = scores[0]
    second_sim = scores[1][1] if len(scores) > 1 else 0.0
    if best_sim < threshold:
        return None, best_sim, second_sim
    if len(scores) > 1 and (best_sim - second_sim) < margin:
        return None, best_sim, second_sim  # too ambiguous
    return best_name, best_sim, second_sim
