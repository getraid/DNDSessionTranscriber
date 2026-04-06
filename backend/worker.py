"""Processing pipeline for transcription jobs."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from models import JobState, JobStatus, PipelineStep, Segment, WSEvent
from utils_subprocess import run_command, check_demucs

logger = logging.getLogger(__name__)

JOBS_DIR = Path(__file__).parent.parent / "jobs"

# Set of job_ids that have been requested to cancel
_cancel_requests: set[str] = set()


def request_cancel(job_id: str):
    """Signal a running pipeline to stop."""
    _cancel_requests.add(job_id)


def is_cancelled(job_id: str) -> bool:
    return job_id in _cancel_requests


class CancelledError(Exception):
    """Raised when a job is cancelled by user."""
    pass


def get_job_dir(job_id: str) -> Path:
    d = JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _setup_job_logger(job_id: str, job_dir: Path) -> logging.Logger:
    """Create a dedicated file logger for this job."""
    job_logger = logging.getLogger(f"job.{job_id}")
    job_logger.setLevel(logging.DEBUG)
    # Remove old handlers if re-running
    job_logger.handlers.clear()

    fh = logging.FileHandler(job_dir / "pipeline.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    job_logger.addHandler(fh)
    return job_logger


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Pipeline steps
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def step_extract_audio(
    job: JobState,
    input_path: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> Path:
    """Extract audio from video to 16kHz mono WAV."""
    output = job_dir / "session_raw.wav"
    rc, _ = await run_command(
        [
            "ffmpeg", "-y", "-i", str(input_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(output),
        ],
        cwd=job_dir,
        on_output=log_cb,
    )
    if rc != 0:
        raise RuntimeError("ffmpeg audio extraction failed")
    return output


async def step_normalize(
    job: JobState,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> Path:
    """Two-pass loudnorm normalization via ffmpeg."""
    output = job_dir / "session_norm.wav"

    # Pass 1: measure
    rc, measure_out = await run_command(
        [
            "ffmpeg", "-y", "-i", str(input_wav),
            "-af", "loudnorm=print_format=json",
            "-f", "null", "-",
        ],
        cwd=job_dir,
        on_output=log_cb,
    )
    # Even if rc != 0 on null output, try to parse
    # Extract measured_* values for pass 2 (simplified: use single-pass if parse fails)
    # For robustness, use single-pass loudnorm
    rc, _ = await run_command(
        [
            "ffmpeg", "-y", "-i", str(input_wav),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "16000", "-ac", "1",
            str(output),
        ],
        cwd=job_dir,
        on_output=log_cb,
    )
    if rc != 0:
        raise RuntimeError("Loudnorm normalization failed")
    return output


async def step_compress(
    job: JobState,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> Path:
    """Dynamic range compression via ffmpeg acompressor."""
    output = job_dir / "session_comp.wav"
    rc, _ = await run_command(
        [
            "ffmpeg", "-y", "-i", str(input_wav),
            "-af", "acompressor=threshold=-20dB:ratio=4:attack=5:release=50:makeup=2",
            "-ar", "16000", "-ac", "1",
            str(output),
        ],
        cwd=job_dir,
        on_output=log_cb,
    )
    if rc != 0:
        raise RuntimeError("Compression failed")
    return output


async def step_demucs(
    job: JobState,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> Path:
    """Vocal separation via Demucs."""
    if not check_demucs():
        log_cb("WARNING: demucs not installed, skipping vocal separation")
        return input_wav

    rc, _ = await run_command(
        [
            sys.executable, "-m", "demucs",
            "--two-stems", "vocals",
            "-n", "htdemucs",
            "-o", str(job_dir / "separated"),
            str(input_wav),
        ],
        cwd=job_dir,
        on_output=log_cb,
        timeout=7200,  # 2h max
    )
    if rc != 0:
        log_cb("WARNING: demucs failed, continuing with original audio")
        return input_wav

    # Find vocals output
    stem_name = input_wav.stem
    vocals = job_dir / "separated" / "htdemucs" / stem_name / "vocals.wav"
    if not vocals.exists():
        # Try finding any vocals.wav
        for p in (job_dir / "separated").rglob("vocals.wav"):
            vocals = p
            break
    if vocals.exists():
        log_cb(f"Using vocals from: {vocals}")
        # Resample back to 16kHz mono to match pipeline expectations
        resampled = job_dir / "session_vocals.wav"
        rc2, _ = await run_command(
            [
                "ffmpeg", "-y", "-i", str(vocals),
                "-ar", "16000", "-ac", "1",
                str(resampled),
            ],
            cwd=job_dir,
            on_output=log_cb,
        )
        if rc2 == 0 and resampled.exists():
            log_cb("Resampled vocals to 16kHz mono")
            return resampled
        log_cb("WARNING: resample failed, using demucs output as-is")
        return vocals
    else:
        log_cb("WARNING: vocals.wav not found after demucs, using original")
        return input_wav


async def step_filter(
    job: JobState,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> Path:
    """Apply highpass / lowpass filters."""
    filters = []
    if job.preprocessing.highpass:
        filters.append("highpass=f=100")
    if job.preprocessing.lowpass:
        filters.append("lowpass=f=8000")

    if not filters:
        return input_wav

    output = job_dir / "session_filt.wav"
    af = ",".join(filters)
    rc, _ = await run_command(
        [
            "ffmpeg", "-y", "-i", str(input_wav),
            "-af", af,
            "-ar", "16000", "-ac", "1",
            str(output),
        ],
        cwd=job_dir,
        on_output=log_cb,
    )
    if rc != 0:
        raise RuntimeError("Filter step failed")
    return output


async def step_transcribe_and_align(
    job: JobState,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> dict:
    """WhisperX transcribe + align. Runs in thread pool to avoid blocking event loop."""
    import whisperx
    import torch

    def _do_transcribe():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        log_cb(f"Loading WhisperX model on {device} ({compute_type})...")

        model = whisperx.load_model(
            "large-v3",
            device=device,
            compute_type=compute_type,
            language=job.language,
        )

        log_cb("Transcribing...")
        audio = whisperx.load_audio(str(input_wav))
        result = model.transcribe(audio, batch_size=4, language=job.language)

        log_cb(f"Transcription done: {len(result.get('segments', []))} segments")

        # Align
        log_cb("Aligning timestamps...")
        model_a, metadata = whisperx.load_align_model(
            language_code=job.language, device=device
        )
        result = whisperx.align(
            result["segments"], model_a, metadata, audio, device,
            return_char_alignments=False,
        )
        log_cb(f"Alignment done: {len(result.get('segments', []))} segments")

        # Save intermediate
        with open(job_dir / "whisper_aligned.json", "w", encoding="utf-8") as f:
            segments_ser = []
            for seg in result.get("segments", []):
                segments_ser.append({
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "text": seg.get("text", ""),
                })
            json.dump({"segments": segments_ser}, f, ensure_ascii=False, indent=2)

        # Free GPU memory
        del model, model_a
        if device == "cuda":
            torch.cuda.empty_cache()

        return result

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _do_transcribe)


def _diarize_speaker_args(job: JobState) -> dict:
    """Build speaker count kwargs for pyannote DiarizationPipeline."""
    if getattr(job, 'dynamic_speakers', False):
        # Let pyannote auto-detect within a range
        return {
            "min_speakers": max(1, job.expected_speakers - 2),
            "max_speakers": job.expected_speakers + 2,
        }
    else:
        # Exact speaker count
        return {"num_speakers": job.expected_speakers}


async def step_diarize(
    job: JobState,
    result: dict,
    input_wav: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> dict:
    """Speaker diarization via pyannote (requires HF token). Runs in thread pool."""
    # Try env var first, then huggingface-cli login cache
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from huggingface_hub import get_token
            hf_token = get_token()
        except Exception:
            pass
    if not hf_token:
        log_cb("WARNING: No HuggingFace token found. Skipping diarization.")
        log_cb("  Fix: run 'huggingface-cli login' or set HF_TOKEN env var")
        return result

    from whisperx.diarize import DiarizationPipeline, assign_word_speakers
    import whisperx
    import torch

    def _do_diarize():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log_cb("Loading diarization model...")

        diarize_model = DiarizationPipeline(
            token=hf_token,
            device=device,
        )

        audio = whisperx.load_audio(str(input_wav))
        log_cb("Running diarization...")

        diarize_segments = diarize_model(
            audio,
            **(_diarize_speaker_args(job)),
        )

        diarized_result = assign_word_speakers(diarize_segments, result)
        log_cb("Diarization done.")

        # Free GPU memory
        del diarize_model
        if device == "cuda":
            torch.cuda.empty_cache()

        return diarized_result

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _do_diarize)


async def step_relabel_speakers(
    job: JobState,
    result: dict,
    audio_path: Path,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> dict:
    """
    Re-label speakers using stored speaker profile embeddings.

    Default mode:
      Match each transcript chunk independently and keep only confident
      profile matches. Unclear chunks become UNKNOWN.

    Greedy mode:
      Match each transcript chunk independently and always pick the highest
      scoring profile.

    Raw diarizer labels are only kept in the debug CSV for inspection and
    never leak back into the final transcript when speaker profiles are on.
    """
    import numpy as np
    import speaker_profiles as sp

    profiles = sp.load_all_profiles()
    if not profiles:
        log_cb("Speaker profiles: none found, skipping re-labeling.")
        return result

    log_cb(f"Speaker profiles loaded: {list(profiles.keys())}")

    segments = result.get("segments", [])
    if not segments:
        log_cb("No segments found, skipping re-labeling.")
        return result

    min_score_window = 0.50
    original_labels = {id(seg): seg.get("speaker", "") for seg in segments}

    def seg_duration(seg: dict) -> float:
        return max(0.0, float(seg.get("end", 0)) - float(seg.get("start", 0)))

    def score_window(seg: dict) -> tuple[float, float]:
        start = float(seg.get("start", 0))
        end = float(seg.get("end", 0))
        duration = seg_duration(seg)
        target = max(duration, min_score_window)
        mid = (start + end) / 2.0
        score_start = max(0.0, mid - (target / 2.0))
        score_end = score_start + target
        return score_start, score_end

    def choose_winner(all_scores: dict[str, float]) -> Optional[str]:
        if not all_scores:
            return None
        ranked = sorted(all_scores.items(), key=lambda item: item[1], reverse=True)
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        if job.speaker_greedy_match:
            return best_name
        if best_score < job.speaker_similarity_threshold:
            return None
        if (best_score - second_score) < job.speaker_match_margin:
            return None
        return best_name

    def unknown_label(seg: dict) -> str:
        diarizer_label = original_labels.get(id(seg), "")
        if diarizer_label:
            return f"UNKNOWN_{diarizer_label}"
        return "UNKNOWN"

    eligible = [
        seg for seg in segments
        if seg_duration(seg) > 0.0
    ]

    if not eligible:
        log_cb("No timed segments found to match.")
        return result

    log_cb(f"Scoring {len(eligible)}/{len(segments)} segments using >= {min_score_window:.2f}s windows...")

    inference = sp._get_inference()
    segment_scores: dict[int, dict[str, float]] = {}

    for seg in eligible:
        raw_start, raw_end = float(seg["start"]), float(seg["end"])
        score_start, score_end = score_window(seg)
        try:
            audio = sp._load_waveform_segment(audio_path, score_start, score_end)
            emb = np.array(inference(audio)).flatten()
        except Exception as exc:
            log_cb(f"  WARNING: failed segment [{raw_start:.1f}-{raw_end:.1f}s]: {exc}")
            segment_scores[id(seg)] = {}
            continue
        segment_scores[id(seg)] = {
            name: sp.cosine_similarity(emb, profile_emb)
            for name, profile_emb in profiles.items()
        }

    debug_rows: list[dict] = []
    mode = "greedy per-segment match" if job.speaker_greedy_match else "thresholded per-segment match"
    log_cb(f"Mode: {mode}")

    assigned_count = 0
    unknown_count = 0
    for seg in segments:
        all_scores = segment_scores.get(id(seg), {})
        winner = choose_winner(all_scores)
        final_label = winner or unknown_label(seg)
        seg["speaker"] = final_label
        if winner:
            assigned_count += 1
        else:
            unknown_count += 1

        debug_rows.append({
            "start": seg.get("start", 0),
            "end": seg.get("end", 0),
            "text": seg.get("text", ""),
            "diarizer_label": original_labels[id(seg)],
            "assigned": final_label,
            **{f"score_{n}": round(all_scores.get(n, 0), 4) if all_scores else "" for n in profiles},
        })

    log_cb(
        f"Per-segment match: assigned {assigned_count}/{len(segments)} segments "
        f"to named profiles, {unknown_count} segments left as UNKNOWN_* labels."
    )

    if debug_rows:
        csv_path = job_dir / "speaker_debug.csv"
        profile_names_sorted = sorted(profiles.keys())
        header = ["start", "end", "diarizer_label", "assigned"] + [f"score_{n}" for n in profile_names_sorted] + ["text"]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            import csv as _csv
            writer = _csv.writer(f)
            writer.writerow(header)
            for row in sorted(debug_rows, key=lambda r: r["start"]):
                writer.writerow([
                    f"{row['start']:.2f}",
                    f"{row['end']:.2f}",
                    row["diarizer_label"],
                    row["assigned"],
                ] + [str(row.get(f"score_{n}", "")) for n in profile_names_sorted] + [row["text"]])
        log_cb(f"Speaker debug file written: {csv_path.name}")

    final_speakers: set[str] = set(seg.get("speaker") for seg in segments if seg.get("speaker"))
    for spk in final_speakers:
        if spk not in job.speaker_map:
            job.speaker_map[spk] = spk

    return result

def _format_timestamp(seconds: float) -> str:
    """Format seconds to HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_srt_timestamp(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


async def step_export(
    job: JobState,
    result: dict,
    job_dir: Path,
    log_cb: Callable[[str], None],
) -> list[Segment]:
    """Export results to TXT, JSON, SRT."""
    segments: list[Segment] = []
    for seg in result.get("segments", []):
        segments.append(Segment(
            start=seg.get("start", 0),
            end=seg.get("end", 0),
            text=seg.get("text", "").strip(),
            speaker=seg.get("speaker", None),
        ))
    segments.sort(key=lambda s: s.start)

    # Apply speaker map if exists
    speaker_map = job.speaker_map
    map_path = job_dir / "speaker_map.json"
    if map_path.exists():
        with open(map_path, "r", encoding="utf-8") as f:
            speaker_map = json.load(f)

    def resolve_speaker(s: Optional[str]) -> str:
        if s is None:
            return "UNKNOWN"
        return speaker_map.get(s, s)

    # â”€â”€ JSON export â”€â”€
    json_path = job_dir / "transcript_raw.json"
    json_data = [seg.model_dump() for seg in segments]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"segments": json_data, "speaker_map": speaker_map}, f, ensure_ascii=False, indent=2)
    log_cb(f"Exported: {json_path.name}")

    # â”€â”€ TXT export â”€â”€
    txt_path = job_dir / "transcript.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            ts = _format_timestamp(seg.start)
            spk = resolve_speaker(seg.speaker)
            f.write(f"[{ts}] {spk}: {seg.text}\n")
    log_cb(f"Exported: {txt_path.name}")

    # â”€â”€ SRT export â”€â”€
    srt_path = job_dir / "transcript.srt"
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start_ts = _format_srt_timestamp(seg.start)
            end_ts = _format_srt_timestamp(seg.end)
            spk = resolve_speaker(seg.speaker)
            f.write(f"{i}\n")
            f.write(f"{start_ts} --> {end_ts}\n")
            f.write(f"{spk}: {seg.text}\n\n")
    log_cb(f"Exported: {srt_path.name}")

    # â”€â”€ VTT export â”€â”€
    vtt_path = job_dir / "transcript.vtt"
    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, seg in enumerate(segments, 1):
            start_ts = _format_srt_timestamp(seg.start).replace(",", ".")
            end_ts = _format_srt_timestamp(seg.end).replace(",", ".")
            spk = resolve_speaker(seg.speaker)
            f.write(f"{i}\n")
            f.write(f"{start_ts} --> {end_ts}\n")
            f.write(f"{spk}: {seg.text}\n\n")
    log_cb(f"Exported: {vtt_path.name}")

    return segments


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Main pipeline orchestrator
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Weights proportional to actual benchmark times (1h45m file on RTX 5080):
# extract=3s, normalize=82s, compress=4s, demucs=85s, filter=1s,
# transcribe+align=155s, diarize=72s, export=<1s  â†’ total ~402s
STEP_WEIGHTS = {
    PipelineStep.EXTRACT_AUDIO: 1,
    PipelineStep.NORMALIZE: 20,
    PipelineStep.COMPRESS: 1,
    PipelineStep.DEMUCS: 21,
    PipelineStep.FILTER: 1,
    PipelineStep.TRANSCRIBE: 38,
    PipelineStep.ALIGN: 0,
    PipelineStep.DIARIZE: 18,
    PipelineStep.RELABEL_SPEAKERS: 5,
    PipelineStep.EXPORT: 0,
}

# Processing rate: seconds of processing per second of audio (benchmark)
_BENCHMARK_RATE = 0.064  # 402s processing for 6301s audio


async def run_pipeline(
    job: JobState,
    input_path: Path,
    event_callback: Optional[Callable[[WSEvent], None]] = None,
):
    """
    Execute the full processing pipeline for a job.
    Updates job state in-place and sends WS events via callback.
    """
    job_dir = get_job_dir(job.job_id)
    jlog = _setup_job_logger(job.job_id, job_dir)

    import time as _time
    pipeline_start = _time.monotonic()
    audio_duration_s: float = 0.0  # filled after extract step
    estimated_total_s: float = 0.0

    def send_event(evt: WSEvent):
        if event_callback:
            event_callback(evt)

    def log_cb(msg: str):
        job.log.append(msg)
        jlog.info(msg)
        send_event(WSEvent(event="log", message=msg))

    def _calc_eta() -> Optional[float]:
        """Estimate seconds remaining based on elapsed time and progress."""
        if job.progress <= 0:
            return estimated_total_s if estimated_total_s > 0 else None
        elapsed = _time.monotonic() - pipeline_start
        frac = job.progress / 100.0
        if frac >= 1.0:
            return 0
        total_est = elapsed / frac
        return max(0, total_est - elapsed)

    def set_step(step: PipelineStep, progress: float,
                 target_progress: Optional[float] = None,
                 step_eta: Optional[float] = None):
        job.current_step = step
        job.progress = round(progress, 1)
        eta = _calc_eta()
        jlog.info("Step: %s  |  Progress: %.1f%%  |  ETA: %s",
                  step.value, job.progress,
                  f"{eta:.0f}s" if eta is not None else "?")
        send_event(WSEvent(
            event="step", step=step.value, progress=job.progress,
            target_progress=round(target_progress, 1) if target_progress else None,
            step_eta=round(step_eta, 1) if step_eta else None,
            eta=round(eta, 1) if eta is not None else None,
        ))

    def check_cancel():
        """Check if cancellation was requested and raise if so."""
        if is_cancelled(job.job_id):
            raise CancelledError("Job cancelled by user")

    progress_acc = 0.0

    try:
        jlog.info("=" * 60)
        jlog.info("Pipeline started for job %s", job.job_id)
        jlog.info("Input: %s", input_path)
        jlog.info("Options: diarization=%s, language=%s",
                  job.diarization, job.language)
        jlog.info("Preprocessing: %s", job.preprocessing.model_dump() if job.preprocessing else "default")
        jlog.info("=" * 60)

        job.status = JobStatus.RUNNING
        send_event(WSEvent(event="step", step="running", progress=0))

        # â”€â”€ Step 1: Extract Audio â”€â”€
        check_cancel()
        set_step(PipelineStep.EXTRACT_AUDIO, progress_acc)
        log_cb("Extracting audio from video...")
        current_wav = await step_extract_audio(job, input_path, job_dir, log_cb)
        progress_acc += STEP_WEIGHTS[PipelineStep.EXTRACT_AUDIO]

        # Get audio duration for time estimation
        try:
            import subprocess
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", str(current_wav)],
                capture_output=True, text=True, timeout=10,
            )
            audio_duration_s = float(probe.stdout.strip())
            estimated_total_s = audio_duration_s * _BENCHMARK_RATE
            log_cb(f"Audio duration: {audio_duration_s:.0f}s - estimated processing: {estimated_total_s:.0f}s")
        except Exception:
            pass

        set_step(PipelineStep.EXTRACT_AUDIO, progress_acc)

        # â”€â”€ Step 2: Normalize â”€â”€
        check_cancel()
        if job.preprocessing.normalize:
            target = progress_acc + STEP_WEIGHTS[PipelineStep.NORMALIZE]
            eta_s = audio_duration_s * 0.013 if audio_duration_s else None  # ~13ms per sec audio
            set_step(PipelineStep.NORMALIZE, progress_acc, target, eta_s)
            log_cb("Normalizing audio (loudnorm)...")
            current_wav = await step_normalize(job, current_wav, job_dir, log_cb)
            progress_acc += STEP_WEIGHTS[PipelineStep.NORMALIZE]
        else:
            log_cb("Skipping normalization.")
            progress_acc += STEP_WEIGHTS[PipelineStep.NORMALIZE]

        # â”€â”€ Step 3: Compress â”€â”€
        check_cancel()
        if job.preprocessing.compressor:
            target = progress_acc + STEP_WEIGHTS[PipelineStep.COMPRESS]
            set_step(PipelineStep.COMPRESS, progress_acc, target, 5.0)
            log_cb("Applying dynamic range compression...")
            current_wav = await step_compress(job, current_wav, job_dir, log_cb)
            progress_acc += STEP_WEIGHTS[PipelineStep.COMPRESS]
        else:
            log_cb("Skipping compression.")
            progress_acc += STEP_WEIGHTS[PipelineStep.COMPRESS]

        # â”€â”€ Step 4: Demucs â”€â”€
        check_cancel()
        if job.preprocessing.demucs:
            target = progress_acc + STEP_WEIGHTS[PipelineStep.DEMUCS]
            eta_s = audio_duration_s * 0.0135 if audio_duration_s else None
            set_step(PipelineStep.DEMUCS, progress_acc, target, eta_s)
            log_cb("Running Demucs vocal separation...")
            current_wav = await step_demucs(job, current_wav, job_dir, log_cb)
            progress_acc += STEP_WEIGHTS[PipelineStep.DEMUCS]
        else:
            log_cb("Skipping Demucs.")
            progress_acc += STEP_WEIGHTS[PipelineStep.DEMUCS]

        # Save pre-filter audio for diarization (demucs vocals without highpass/lowpass)
        diarize_wav = current_wav

        # â”€â”€ Step 5: Filter â”€â”€
        check_cancel()
        if job.preprocessing.highpass or job.preprocessing.lowpass:
            set_step(PipelineStep.FILTER, progress_acc, progress_acc + 1, 2.0)
            log_cb("Applying audio filters...")
            current_wav = await step_filter(job, current_wav, job_dir, log_cb)
        progress_acc += STEP_WEIGHTS[PipelineStep.FILTER]

        # â”€â”€ Step 6+7: Transcribe + Align â”€â”€
        check_cancel()
        target = progress_acc + STEP_WEIGHTS[PipelineStep.TRANSCRIBE] + STEP_WEIGHTS[PipelineStep.ALIGN]
        eta_s = audio_duration_s * 0.025 if audio_duration_s else None  # ~25ms per sec audio
        set_step(PipelineStep.TRANSCRIBE, progress_acc, target, eta_s)
        log_cb("Starting WhisperX transcription + alignment...")
        result = await step_transcribe_and_align(job, current_wav, job_dir, log_cb)
        progress_acc += STEP_WEIGHTS[PipelineStep.TRANSCRIBE] + STEP_WEIGHTS[PipelineStep.ALIGN]

        # â”€â”€ Step 8: Diarize â”€â”€
        check_cancel()
        if job.diarization:
            target = progress_acc + STEP_WEIGHTS[PipelineStep.DIARIZE]
            eta_s = audio_duration_s * 0.0114 if audio_duration_s else None
            set_step(PipelineStep.DIARIZE, progress_acc, target, eta_s)
            log_cb("Running speaker diarization...")
            # Use pre-filter audio: demucs vocals (music removed) but before highpass/lowpass
            # which would strip frequencies pyannote needs for speaker embeddings
            log_cb(f"Diarization audio: {diarize_wav.name}")
            result = await step_diarize(job, result, diarize_wav, job_dir, log_cb)
            progress_acc += STEP_WEIGHTS[PipelineStep.DIARIZE]
        else:
            log_cb("Skipping diarization.")
            progress_acc += STEP_WEIGHTS[PipelineStep.DIARIZE]

        # â”€â”€ Step 9: Speaker re-labeling (optional) â”€â”€
        check_cancel()
        if job.diarization and job.use_speaker_profiles:
            target = progress_acc + STEP_WEIGHTS[PipelineStep.RELABEL_SPEAKERS]
            set_step(PipelineStep.RELABEL_SPEAKERS, progress_acc, target, 30.0)
            log_cb("Re-labeling speakers using stored profiles...")
            result = await step_relabel_speakers(job, result, diarize_wav, job_dir, log_cb)
            progress_acc += STEP_WEIGHTS[PipelineStep.RELABEL_SPEAKERS]
        else:
            progress_acc += STEP_WEIGHTS[PipelineStep.RELABEL_SPEAKERS]

        # â”€â”€ Step 10: Export â”€â”€
        check_cancel()
        set_step(PipelineStep.EXPORT, progress_acc)
        log_cb("Exporting results...")
        segments = await step_export(job, result, job_dir, log_cb)
        progress_acc = 100.0

        # Update job state
        job.segments = segments
        job.output_files = {
            "json": "transcript_raw.json",
            "txt": "transcript.txt",
            "srt": "transcript.srt",
            "vtt": "transcript.vtt",
        }
        if job.use_speaker_profiles and (job_dir / "speaker_debug.csv").exists():
            job.output_files["speaker_debug"] = "speaker_debug.csv"
        job.status = JobStatus.DONE
        job.current_step = PipelineStep.DONE
        job.progress = 100.0

        log_cb("Pipeline complete!")
        send_event(WSEvent(event="done", progress=100.0))
        jlog.info("Pipeline finished successfully in job %s", job.job_id)

        # Save job state
        with open(job_dir / "job_state.json", "w", encoding="utf-8") as f:
            json.dump(job.model_dump(), f, ensure_ascii=False, indent=2)

    except CancelledError:
        jlog.info("Pipeline CANCELLED by user for job %s", job.job_id)
        job.status = JobStatus.CANCELLED
        job.current_step = PipelineStep.CANCELLED
        job.error = "Cancelled by user"
        log_cb("Job cancelled by user.")
        send_event(WSEvent(event="cancelled", message="Job cancelled by user"))

        with open(job_dir / "job_state.json", "w", encoding="utf-8") as f:
            json.dump(job.model_dump(), f, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.exception("Pipeline error for job %s", job.job_id)
        jlog.error("Pipeline FAILED for job %s", job.job_id)
        jlog.error("Exception: %s", e)
        jlog.error("Traceback:\n%s", traceback.format_exc())
        job.status = JobStatus.ERROR
        job.current_step = PipelineStep.ERROR
        job.error = str(e)
        log_cb(f"ERROR: {e}")
        send_event(WSEvent(event="error", message=str(e)))

        # Save state even on error
        with open(job_dir / "job_state.json", "w", encoding="utf-8") as f:
            json.dump(job.model_dump(), f, ensure_ascii=False, indent=2)
    finally:
        # Clean up cancel flag and job logger
        _cancel_requests.discard(job.job_id)
        for h in jlog.handlers:
            h.close()
        jlog.handlers.clear()
