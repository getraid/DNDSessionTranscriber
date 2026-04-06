"""Pydantic models for job state, API requests/responses."""
from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PipelineStep(str, enum.Enum):
    QUEUED = "queued"
    EXTRACT_AUDIO = "extract_audio"
    NORMALIZE = "normalize"
    COMPRESS = "compress"
    DEMUCS = "demucs"
    FILTER = "filter"
    TRANSCRIBE = "transcribe"
    ALIGN = "align"
    DIARIZE = "diarize"
    RELABEL_SPEAKERS = "relabel_speakers"
    EXPORT = "export"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


class PreprocessingOptions(BaseModel):
    normalize: bool = True
    compressor: bool = True
    demucs: bool = True
    highpass: bool = False
    lowpass: bool = False


class JobCreateRequest(BaseModel):
    language: str = "de"
    diarization: bool = True
    expected_speakers: int = 6
    dynamic_speakers: bool = False
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)
    use_speaker_profiles: bool = False


class Segment(BaseModel):
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


class JobState(BaseModel):
    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: JobStatus = JobStatus.QUEUED
    current_step: PipelineStep = PipelineStep.QUEUED
    progress: float = 0.0  # 0-100
    filename: Optional[str] = None
    language: str = "de"
    diarization: bool = True
    expected_speakers: int = 6
    dynamic_speakers: bool = False
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)
    segments: list[Segment] = Field(default_factory=list)
    speaker_map: dict[str, str] = Field(default_factory=dict)
    use_speaker_profiles: bool = False
    speaker_similarity_threshold: float = 0.75
    speaker_match_margin: float = 0.05
    speaker_greedy_match: bool = False
    error: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    log: list[str] = Field(default_factory=list)

    # Output file paths (relative to job dir)
    output_files: dict[str, str] = Field(default_factory=dict)


class SpeakerRenameRequest(BaseModel):
    speaker_map: dict[str, str]


class WSEvent(BaseModel):
    """WebSocket event sent to frontend."""
    event: str  # step, progress, log, done, error
    step: Optional[str] = None
    progress: Optional[float] = None
    message: Optional[str] = None
    # For smooth progress interpolation:
    target_progress: Optional[float] = None  # progress at end of current step
    step_eta: Optional[float] = None  # estimated seconds for current step
    eta: Optional[float] = None  # estimated seconds remaining for whole pipeline
    data: Optional[dict] = None
