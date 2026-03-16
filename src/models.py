"""Pydantic models for video analysis and tool I/O."""

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex[:12]


class Scene(BaseModel):
    index: int
    start_sec: float
    end_sec: float
    dominant_colors: list[str] = Field(default_factory=list)
    avg_brightness: float = 128.0
    avg_motion: float = 0.0
    objects: list[str] = Field(default_factory=list)
    has_speech: bool = False
    has_music: bool = False
    ocr_text: list[str] = Field(default_factory=list)


class ObjectSpan(BaseModel):
    label: str
    first_seen: float
    last_seen: float
    frame_count: int = 1
    peak_confidence: float = 0.0


class AudioSegment(BaseModel):
    type: str  # "speech" | "silence" | "music/noise"
    start_sec: float
    end_sec: float


class FrameDetection(BaseModel):
    timestamp: float
    labels: list[str] = Field(default_factory=list)
    confidences: list[float] = Field(default_factory=list)


class VideoAnalysis(BaseModel):
    video_id: str
    filename: str
    duration_sec: float = 0.0
    resolution: str = ""
    fps: float = 0.0
    scenes: list[Scene] = Field(default_factory=list)
    object_timeline: list[ObjectSpan] = Field(default_factory=list)
    frame_detections: list[FrameDetection] = Field(default_factory=list)
    audio_segments: list[AudioSegment] = Field(default_factory=list)
    vtt_transcript: str = ""
    context_document: str = ""


class Video(BaseModel):
    video_id: str = Field(default_factory=_new_id)
    filename: str = ""
    status: str = "uploading"  # uploading | processing | ready | error
    thread_id: str = ""
    analysis: VideoAnalysis | None = None
    created_at: str = Field(default_factory=_utcnow)
    error_message: str | None = None


class ToolResult(BaseModel):
    success: bool = True
    message: str = ""
    data: dict = Field(default_factory=dict)
