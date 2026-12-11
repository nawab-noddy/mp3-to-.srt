"""Pydantic data models for transcription, transliteration, and SRT output."""

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """Word-level timing returned by Whisper when available."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class TranscriptSegment(BaseModel):
    """A single timestamped speech segment."""

    id: int = Field(ge=0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    """Normalized output from the speech-to-text API."""

    language: str | None = None
    duration: float | None = None
    segments: list[TranscriptSegment]
    words: list[WordTimestamp] = Field(default_factory=list)


class SubtitleCue(BaseModel):
    """A single formatted SRT cue."""

    index: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str


class GenerateSrtResponse(BaseModel):
    """JSON response returned when JSON output is requested."""

    filename: str
    cue_count: int
    duration_sec: float = 0.0
    srt_content: str
    cues: list[SubtitleCue]
    ae_jsx: str = ""


class ParsedSrtBlock(BaseModel):
    """A single parsed block from an uploaded .srt file."""

    index: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    start_ts: str
    end_ts: str
    text: str


class VisualBeat(BaseModel):
    """One or more adjacent .srt blocks grouped into a visual scene/beat."""

    beat_id: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    start_ts: str
    end_ts: str
    duration_sec: float = Field(gt=0.0)
    spoken_text: str


class VisualSuggestion(BaseModel):
    """Time-aligned visual direction, AE notes, and Gemini scene prompt for a beat."""

    beat_id: int = Field(ge=1)
    start_ts: str
    end_ts: str
    duration_sec: float = Field(gt=0.0)
    spoken_text: str
    primary_visual: str
    ae_execution: str
    on_screen_graphic: str
    pacing_note: str
    sfx_cue: str = ""
    gemini_scene_prompt: str


class VisualPlanResponse(BaseModel):
    """Response payload for the SRT -> After Effects visual suggestions endpoint."""

    filename: str
    beat_count: int
    total_duration_sec: float = 0.0
    style_guide: str = ""
    suggestions: list[VisualSuggestion]
    markdown: str
    csv: str
    ae_jsx: str = ""
