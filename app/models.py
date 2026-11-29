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
    srt_content: str
    cues: list[SubtitleCue]
