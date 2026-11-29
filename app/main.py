"""FastAPI application for MP3 -> Roman Hindi SRT subtitle generation."""

from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app.config import Settings, get_settings
from app.models import GenerateSrtResponse
from app.srt import build_subtitle_cues, render_srt
from app.transcription import TranscriptionError, transcribe_audio
from app.transliteration import TransliterationError, transliterate_segments

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="Hinglish MP3 to Roman Hindi SRT",
    description="Generate time-synced WhatsApp-style Roman Hindi .srt subtitles from .mp3 voiceovers.",
    version="1.0.0",
)


def _is_valid_mp3_bytes(data: bytes) -> bool:
    """Check for ID3v2 header or MPEG audio frame sync bytes."""
    if len(data) < 4:
        return False
    if data[:3] == b"ID3":
        return True
    # Check first few bytes for MPEG frame sync (11 set bits: 0xFF followed by 0xE0+)
    for offset in range(min(len(data) - 1, 64)):
        if data[offset] == 0xFF and (data[offset + 1] & 0xE0) == 0xE0:
            return True
    return False


def _validate_mp3_upload(file: UploadFile, audio_bytes: bytes, max_mb: int) -> str:
    filename = (file.filename or "audio.mp3").strip()
    if not filename.lower().endswith(".mp3"):
        raise HTTPException(
            status_code=400,
            detail="Only .mp3 audio files are supported.",
        )

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded .mp3 file is empty.",
        )

    max_bytes = max_mb * 1024 * 1024
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {max_mb} MB upload limit.",
        )

    if not _is_valid_mp3_bytes(audio_bytes):
        raise HTTPException(
            status_code=400,
            detail="Invalid MP3 file content. Please upload a valid .mp3 audio file.",
        )

    return filename


@app.get("/")
async def index() -> FileResponse:
    """Serve the lightweight web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "stt_provider": settings.stt_provider,
        "llm_provider": settings.llm_provider,
    }


@app.post("/api/generate-srt", response_model=None)
async def generate_srt_endpoint(
    file: UploadFile = File(...),
    context_hint: str | None = Form(default=None),
    max_chars: int = Form(default=42, ge=15, le=120),
    max_words: int = Form(default=7, ge=2, le=20),
    output_format: Literal["srt", "json"] = Form(default="srt"),
    settings: Settings = Depends(get_settings),
) -> Response | GenerateSrtResponse:
    """Transcribe an uploaded .mp3 and return a Roman Hindi .srt file (or JSON preview)."""
    audio_bytes = await file.read()
    filename = _validate_mp3_upload(file, audio_bytes, settings.max_upload_mb)

    try:
        transcript = await transcribe_audio(
            audio_bytes=audio_bytes,
            filename=filename,
            settings=settings,
            context_hint=context_hint,
        )
        roman_segments = await transliterate_segments(
            segments=transcript.segments,
            settings=settings,
        )
    except (TranscriptionError, TransliterationError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    cues = build_subtitle_cues(
        segments=roman_segments,
        max_chars=max_chars,
        max_words=max_words,
    )
    srt_content = render_srt(cues)

    if output_format == "json":
        return GenerateSrtResponse(
            filename=f"{Path(filename).stem}.srt",
            cue_count=len(cues),
            srt_content=srt_content,
            cues=cues,
        )

    download_name = f"{Path(filename).stem}.srt"
    return Response(
        content=srt_content,
        media_type="application/x-subrip; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )
