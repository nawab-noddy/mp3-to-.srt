"""FastAPI application for MP3 -> Roman Hindi SRT & After Effects Visual Plan."""

import re
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.ae_script import generate_ae_captions_jsx, generate_ae_markers_jsx
from app.config import Settings, get_settings
from app.models import GenerateSrtResponse, SubtitleCue, VisualPlanResponse
from app.srt import build_subtitle_cues, render_srt, resolve_caption_limits
from app.srt_parser import SrtParseError, group_blocks_into_beats, parse_srt_content
from app.transcription import TranscriptionError, transcribe_audio
from app.transliteration import TransliterationError, transliterate_segments
from app.visual_director import (
    VisualDirectionError,
    _default_style_guide,
    generate_visual_suggestions,
    render_visual_plan_csv,
    render_visual_plan_markdown,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="Hinglish Voiceover Studio",
    description=(
        "Generate time-synced WhatsApp-style Roman Hindi .srt subtitles, "
        "After Effects ExtendScript files, and Gemini-ready visual edit sheets."
    ),
    version="2.0.0",
)


class SrtToJsxRequest(BaseModel):
    """Payload to convert edited .srt text into an After Effects .jsx caption script."""

    srt_content: str
    filename: str = "subtitles.srt"


def _safe_stem(filename: str, fallback: str = "subtitles") -> str:
    stem = Path(filename).stem.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return cleaned or fallback


def _is_key_set(key: str) -> bool:
    return bool(key) and not key.startswith("your_")


def _is_valid_mp3_bytes(data: bytes) -> bool:
    """Check for ID3v2 header or MPEG audio frame sync bytes."""
    if len(data) < 4:
        return False
    if data[:3] == b"ID3":
        return True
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


def _validate_srt_upload(file: UploadFile, raw_bytes: bytes, max_mb: int) -> tuple[str, str]:
    filename = (file.filename or "subtitles.srt").strip()
    if not filename.lower().endswith(".srt"):
        raise HTTPException(
            status_code=400,
            detail="Only .srt subtitle files are supported.",
        )

    if not raw_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded .srt file is empty.",
        )

    if len(raw_bytes) > max_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {max_mb} MB upload limit.",
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded .srt file must be valid UTF-8 text.",
        ) from exc

    return filename, text


@app.get("/")
async def index() -> FileResponse:
    """Serve the lightweight web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    """Health check endpoint with provider & key readiness metadata."""
    stt_key, _, stt_model = settings.get_stt_credentials()
    llm_key, _, llm_model = settings.get_llm_credentials()
    return {
        "status": "ok",
        "stt_provider": settings.stt_provider,
        "stt_model": stt_model,
        "stt_key_configured": _is_key_set(stt_key),
        "llm_provider": settings.llm_provider,
        "llm_model": llm_model,
        "llm_key_configured": _is_key_set(llm_key),
    }


@app.post("/api/generate-srt", response_model=None)
async def generate_srt_endpoint(
    file: UploadFile = File(...),
    context_hint: str | None = Form(default=None),
    preset: Literal["custom", "reels", "youtube"] = Form(default="custom"),
    max_chars: int = Form(default=42, ge=15, le=120),
    max_words: int = Form(default=7, ge=2, le=20),
    output_format: Literal["srt", "json", "jsx"] = Form(default="srt"),
    settings: Settings = Depends(get_settings),
) -> Response | GenerateSrtResponse:
    """Transcribe an uploaded .mp3 and return a Roman Hindi .srt, JSON preview, or AE .jsx script."""
    audio_bytes = await file.read()
    filename = _validate_mp3_upload(file, audio_bytes, settings.max_upload_mb)
    resolved_chars, resolved_words = resolve_caption_limits(preset, max_chars, max_words)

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
            context_hint=context_hint,
        )
    except (TranscriptionError, TransliterationError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    cues = build_subtitle_cues(
        segments=roman_segments,
        max_chars=resolved_chars,
        max_words=resolved_words,
    )
    srt_content = render_srt(cues)
    stem = _safe_stem(filename)
    ae_jsx = generate_ae_captions_jsx(cues, comp_name=f"{stem}_Captions")
    duration_sec = round(cues[-1].end, 3) if cues else 0.0

    if output_format == "json":
        return GenerateSrtResponse(
            filename=f"{stem}.srt",
            cue_count=len(cues),
            duration_sec=duration_sec,
            srt_content=srt_content,
            cues=cues,
            ae_jsx=ae_jsx,
        )

    if output_format == "jsx":
        return Response(
            content=ae_jsx,
            media_type="application/javascript; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_captions.jsx"'},
        )

    return Response(
        content=srt_content,
        media_type="application/x-subrip; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}.srt"'},
    )


@app.post("/api/srt-to-ae-jsx")
async def srt_to_ae_jsx_endpoint(payload: SrtToJsxRequest) -> Response:
    """Convert raw .srt text directly into an Adobe After Effects ExtendScript (.jsx) file."""
    try:
        blocks = parse_srt_content(payload.srt_content)
    except SrtParseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    cues = [
        SubtitleCue(index=b.index, start=b.start, end=b.end, text=b.text)
        for b in blocks
    ]
    stem = _safe_stem(payload.filename)
    jsx_content = generate_ae_captions_jsx(cues, comp_name=f"{stem}_Captions")
    return Response(
        content=jsx_content,
        media_type="application/javascript; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_captions.jsx"'},
    )


@app.post("/api/visual-suggestions", response_model=None)
async def visual_suggestions_endpoint(
    file: UploadFile = File(...),
    group_beats: bool = Form(default=True),
    min_beat_sec: float = Form(default=3.0, ge=1.0, le=10.0),
    max_beat_sec: float = Form(default=8.0, ge=2.0, le=20.0),
    video_style: str | None = Form(default=None),
    aspect_ratio: Literal["9:16", "16:9"] = Form(default="9:16"),
    output_format: Literal["json", "md", "csv", "jsx"] = Form(default="json"),
    settings: Settings = Depends(get_settings),
) -> Response | VisualPlanResponse:
    """Parse an uploaded .srt and generate After Effects visual suggestions."""
    raw_bytes = await file.read()
    filename, srt_text = _validate_srt_upload(file, raw_bytes, settings.max_upload_mb)

    if max_beat_sec < min_beat_sec:
        raise HTTPException(
            status_code=400,
            detail="max_beat_sec must be greater than or equal to min_beat_sec.",
        )

    try:
        blocks = parse_srt_content(srt_text)
        beats = group_blocks_into_beats(
            blocks=blocks,
            min_beat_sec=min_beat_sec,
            max_beat_sec=max_beat_sec,
            group_beats=group_beats,
        )
        suggestions = await generate_visual_suggestions(
            beats=beats,
            settings=settings,
            video_style=video_style,
            aspect_ratio=aspect_ratio,
        )
    except (SrtParseError, VisualDirectionError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    style_guide = getattr(suggestions, "style_guide", "") or _default_style_guide(
        video_style, aspect_ratio
    )
    total_duration_sec = round(sum(s.duration_sec for s in suggestions), 3)
    stem = _safe_stem(filename)

    markdown = render_visual_plan_markdown(
        filename, suggestions, aspect_ratio=aspect_ratio, style_guide=style_guide
    )
    csv_text = render_visual_plan_csv(suggestions)
    ae_jsx = generate_ae_markers_jsx(
        suggestions, style_guide=style_guide, comp_name=f"{stem}_Edit"
    )

    if output_format == "md":
        return Response(
            content=markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_visual_plan.md"'},
        )

    if output_format == "csv":
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_visual_plan.csv"'},
        )

    if output_format == "jsx":
        return Response(
            content=ae_jsx,
            media_type="application/javascript; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_markers.jsx"'},
        )

    return VisualPlanResponse(
        filename=filename,
        beat_count=len(suggestions),
        total_duration_sec=total_duration_sec,
        style_guide=style_guide,
        suggestions=suggestions,
        markdown=markdown,
        csv=csv_text,
        ae_jsx=ae_jsx,
    )
