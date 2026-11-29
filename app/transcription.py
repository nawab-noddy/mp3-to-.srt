"""Speech-to-text transcription using Groq or OpenAI Whisper APIs."""

from typing import Any

from openai import APIConnectionError, APIError, AuthenticationError, AsyncOpenAI, RateLimitError

from app.config import Settings
from app.models import TranscriptSegment, TranscriptionResult, WordTimestamp

DEFAULT_HINGLISH_PROMPT = (
    "Hinglish voiceover for YouTube and Instagram Reels. "
    "Common words: video, reel, audio, edit, channel, update, subscribe, comment, "
    "hai, hain, nahi, kya, mein, tum, hum, karna, achha, bilkul."
)


class TranscriptionError(Exception):
    """Raised when audio transcription fails or returns unusable output."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_words(raw_words: list[Any] | None) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    if not raw_words:
        return words
    for item in raw_words:
        text = str(_extract_attr(item, "word", "")).strip()
        if not text:
            continue
        start = max(0.0, float(_extract_attr(item, "start", 0.0)))
        end = max(start, float(_extract_attr(item, "end", start)))
        words.append(WordTimestamp(word=text, start=start, end=end))
    return words


def _attach_words_to_segments(
    segments: list[TranscriptSegment],
    words: list[WordTimestamp],
) -> None:
    """Assign top-level word timestamps to their enclosing segment."""
    if not words or not segments:
        return

    word_idx = 0
    total_words = len(words)
    for seg in segments:
        seg_words: list[WordTimestamp] = []
        while word_idx < total_words:
            w = words[word_idx]
            midpoint = (w.start + w.end) / 2.0
            if midpoint < seg.start - 0.05:
                word_idx += 1
                continue
            if midpoint <= seg.end + 0.05:
                seg_words.append(w)
                word_idx += 1
            else:
                break
        if seg_words:
            seg.words = seg_words


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    settings: Settings,
    context_hint: str | None = None,
    client: AsyncOpenAI | None = None,
) -> TranscriptionResult:
    """Send an MP3 buffer to the configured Whisper API and return timestamped segments."""
    api_key, base_url, model = settings.get_stt_credentials()
    if not api_key or api_key.startswith("your_"):
        raise TranscriptionError(
            f"Missing API key for STT provider '{settings.stt_provider}'. "
            "Set the key in your .env file.",
            status_code=500,
        )

    own_client = client is None
    if client is None:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0)

    prompt = (context_hint or "").strip() or DEFAULT_HINGLISH_PROMPT

    try:
        response = await client.audio.transcriptions.create(
            file=(filename, audio_bytes, "audio/mpeg"),
            model=model,
            response_format="verbose_json",
            timestamp_granularities=["segment", "word"],
            prompt=prompt,
        )
    except AuthenticationError as exc:
        raise TranscriptionError(
            f"Authentication failed for STT provider '{settings.stt_provider}'.",
            status_code=401,
        ) from exc
    except RateLimitError as exc:
        raise TranscriptionError(
            f"Rate limit exceeded on STT provider '{settings.stt_provider}'. Please retry shortly.",
            status_code=429,
        ) from exc
    except APIConnectionError as exc:
        raise TranscriptionError(
            f"Could not connect to STT provider '{settings.stt_provider}'.",
            status_code=502,
        ) from exc
    except APIError as exc:
        raise TranscriptionError(
            f"STT API error ({settings.stt_provider}): {exc.message}",
            status_code=502,
        ) from exc
    finally:
        if own_client:
            await client.close()

    raw_segments = _extract_attr(response, "segments") or []
    raw_words = _extract_attr(response, "words") or []
    words = _parse_words(raw_words)

    segments: list[TranscriptSegment] = []
    for idx, raw_seg in enumerate(raw_segments):
        text = str(_extract_attr(raw_seg, "text", "")).strip()
        if not text:
            continue
        seg_id = int(_extract_attr(raw_seg, "id", idx))
        start = max(0.0, float(_extract_attr(raw_seg, "start", 0.0)))
        end = max(start, float(_extract_attr(raw_seg, "end", start)))
        seg_words = _parse_words(_extract_attr(raw_seg, "words"))
        segments.append(
            TranscriptSegment(
                id=seg_id,
                start=start,
                end=end,
                text=text,
                words=seg_words,
            )
        )

    if not segments:
        fallback_text = str(_extract_attr(response, "text", "")).strip()
        if not fallback_text:
            raise TranscriptionError(
                "No speech was detected in the uploaded MP3 file.",
                status_code=422,
            )
        duration = float(_extract_attr(response, "duration", 0.0) or 0.0)
        segments.append(
            TranscriptSegment(
                id=0,
                start=0.0,
                end=max(0.5, duration),
                text=fallback_text,
                words=words,
            )
        )
    elif words and all(not s.words for s in segments):
        _attach_words_to_segments(segments, words)

    return TranscriptionResult(
        language=_extract_attr(response, "language"),
        duration=_extract_attr(response, "duration"),
        segments=segments,
        words=words,
    )
