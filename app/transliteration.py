"""LLM-based conversion from raw Whisper transcript to WhatsApp-style Roman Hindi."""

import asyncio

from openai import AsyncOpenAI

from app.config import Settings
from app.llm_client import UpstreamLLMError, chat_completion_json
from app.models import TranscriptSegment

TRANSLITERATION_SYSTEM_PROMPT = """You are a Hinglish subtitle editor for Indian YouTube and Instagram Reels creators.
Convert each input segment's text into natural, everyday WhatsApp-style Roman Hindi (Hinglish).

Strict rules:
1. Keep natural Hinglish spellings: hai, hain, nahi, kya, mein, tum, hum, karna, achha, bilkul, yaar, matlab, lekin, kyunki, bahut, sahi.
2. Keep common English words in standard English spelling: video, reel, audio, edit, channel, update, subscribe, comment, link, description, phone, app.
3. If context_hint / glossary terms are provided, preserve those exact spellings and capitalization.
4. Do NOT translate Hindi sentences into English. Keep the exact spoken Hinglish phrasing and word order.
5. Preserve segment IDs 1:1 with the input. Do not merge, split, skip, or reorder segments.
6. Keep punctuation clean and minimal for on-screen captions (avoid trailing periods unless needed; keep question marks and exclamation marks).
7. Return ONLY valid JSON with this exact schema:
{
  "segments": [
    {"id": 0, "text": "converted Roman Hindi text"}
  ]
}"""

BATCH_SIZE = 25
MAX_CONCURRENCY = 3


class TransliterationError(Exception):
    """Raised when Roman Hindi conversion fails or breaks 1:1 segment alignment."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _parse_llm_segments(
    payload: dict, expected_ids: list[int]
) -> tuple[dict[int, str], list[int]]:
    raw_list = payload.get("segments")
    if not isinstance(raw_list, list):
        raise TransliterationError("LLM JSON response is missing the 'segments' list.")

    mapped: dict[int, str] = {}
    for item in raw_list:
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            continue
        seg_id = int(item["id"])
        mapped[seg_id] = str(item["text"]).strip()

    missing = [seg_id for seg_id in expected_ids if seg_id not in mapped]
    return mapped, missing


async def _call_llm_for_segments(
    batch: list[TranscriptSegment],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    context_hint: str | None,
) -> tuple[dict[int, str], list[int]]:
    user_payload: dict[str, object] = {
        "segments": [
            {
                "id": seg.id,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text,
            }
            for seg in batch
        ]
    }
    if context_hint and context_hint.strip():
        user_payload["context_hint"] = context_hint.strip()

    try:
        payload = await chat_completion_json(
            client=client,
            model=model,
            provider_name=provider_name,
            system_prompt=TRANSLITERATION_SYSTEM_PROMPT,
            user_payload=user_payload,
            temperature=0.2,
            context="Roman Hindi conversion",
        )
    except UpstreamLLMError as exc:
        raise TransliterationError(str(exc), status_code=exc.status_code) from exc

    return _parse_llm_segments(payload, [seg.id for seg in batch])


async def _transliterate_batch(
    batch: list[TranscriptSegment],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    context_hint: str | None,
) -> dict[int, str]:
    mapped, missing = await _call_llm_for_segments(
        batch=batch,
        client=client,
        model=model,
        provider_name=provider_name,
        context_hint=context_hint,
    )

    if missing:
        missing_batch = [seg for seg in batch if seg.id in missing]
        retry_mapped, still_missing = await _call_llm_for_segments(
            batch=missing_batch,
            client=client,
            model=model,
            provider_name=provider_name,
            context_hint=context_hint,
        )
        mapped.update(retry_mapped)
        if still_missing:
            raise TransliterationError(
                f"LLM response missed segment IDs: {still_missing}. Cannot guarantee 1:1 timestamp alignment."
            )

    return mapped


async def transliterate_segments(
    segments: list[TranscriptSegment],
    settings: Settings,
    context_hint: str | None = None,
    client: AsyncOpenAI | None = None,
) -> list[TranscriptSegment]:
    """Convert segment texts to WhatsApp-style Roman Hindi while preserving exact IDs and timestamps."""
    if not segments:
        return []

    api_key, base_url, model = settings.get_llm_credentials()
    if not api_key or api_key.startswith("your_"):
        raise TransliterationError(
            f"Missing API key for LLM provider '{settings.llm_provider}'. "
            "Set the key in your .env file.",
            status_code=500,
        )

    own_client = client is None
    if client is None:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0)

    batches = [segments[i : i + BATCH_SIZE] for i in range(0, len(segments), BATCH_SIZE)]
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    async def _run_guarded(batch: list[TranscriptSegment]) -> dict[int, str]:
        async with semaphore:
            return await _transliterate_batch(
                batch=batch,
                client=client,
                model=model,
                provider_name=settings.llm_provider,
                context_hint=context_hint,
            )

    converted: dict[int, str] = {}
    try:
        results = await asyncio.gather(*(_run_guarded(b) for b in batches))
        for batch_result in results:
            converted.update(batch_result)
    finally:
        if own_client:
            await client.close()

    return [
        TranscriptSegment(
            id=seg.id,
            start=seg.start,
            end=seg.end,
            text=converted[seg.id] or seg.text,
            words=seg.words,
        )
        for seg in segments
    ]
