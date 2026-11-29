"""LLM-based conversion from raw Whisper transcript to WhatsApp-style Roman Hindi."""

import json

from openai import APIConnectionError, APIError, AuthenticationError, AsyncOpenAI, RateLimitError

from app.config import Settings
from app.models import TranscriptSegment

TRANSLITERATION_SYSTEM_PROMPT = """You are a Hinglish subtitle editor for Indian YouTube and Instagram Reels creators.
Convert each input segment's text into natural, everyday WhatsApp-style Roman Hindi (Hinglish).

Strict rules:
1. Keep natural Hinglish spellings: hai, hain, nahi, kya, mein, tum, hum, karna, achha, bilkul, yaar, matlab, lekin, kyunki, bahut, sahi.
2. Keep common English words in standard English spelling: video, reel, audio, edit, channel, update, subscribe, comment, link, description, phone, app.
3. Do NOT translate Hindi sentences into English. Keep the exact spoken Hinglish phrasing and word order.
4. Preserve segment IDs 1:1 with the input. Do not merge, split, skip, or reorder segments.
5. Keep punctuation clean and minimal for on-screen captions (avoid trailing periods unless needed; keep question marks and exclamation marks).
6. Return ONLY valid JSON with this exact schema:
{
  "segments": [
    {"id": 0, "text": "converted Roman Hindi text"}
  ]
}"""

BATCH_SIZE = 35


class TransliterationError(Exception):
    """Raised when Roman Hindi conversion fails or breaks 1:1 segment alignment."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _parse_llm_segments(raw_content: str, expected_ids: list[int]) -> dict[int, str]:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise TransliterationError(
            "LLM returned invalid JSON during Roman Hindi conversion."
        ) from exc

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
    if missing:
        raise TransliterationError(
            f"LLM response missed segment IDs: {missing}. Cannot guarantee 1:1 timestamp alignment."
        )

    return mapped


async def _transliterate_batch(
    batch: list[TranscriptSegment],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
) -> dict[int, str]:
    user_payload = {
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

    try:
        completion = await client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": TRANSLITERATION_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        )
    except AuthenticationError as exc:
        raise TransliterationError(
            f"Authentication failed for LLM provider '{provider_name}'.",
            status_code=401,
        ) from exc
    except RateLimitError as exc:
        raise TransliterationError(
            f"Rate limit exceeded on LLM provider '{provider_name}'. Please retry shortly.",
            status_code=429,
        ) from exc
    except APIConnectionError as exc:
        raise TransliterationError(
            f"Could not connect to LLM provider '{provider_name}'.",
            status_code=502,
        ) from exc
    except APIError as exc:
        raise TransliterationError(
            f"LLM API error ({provider_name}): {exc.message}",
            status_code=502,
        ) from exc

    content = completion.choices[0].message.content or ""
    expected_ids = [seg.id for seg in batch]
    return _parse_llm_segments(content, expected_ids)


async def transliterate_segments(
    segments: list[TranscriptSegment],
    settings: Settings,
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

    converted: dict[int, str] = {}
    try:
        for i in range(0, len(segments), BATCH_SIZE):
            batch = segments[i : i + BATCH_SIZE]
            batch_result = await _transliterate_batch(
                batch=batch,
                client=client,
                model=model,
                provider_name=settings.llm_provider,
            )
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
