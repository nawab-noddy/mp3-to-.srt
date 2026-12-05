"""LLM-powered After Effects visual direction engine and Markdown/CSV exporters."""

import csv
import io
import json

from openai import APIConnectionError, APIError, AuthenticationError, AsyncOpenAI, RateLimitError

from app.config import Settings
from app.models import VisualBeat, VisualSuggestion

VISUAL_DIRECTOR_SYSTEM_PROMPT = """You are a senior YouTube & Instagram Reels video editor and motion designer specializing in Adobe After Effects for Indian Hinglish creators.

Given a sequence of timestamped Roman Hindi (Hinglish) voiceover beats, generate concrete, frame-accurate visual editing suggestions for each beat.

Rules:
1. Preserve beat_id 1:1 with the input. Do not skip, merge, or reorder beats.
2. For each beat, provide:
   - primary_visual: Concrete B-roll, real-world shot, studio/desk clip, or screen recording that visually matches what is being spoken.
   - ae_execution: Specific Adobe After Effects execution notes (e.g., "Scale 100% -> 108% over 3s with Easy Ease", "Whip pan right transition + motion blur", "Adjustment layer with subtle Gaussian blur behind card", "Null-object camera push-in").
   - on_screen_graphic: Clean optional callout, keyword highlight, icon, or split-screen/PIP idea placed in upper/center-safe zones so it NEVER clashes with bottom-center subtitles. Write "None (let B-roll breathe)" when no extra graphic is needed.
   - pacing_note: Short energy/cut note (e.g., "Fast hook cut (0.3s punch-in)", "Calm hold for explanation", "Beat-synced J-cut into next clip").
3. Return ONLY valid JSON with this exact schema:
{
  "suggestions": [
    {
      "beat_id": 1,
      "primary_visual": "...",
      "ae_execution": "...",
      "on_screen_graphic": "...",
      "pacing_note": "..."
    }
  ]
}"""

BATCH_SIZE = 20


class VisualDirectionError(Exception):
    """Raised when visual suggestion generation fails or breaks 1:1 beat alignment."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _parse_llm_suggestions(
    raw_content: str, expected_ids: list[int]
) -> dict[int, dict[str, str]]:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise VisualDirectionError(
            "LLM returned invalid JSON during visual direction generation."
        ) from exc

    raw_list = payload.get("suggestions")
    if not isinstance(raw_list, list):
        raise VisualDirectionError(
            "LLM JSON response is missing the 'suggestions' list."
        )

    mapped: dict[int, dict[str, str]] = {}
    for item in raw_list:
        if not isinstance(item, dict) or "beat_id" not in item:
            continue
        beat_id = int(item["beat_id"])
        mapped[beat_id] = {
            "primary_visual": str(item.get("primary_visual", "")).strip() or "Relevant B-roll clip",
            "ae_execution": str(item.get("ae_execution", "")).strip() or "Subtle scale 100% -> 105% with Easy Ease",
            "on_screen_graphic": str(item.get("on_screen_graphic", "")).strip() or "None",
            "pacing_note": str(item.get("pacing_note", "")).strip() or "Standard cut",
        }

    missing = [bid for bid in expected_ids if bid not in mapped]
    if missing:
        raise VisualDirectionError(
            f"LLM response missed beat IDs: {missing}. Cannot guarantee 1:1 timeline alignment."
        )

    return mapped


async def _generate_batch(
    batch: list[VisualBeat],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    video_style: str | None,
) -> dict[int, dict[str, str]]:
    user_payload = {
        "video_style": (video_style or "YouTube / Instagram Reels Hinglish edit").strip(),
        "beats": [
            {
                "beat_id": b.beat_id,
                "timestamp_range": f"{b.start_ts} --> {b.end_ts}",
                "duration_sec": b.duration_sec,
                "spoken_text": b.spoken_text,
            }
            for b in batch
        ],
    }

    try:
        completion = await client.chat.completions.create(
            model=model,
            temperature=0.4,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": VISUAL_DIRECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        )
    except AuthenticationError as exc:
        raise VisualDirectionError(
            f"Authentication failed for LLM provider '{provider_name}'.",
            status_code=401,
        ) from exc
    except RateLimitError as exc:
        raise VisualDirectionError(
            f"Rate limit exceeded on LLM provider '{provider_name}'. Please retry shortly.",
            status_code=429,
        ) from exc
    except APIConnectionError as exc:
        raise VisualDirectionError(
            f"Could not connect to LLM provider '{provider_name}'.",
            status_code=502,
        ) from exc
    except APIError as exc:
        raise VisualDirectionError(
            f"LLM API error ({provider_name}): {exc.message}",
            status_code=502,
        ) from exc

    content = completion.choices[0].message.content or ""
    return _parse_llm_suggestions(content, [b.beat_id for b in batch])


async def generate_visual_suggestions(
    beats: list[VisualBeat],
    settings: Settings,
    video_style: str | None = None,
    client: AsyncOpenAI | None = None,
) -> list[VisualSuggestion]:
    """Generate timestamp-aligned After Effects visual suggestions for each VisualBeat."""
    if not beats:
        return []

    api_key, base_url, model = settings.get_llm_credentials()
    if not api_key or api_key.startswith("your_"):
        raise VisualDirectionError(
            f"Missing API key for LLM provider '{settings.llm_provider}'. "
            "Set the key in your .env file.",
            status_code=500,
        )

    own_client = client is None
    if client is None:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0)

    directed: dict[int, dict[str, str]] = {}
    try:
        for i in range(0, len(beats), BATCH_SIZE):
            batch = beats[i : i + BATCH_SIZE]
            batch_result = await _generate_batch(
                batch=batch,
                client=client,
                model=model,
                provider_name=settings.llm_provider,
                video_style=video_style,
            )
            directed.update(batch_result)
    finally:
        if own_client:
            await client.close()

    return [
        VisualSuggestion(
            beat_id=b.beat_id,
            start_ts=b.start_ts,
            end_ts=b.end_ts,
            duration_sec=b.duration_sec,
            spoken_text=b.spoken_text,
            primary_visual=directed[b.beat_id]["primary_visual"],
            ae_execution=directed[b.beat_id]["ae_execution"],
            on_screen_graphic=directed[b.beat_id]["on_screen_graphic"],
            pacing_note=directed[b.beat_id]["pacing_note"],
        )
        for b in beats
    ]


def render_visual_plan_markdown(
    filename: str, suggestions: list[VisualSuggestion]
) -> str:
    """Render visual suggestions into a clean Markdown edit sheet for After Effects."""
    lines = [
        f"# After Effects Visual Edit Sheet — `{filename}`",
        "",
        f"Total Beats: **{len(suggestions)}**",
        "",
    ]
    for s in suggestions:
        lines.extend(
            [
                f"## Beat {s.beat_id}: `{s.start_ts} --> {s.end_ts}` ({s.duration_sec:.2f}s)",
                f"> **Spoken (Hinglish):** {s.spoken_text}",
                "",
                f"- **Primary Visual:** {s.primary_visual}",
                f"- **After Effects Execution:** {s.ae_execution}",
                f"- **On-Screen Graphic / Callout:** {s.on_screen_graphic}",
                f"- **Pacing / Energy:** {s.pacing_note}",
                "",
            ]
        )
    return "\n".join(lines)


def render_visual_plan_csv(suggestions: list[VisualSuggestion]) -> str:
    """Render visual suggestions into RFC 4180 CSV for spreadsheet/shot-list use."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Beat ID",
            "Start",
            "End",
            "Duration (s)",
            "Spoken Hinglish",
            "Primary Visual",
            "After Effects Execution",
            "On-Screen Graphic",
            "Pacing Note",
        ]
    )
    for s in suggestions:
        writer.writerow(
            [
                s.beat_id,
                s.start_ts,
                s.end_ts,
                f"{s.duration_sec:.2f}",
                s.spoken_text,
                s.primary_visual,
                s.ae_execution,
                s.on_screen_graphic,
                s.pacing_note,
            ]
        )
    return buf.getvalue()
