"""LLM-powered After Effects visual direction engine and Markdown/CSV exporters."""

import asyncio
import csv
import io
from typing import Any

from openai import AsyncOpenAI

from app.config import Settings
from app.llm_client import UpstreamLLMError, chat_completion_json
from app.models import VisualBeat, VisualSuggestion

VISUAL_DIRECTOR_SYSTEM_PROMPT = """You are a senior YouTube & Instagram Reels video editor and motion designer specializing in Adobe After Effects for Indian Hinglish creators.

Given a sequence of timestamped Roman Hindi (Hinglish) voiceover beats, a target aspect_ratio (e.g., "9:16" for Reels/Shorts or "16:9" for YouTube), and an optional locked_style_guide, generate concrete, frame-accurate visual editing suggestions AND a ready-to-paste Gemini image generation prompt for each beat.

Rules:
1. Preserve beat_id 1:1 with the input. Do not skip, merge, or reorder beats.
2. Maintain visual continuity across every beat. If locked_style_guide is provided, strictly follow its color palette, lighting, and art/camera aesthetic; otherwise define a cohesive style_guide for the whole video.
3. For each beat, provide:
   - primary_visual: Concrete B-roll, real-world shot, studio/desk clip, or screen recording that visually matches what is being spoken.
   - ae_execution: Specific Adobe After Effects execution notes (e.g., "Scale 100% -> 108% over 3s with Easy Ease", "Whip pan right transition + motion blur", "Adjustment layer with subtle Gaussian blur behind card", "Null-object camera push-in").
   - on_screen_graphic: Clean optional callout, keyword highlight, icon, or split-screen/PIP idea placed in upper/center-safe zones so it NEVER clashes with bottom-center subtitles. Write "None (let B-roll breathe)" when no extra graphic is needed.
   - pacing_note: Short energy/cut note (e.g., "Fast hook cut (0.3s punch-in)", "Calm hold for explanation", "Beat-synced J-cut into next clip").
   - sfx_cue: Short sound-design cue for the edit (e.g., "Subtle whoosh on transition", "Crisp UI click + bass hit", "Light ambient room tone").
   - gemini_scene_prompt: A self-contained, copy-paste-ready image generation prompt for Gemini to generate the base static visual before animating it in After Effects. Must include:
     * Subject, action/pose, environment, lighting, camera angle/framing, and consistent art/visual style cues matching style_guide
     * Composition guidance that keeps the lower third / bottom-center clean for subtitles
     * Target aspect ratio (e.g., "9:16 vertical framing" or "16:9 widescreen framing")
     * Explicit exclusion: "no baked-in text, no subtitles, no captions, no watermarks"
4. Return ONLY valid JSON with this exact schema:
{
  "style_guide": "Concise 1-2 sentence visual style & color/lighting lock for the entire video",
  "suggestions": [
    {
      "beat_id": 1,
      "primary_visual": "...",
      "ae_execution": "...",
      "on_screen_graphic": "...",
      "pacing_note": "...",
      "sfx_cue": "...",
      "gemini_scene_prompt": "..."
    }
  ]
}"""

BATCH_SIZE = 8
MAX_CONCURRENCY = 3


class VisualDirectionError(Exception):
    """Raised when visual suggestion generation fails or breaks 1:1 beat alignment."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class VisualSuggestionList(list[VisualSuggestion]):
    """List of VisualSuggestion items carrying the video's cohesive style_guide."""

    def __init__(
        self, items: list[VisualSuggestion], style_guide: str = ""
    ) -> None:
        super().__init__(items)
        self.style_guide = style_guide


def _default_style_guide(video_style: str | None, aspect_ratio: str) -> str:
    style = (video_style or "Modern editorial Hinglish creator style").strip()
    framing = "9:16 vertical framing" if aspect_ratio == "9:16" else "16:9 widescreen framing"
    return (
        f"{style}; crisp high-contrast lighting, rich cinematic depth of field, "
        f"{framing} with unobstructed lower third for subtitles."
    )


def _parse_llm_suggestions(
    payload: dict[str, Any], expected_ids: list[int]
) -> tuple[dict[int, dict[str, str]], list[int], str]:
    raw_list = payload.get("suggestions")
    if not isinstance(raw_list, list):
        raise VisualDirectionError(
            "LLM JSON response is missing the 'suggestions' list."
        )

    style_guide = str(payload.get("style_guide", "")).strip()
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
            "sfx_cue": str(item.get("sfx_cue", "")).strip() or "Subtle whoosh transition",
            "gemini_scene_prompt": str(item.get("gemini_scene_prompt", "")).strip()
            or "Clean cinematic creator scene matching the spoken topic, soft studio lighting, unobstructed lower third for subtitles, no text, no watermarks.",
        }

    missing = [bid for bid in expected_ids if bid not in mapped]
    return mapped, missing, style_guide


async def _call_llm_for_beats(
    batch: list[VisualBeat],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    video_style: str | None,
    aspect_ratio: str,
    locked_style_guide: str | None = None,
) -> tuple[dict[int, dict[str, str]], list[int], str]:
    user_payload: dict[str, object] = {
        "aspect_ratio": aspect_ratio,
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
    if locked_style_guide:
        user_payload["locked_style_guide"] = locked_style_guide

    try:
        payload = await chat_completion_json(
            client=client,
            model=model,
            provider_name=provider_name,
            system_prompt=VISUAL_DIRECTOR_SYSTEM_PROMPT,
            user_payload=user_payload,
            temperature=0.3,
            context="visual direction generation",
        )
    except UpstreamLLMError as exc:
        raise VisualDirectionError(str(exc), status_code=exc.status_code) from exc

    return _parse_llm_suggestions(payload, [b.beat_id for b in batch])


async def _generate_batch(
    batch: list[VisualBeat],
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    video_style: str | None,
    aspect_ratio: str,
    locked_style_guide: str | None = None,
) -> tuple[dict[int, dict[str, str]], str]:
    mapped, missing, style_guide = await _call_llm_for_beats(
        batch=batch,
        client=client,
        model=model,
        provider_name=provider_name,
        video_style=video_style,
        aspect_ratio=aspect_ratio,
        locked_style_guide=locked_style_guide,
    )

    if missing:
        missing_beats = [b for b in batch if b.beat_id in missing]
        retry_mapped, still_missing, retry_style = await _call_llm_for_beats(
            batch=missing_beats,
            client=client,
            model=model,
            provider_name=provider_name,
            video_style=video_style,
            aspect_ratio=aspect_ratio,
            locked_style_guide=locked_style_guide or style_guide or None,
        )
        mapped.update(retry_mapped)
        if not style_guide and retry_style:
            style_guide = retry_style
        if still_missing:
            raise VisualDirectionError(
                f"LLM response missed beat IDs: {still_missing}. Cannot guarantee 1:1 timeline alignment."
            )

    return mapped, style_guide


async def generate_visual_plan(
    beats: list[VisualBeat],
    settings: Settings,
    video_style: str | None = None,
    aspect_ratio: str = "9:16",
    client: AsyncOpenAI | None = None,
) -> tuple[list[VisualSuggestion], str]:
    """Generate timestamp-aligned visual suggestions and a cohesive visual style guide."""
    if not beats:
        return [], _default_style_guide(video_style, aspect_ratio)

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

    batches = [beats[i : i + BATCH_SIZE] for i in range(0, len(beats), BATCH_SIZE)]
    directed: dict[int, dict[str, str]] = {}
    resolved_style = ""

    try:
        # Run first batch to lock the visual style guide for visual continuity
        first_mapped, first_style = await _generate_batch(
            batch=batches[0],
            client=client,
            model=model,
            provider_name=settings.llm_provider,
            video_style=video_style,
            aspect_ratio=aspect_ratio,
        )
        directed.update(first_mapped)
        resolved_style = first_style or _default_style_guide(video_style, aspect_ratio)

        if len(batches) > 1:
            semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

            async def _run_rest(batch: list[VisualBeat]) -> dict[int, dict[str, str]]:
                async with semaphore:
                    mapped, _ = await _generate_batch(
                        batch=batch,
                        client=client,
                        model=model,
                        provider_name=settings.llm_provider,
                        video_style=video_style,
                        aspect_ratio=aspect_ratio,
                        locked_style_guide=resolved_style,
                    )
                    return mapped

            rest_results = await asyncio.gather(*(_run_rest(b) for b in batches[1:]))
            for batch_result in rest_results:
                directed.update(batch_result)
    finally:
        if own_client:
            await client.close()

    suggestions = [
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
            sfx_cue=directed[b.beat_id]["sfx_cue"],
            gemini_scene_prompt=directed[b.beat_id]["gemini_scene_prompt"],
        )
        for b in beats
    ]
    return suggestions, resolved_style


async def generate_visual_suggestions(
    beats: list[VisualBeat],
    settings: Settings,
    video_style: str | None = None,
    aspect_ratio: str = "9:16",
    client: AsyncOpenAI | None = None,
) -> VisualSuggestionList:
    """Generate timestamp-aligned After Effects visual suggestions and Gemini prompts for each VisualBeat."""
    suggestions, style_guide = await generate_visual_plan(
        beats=beats,
        settings=settings,
        video_style=video_style,
        aspect_ratio=aspect_ratio,
        client=client,
    )
    return VisualSuggestionList(suggestions, style_guide=style_guide)


def render_visual_plan_markdown(
    filename: str,
    suggestions: list[VisualSuggestion],
    aspect_ratio: str = "9:16",
    style_guide: str = "",
) -> str:
    """Render visual suggestions and Gemini scene prompts into a clean Markdown edit sheet."""
    total_dur = sum(s.duration_sec for s in suggestions)
    lines = [
        f"# After Effects Visual Edit Sheet — `{filename}`",
        "",
        f"- **Total Beats:** {len(suggestions)}",
        f"- **Covered Duration:** {total_dur:.2f}s",
        f"- **Target Aspect Ratio:** `{aspect_ratio}`",
    ]
    if style_guide:
        lines.append(f"- **Visual Style Guide:** {style_guide}")
    lines.append("")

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
            ]
        )
        if s.sfx_cue:
            lines.append(f"- **SFX / Audio Cue:** {s.sfx_cue}")
        lines.extend(
            [
                "",
                "**Gemini Scene Prompt:**",
                "```text",
                s.gemini_scene_prompt,
                "```",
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
            "SFX Cue",
            "Gemini Scene Prompt",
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
                s.sfx_cue,
                s.gemini_scene_prompt,
            ]
        )
    return buf.getvalue()
