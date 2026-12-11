"""Tests for LLM visual direction engine and Markdown/CSV exports."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models import VisualBeat
from app.visual_director import (
    VisualDirectionError,
    generate_visual_plan,
    generate_visual_suggestions,
    render_visual_plan_csv,
    render_visual_plan_markdown,
)


class _FakeCompletions:
    def __init__(self, payloads: list[dict] | dict) -> None:
        self._payloads = payloads if isinstance(payloads, list) else [payloads]
        self._idx = 0

    async def create(self, **kwargs):  # noqa: ANN003, ANN202
        payload = self._payloads[min(self._idx, len(self._payloads) - 1)]
        self._idx += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )
            ]
        )


class _FakeClient:
    def __init__(self, payloads: list[dict] | dict) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))

    async def close(self) -> None:
        pass


def test_generate_visual_suggestions_preserves_beats_and_exports() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    beats = [
        VisualBeat(
            beat_id=1,
            start=0.4,
            end=5.5,
            start_ts="00:00:00,400",
            end_ts="00:00:05,500",
            duration_sec=5.1,
            spoken_text="Doston aaj hum After Effects mein reel edit karenge",
        )
    ]
    fake_client = _FakeClient(
        {
            "suggestions": [
                {
                    "beat_id": 1,
                    "primary_visual": "Over-the-shoulder shot of laptop showing After Effects timeline",
                    "ae_execution": "Scale 100% -> 108% over 5s with Easy Ease + subtle motion blur",
                    "on_screen_graphic": "Top-center badge: 'AE REEL WORKFLOW'",
                    "pacing_note": "Fast hook punch-in",
                    "gemini_scene_prompt": "Over-the-shoulder cinematic photo of a creator's desk with a laptop showing a dark video editing timeline, warm rim light, 9:16 vertical framing, clean unobstructed lower third for subtitles, no text, no watermarks.",
                }
            ]
        }
    )

    suggestions = asyncio.run(
        generate_visual_suggestions(
            beats, settings, aspect_ratio="9:16", client=fake_client  # type: ignore[arg-type]
        )
    )
    assert len(suggestions) == 1
    assert suggestions[0].start_ts == "00:00:00,400"
    assert suggestions[0].end_ts == "00:00:05,500"
    assert "After Effects" in suggestions[0].primary_visual
    assert "9:16 vertical framing" in suggestions[0].gemini_scene_prompt

    md = render_visual_plan_markdown("reel.srt", suggestions, aspect_ratio="9:16")
    assert "00:00:00,400 --> 00:00:05,500" in md
    assert "Fast hook punch-in" in md
    assert "**Gemini Scene Prompt:**" in md
    assert "9:16 vertical framing" in md

    csv_out = render_visual_plan_csv(suggestions)
    assert "Beat ID,Start,End,Duration (s)" in csv_out
    assert "Gemini Scene Prompt" in csv_out
    assert "00:00:00,400" in csv_out


def test_generate_visual_suggestions_raises_on_missing_beat() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    beats = [
        VisualBeat(
            beat_id=1,
            start=0.0,
            end=3.0,
            start_ts="00:00:00,000",
            end_ts="00:00:03,000",
            duration_sec=3.0,
            spoken_text="Line 1",
        )
    ]
    fake_client = _FakeClient({"suggestions": []})

    with pytest.raises(VisualDirectionError, match="missed beat IDs"):
        asyncio.run(
            generate_visual_suggestions(beats, settings, client=fake_client)  # type: ignore[arg-type]
        )


def test_generate_visual_suggestions_retries_missing_beat_ids() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    beats = [
        VisualBeat(
            beat_id=1,
            start=0.0,
            end=3.0,
            start_ts="00:00:00,000",
            end_ts="00:00:03,000",
            duration_sec=3.0,
            spoken_text="Line 1",
        ),
        VisualBeat(
            beat_id=2,
            start=3.0,
            end=6.0,
            start_ts="00:00:03,000",
            end_ts="00:00:06,000",
            duration_sec=3.0,
            spoken_text="Line 2",
        ),
    ]
    # First response drops beat_id 2; retry response supplies beat_id 2
    fake_client = _FakeClient(
        [
            {"suggestions": [{"beat_id": 1, "primary_visual": "Shot 1"}]},
            {"suggestions": [{"beat_id": 2, "primary_visual": "Shot 2"}]},
        ]
    )

    suggestions = asyncio.run(
        generate_visual_suggestions(beats, settings, client=fake_client)  # type: ignore[arg-type]
    )
    assert [s.beat_id for s in suggestions] == [1, 2]
    assert suggestions[0].primary_visual == "Shot 1"
    assert suggestions[1].primary_visual == "Shot 2"


def test_multi_batch_visual_plan_locks_style_guide() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    beats = [
        VisualBeat(
            beat_id=i,
            start=float(i - 1) * 3.0,
            end=float(i) * 3.0,
            start_ts=f"00:00:{(i - 1) * 3:02d},000",
            end_ts=f"00:00:{i * 3:02d},000",
            duration_sec=3.0,
            spoken_text=f"Line {i}",
        )
        for i in range(1, 10)  # 9 beats -> 2 batches (8 + 1)
    ]

    captured_payloads: list[dict] = []

    class _RecordingCompletions:
        async def create(self, **kwargs):  # noqa: ANN003, ANN202
            user_msg = json.loads(kwargs["messages"][1]["content"])
            captured_payloads.append(user_msg)
            batch_ids = [b["beat_id"] for b in user_msg["beats"]]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "style_guide": "Warm teal & amber desk setup",
                                    "suggestions": [
                                        {"beat_id": bid, "primary_visual": f"Shot {bid}", "sfx_cue": "Pop"}
                                        for bid in batch_ids
                                    ],
                                }
                            )
                        )
                    )
                ]
            )

    class _RecordingClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=_RecordingCompletions())

        async def close(self) -> None:
            pass

    suggestions, style_guide = asyncio.run(
        generate_visual_plan(beats, settings, client=_RecordingClient())  # type: ignore[arg-type]
    )
    assert len(suggestions) == 9
    assert style_guide == "Warm teal & amber desk setup"
    assert len(captured_payloads) == 2
    assert captured_payloads[1]["locked_style_guide"] == "Warm teal & amber desk setup"
    assert suggestions[0].sfx_cue == "Pop"
