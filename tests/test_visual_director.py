"""Tests for LLM visual direction engine and Markdown/CSV exports."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models import VisualBeat
from app.visual_director import (
    VisualDirectionError,
    generate_visual_suggestions,
    render_visual_plan_csv,
    render_visual_plan_markdown,
)


class _FakeCompletions:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    async def create(self, **kwargs):  # noqa: ANN003, ANN202
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(self._payload))
                )
            ]
        )


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payload))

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
                }
            ]
        }
    )

    suggestions = asyncio.run(
        generate_visual_suggestions(beats, settings, client=fake_client)  # type: ignore[arg-type]
    )
    assert len(suggestions) == 1
    assert suggestions[0].start_ts == "00:00:00,400"
    assert suggestions[0].end_ts == "00:00:05,500"
    assert "After Effects" in suggestions[0].primary_visual

    md = render_visual_plan_markdown("reel.srt", suggestions)
    assert "00:00:00,400 --> 00:00:05,500" in md
    assert "Fast hook punch-in" in md

    csv_out = render_visual_plan_csv(suggestions)
    assert "Beat ID,Start,End,Duration (s)" in csv_out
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
