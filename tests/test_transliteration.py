"""Tests for Roman Hindi LLM transliteration alignment and error handling."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models import TranscriptSegment
from app.transliteration import TransliterationError, transliterate_segments


class _FakeCompletions:
    def __init__(self, payloads: list[str | dict] | dict) -> None:
        self._payloads = payloads if isinstance(payloads, list) else [payloads]
        self._idx = 0

    async def create(self, **kwargs):  # noqa: ANN003, ANN202
        item = self._payloads[min(self._idx, len(self._payloads) - 1)]
        self._idx += 1
        content = item if isinstance(item, str) else json.dumps(item)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeClient:
    def __init__(self, payloads: list[str | dict] | dict) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))

    async def close(self) -> None:
        pass


def test_transliterate_preserves_ids_and_timestamps() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    segments = [
        TranscriptSegment(id=0, start=0.4, end=2.1, text="आज का video बहुत अच्छा है"),
        TranscriptSegment(id=1, start=2.2, end=4.5, text="नहीं यार, reel edit करना बाकी है"),
    ]
    fake_client = _FakeClient(
        {
            "segments": [
                {"id": 0, "text": "Aaj ka video bahut achha hai"},
                {"id": 1, "text": "Nahi yaar, reel edit karna baaki hai"},
            ]
        }
    )

    result = asyncio.run(
        transliterate_segments(segments, settings, client=fake_client)  # type: ignore[arg-type]
    )
    assert len(result) == 2
    assert result[0].id == 0
    assert result[0].start == 0.4
    assert result[0].end == 2.1
    assert result[0].text == "Aaj ka video bahut achha hai"
    assert result[1].text == "Nahi yaar, reel edit karna baaki hai"


def test_transliterate_raises_on_missing_segment_id() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.0, text="Hello"),
        TranscriptSegment(id=1, start=1.0, end=2.0, text="Doston"),
    ]
    fake_client = _FakeClient({"segments": [{"id": 0, "text": "Hello"}]})

    with pytest.raises(TransliterationError, match="missed segment IDs"):
        asyncio.run(
            transliterate_segments(segments, settings, client=fake_client)  # type: ignore[arg-type]
        )


def test_transliterate_retries_missing_ids_and_strips_fences() -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key")
    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.0, text="नमस्ते"),
        TranscriptSegment(id=1, start=1.0, end=2.0, text="दोस्तों"),
    ]
    fake_client = _FakeClient(
        [
            '```json\n{"segments": [{"id": 0, "text": "Namaste"}]}\n```',
            {"segments": [{"id": 1, "text": "doston"}]},
        ]
    )

    result = asyncio.run(
        transliterate_segments(
            segments, settings, context_hint="Namaste doston", client=fake_client  # type: ignore[arg-type]
        )
    )
    assert [s.text for s in result] == ["Namaste", "doston"]
