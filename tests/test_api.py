"""Tests for FastAPI endpoints, file validation, and end-to-end mocked pipeline."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx

from app.main import app
from app.models import TranscriptSegment, TranscriptionResult, VisualSuggestion

VALID_MP3_HEADER = b"ID3\x03\x00\x00\x00\x00\x00\x10" + b"\xff\xfb\x90\x00" * 10


async def _request(method: str, path: str, **kwargs) -> httpx.Response:  # noqa: ANN003
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, path, **kwargs)


def test_health_endpoint() -> None:
    res = asyncio.run(_request("GET", "/health"))
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_rejects_non_mp3_extension() -> None:
    res = asyncio.run(
        _request(
            "POST",
            "/api/generate-srt",
            files={"file": ("voiceover.wav", VALID_MP3_HEADER, "audio/wav")},
        )
    )
    assert res.status_code == 400
    assert "Only .mp3" in res.json()["detail"]


def test_rejects_invalid_mp3_bytes() -> None:
    res = asyncio.run(
        _request(
            "POST",
            "/api/generate-srt",
            files={"file": ("fake.mp3", b"NOT_AN_MP3_FILE_CONTENT", "audio/mpeg")},
        )
    )
    assert res.status_code == 400
    assert "Invalid MP3" in res.json()["detail"]


def test_generate_srt_success() -> None:
    mock_transcript = TranscriptionResult(
        language="hi",
        duration=3.9,
        segments=[
            TranscriptSegment(
                id=0,
                start=0.4,
                end=3.85,
                text="आज हम नया video edit करेंगे",
            )
        ],
    )
    mock_roman = [
        TranscriptSegment(
            id=0,
            start=0.4,
            end=3.85,
            text="Aaj hum naya video edit karenge",
        )
    ]

    with (
        patch("app.main.transcribe_audio", new=AsyncMock(return_value=mock_transcript)),
        patch("app.main.transliterate_segments", new=AsyncMock(return_value=mock_roman)),
    ):
        res = asyncio.run(
            _request(
                "POST",
                "/api/generate-srt",
                files={"file": ("reel_vo.mp3", VALID_MP3_HEADER, "audio/mpeg")},
            )
        )

    assert res.status_code == 200
    assert "reel_vo.srt" in res.headers["content-disposition"]
    assert res.text == "1\n00:00:00,400 --> 00:00:03,850\nAaj hum naya video edit karenge\n"


def test_visual_suggestions_rejects_non_srt() -> None:
    res = asyncio.run(
        _request(
            "POST",
            "/api/visual-suggestions",
            files={"file": ("notes.txt", b"1\n00:00:00,000 --> 00:00:01,000\nHi\n", "text/plain")},
        )
    )
    assert res.status_code == 400
    assert "Only .srt" in res.json()["detail"]


def test_visual_suggestions_success_json_and_markdown() -> None:
    srt_bytes = b"1\n00:00:00,400 --> 00:00:03,850\nAaj hum naya video edit karenge\n"
    mock_suggestions = [
        VisualSuggestion(
            beat_id=1,
            start_ts="00:00:00,400",
            end_ts="00:00:03,850",
            duration_sec=3.45,
            spoken_text="Aaj hum naya video edit karenge",
            primary_visual="Studio desk shot opening laptop",
            ae_execution="Scale 100% -> 106% with Easy Ease",
            on_screen_graphic="Top badge: 'NEW EDIT'",
            pacing_note="Punchy hook cut",
            gemini_scene_prompt="Modern creator desk with sleek laptop opening in warm studio light, 9:16 vertical framing, clean lower third, no text, no watermarks.",
        )
    ]

    with patch("app.main.generate_visual_suggestions", new=AsyncMock(return_value=mock_suggestions)):
        res_json = asyncio.run(
            _request(
                "POST",
                "/api/visual-suggestions",
                files={"file": ("reel_vo.srt", srt_bytes, "text/plain")},
                data={"aspect_ratio": "9:16", "output_format": "json"},
            )
        )
        res_md = asyncio.run(
            _request(
                "POST",
                "/api/visual-suggestions",
                files={"file": ("reel_vo.srt", srt_bytes, "text/plain")},
                data={"aspect_ratio": "9:16", "output_format": "md"},
            )
        )

    assert res_json.status_code == 200
    body = res_json.json()
    assert body["beat_count"] == 1
    assert body["suggestions"][0]["primary_visual"] == "Studio desk shot opening laptop"
    assert "9:16 vertical framing" in body["suggestions"][0]["gemini_scene_prompt"]

    assert res_md.status_code == 200
    assert "reel_vo_visual_plan.md" in res_md.headers["content-disposition"]
    assert "00:00:00,400 --> 00:00:03,850" in res_md.text
    assert "**Gemini Scene Prompt:**" in res_md.text


def test_srt_to_ae_jsx_endpoint_and_jsx_format() -> None:
    srt_text = "1\n00:00:00,400 --> 00:00:02,400\nAaj hum edit karenge\n"
    res = asyncio.run(
        _request(
            "POST",
            "/api/srt-to-ae-jsx",
            json={"srt_content": srt_text, "filename": "reel_vo.srt"},
        )
    )
    assert res.status_code == 200
    assert "reel_vo_captions.jsx" in res.headers["content-disposition"]
    assert "Aaj hum edit karenge" in res.text
    assert "app.beginUndoGroup" in res.text


def test_generate_srt_reels_preset_and_jsx_output() -> None:
    mock_transcript = TranscriptionResult(
        language="hi",
        duration=4.0,
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=4.0,
                text="Aaj hum ek bahut lambi reel edit karne wale hain",
            )
        ],
    )
    mock_roman = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=4.0,
            text="Aaj hum ek bahut lambi reel edit karne wale hain",
        )
    ]

    with (
        patch("app.main.transcribe_audio", new=AsyncMock(return_value=mock_transcript)),
        patch("app.main.transliterate_segments", new=AsyncMock(return_value=mock_roman)),
    ):
        res = asyncio.run(
            _request(
                "POST",
                "/api/generate-srt",
                files={"file": ("reel.mp3", VALID_MP3_HEADER, "audio/mpeg")},
                data={"preset": "reels", "output_format": "json"},
            )
        )

    assert res.status_code == 200
    body = res.json()
    assert body["cue_count"] >= 2
    assert "app.beginUndoGroup" in body["ae_jsx"]
