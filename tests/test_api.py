"""Tests for FastAPI endpoints, file validation, and end-to-end mocked pipeline."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx

from app.main import app
from app.models import TranscriptSegment, TranscriptionResult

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
