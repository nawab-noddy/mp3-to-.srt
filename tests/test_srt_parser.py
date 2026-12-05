"""Tests for .srt parsing, validation, and 3-8s beat grouping."""

import pytest

from app.srt_parser import SrtParseError, group_blocks_into_beats, parse_srt_content


def test_parse_multiline_srt_with_bom() -> None:
    srt = (
        "\ufeff1\r\n"
        "00:00:00,400 --> 00:00:02,100\r\n"
        "Aaj ka video\r\n"
        "bahut sahi hai\r\n\r\n"
        "2\r\n"
        "00:00:02,200 --> 00:00:04,500\r\n"
        "Bilkul end tak dekhna\r\n"
    )
    blocks = parse_srt_content(srt)
    assert len(blocks) == 2
    assert blocks[0].index == 1
    assert blocks[0].start_ts == "00:00:00,400"
    assert blocks[0].text == "Aaj ka video bahut sahi hai"
    assert blocks[1].end == 4.5


def test_parse_rejects_malformed_timestamp_and_ordering() -> None:
    with pytest.raises(SrtParseError, match="Malformed timestamp"):
        parse_srt_content("1\n00:00:00.400 --> 00:00:02,000\nHello\n")

    with pytest.raises(SrtParseError, match="Out-of-order timestamp"):
        parse_srt_content(
            "1\n00:00:03,000 --> 00:00:05,000\nFirst\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nSecond\n"
        )


def test_group_blocks_into_beats_preserves_exact_timestamps() -> None:
    srt = (
        "1\n00:00:00,400 --> 00:00:01,900\nDoston aaj hum\n\n"
        "2\n00:00:01,900 --> 00:00:03,800\nAfter Effects mein\n\n"
        "3\n00:00:03,900 --> 00:00:05,500\nek crazy reel edit karenge\n\n"
        "4\n00:00:09,000 --> 00:00:12,500\nSabse pehle timeline set karo\n"
    )
    blocks = parse_srt_content(srt)
    beats = group_blocks_into_beats(blocks, min_beat_sec=3.0, max_beat_sec=8.0)

    assert len(beats) == 2
    assert beats[0].start_ts == "00:00:00,400"
    assert beats[0].end_ts == "00:00:05,500"
    assert beats[0].duration_sec == 5.1
    assert "Doston aaj hum After Effects mein ek crazy reel edit karenge" == beats[0].spoken_text
    assert beats[1].start_ts == "00:00:09,000"
    assert beats[1].end_ts == "00:00:12,500"
