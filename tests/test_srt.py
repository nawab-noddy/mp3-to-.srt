"""Tests for SRT timestamp formatting, splitting, and overlap/duration guards."""

from app.models import TranscriptSegment, WordTimestamp
from app.srt import (
    _chunk_words,
    build_subtitle_cues,
    format_srt_timestamp,
    render_srt,
    resolve_caption_limits,
)


def test_format_srt_timestamp_handles_rounding_and_zero() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(-1.5) == "00:00:00,000"
    assert format_srt_timestamp(0.4) == "00:00:00,400"
    assert format_srt_timestamp(3.85) == "00:00:03,850"
    assert format_srt_timestamp(3661.9996) == "01:01:02,000"


def test_build_cues_prevents_overlaps_and_negative_durations() -> None:
    segments = [
        TranscriptSegment(id=0, start=0.4, end=3.0, text="Aaj ka video bahut sahi hai"),
        # Overlapping start (2.5 < 3.0) and zero-duration end == start
        TranscriptSegment(id=1, start=2.5, end=2.5, text="Bilkul end tak dekhna"),
    ]
    cues = build_subtitle_cues(segments, max_chars=50, max_words=10)
    assert len(cues) == 2
    assert cues[0].start == 0.4
    assert cues[0].end == 3.0
    assert cues[1].start >= cues[0].end
    assert cues[1].end > cues[1].start


def test_long_segment_splits_cleanly_with_word_timestamps() -> None:
    words = [
        WordTimestamp(word="Aaj", start=0.0, end=0.3),
        WordTimestamp(word="hum", start=0.3, end=0.6),
        WordTimestamp(word="is", start=0.6, end=0.8),
        WordTimestamp(word="video", start=0.8, end=1.2),
        WordTimestamp(word="mein", start=1.2, end=1.5),
        WordTimestamp(word="ek", start=1.5, end=1.7),
        WordTimestamp(word="nayi", start=1.7, end=2.1),
        WordTimestamp(word="reel", start=2.1, end=2.5),
        WordTimestamp(word="edit", start=2.5, end=2.9),
        WordTimestamp(word="karenge", start=2.9, end=3.5),
    ]
    seg = TranscriptSegment(
        id=0,
        start=0.0,
        end=3.5,
        text="Aaj hum is video mein ek nayi reel edit karenge",
        words=words,
    )
    cues = build_subtitle_cues([seg], max_chars=25, max_words=5)
    assert len(cues) >= 2
    assert cues[0].index == 1
    assert cues[-1].end == 3.5
    for idx in range(1, len(cues)):
        assert cues[idx].start >= cues[idx - 1].end


def test_render_srt_strict_format() -> None:
    segments = [
        TranscriptSegment(id=0, start=0.4, end=3.85, text="Kya haal hai doston"),
    ]
    cues = build_subtitle_cues(segments)
    srt = render_srt(cues)
    assert srt == "1\n00:00:00,400 --> 00:00:03,850\nKya haal hai doston\n"


def test_chunk_words_avoids_one_word_orphan_and_resolves_presets() -> None:
    chunks = _chunk_words(
        ["Aaj", "hum", "is", "video", "ko", "edit", "karenge"],
        max_chars=24,
        max_words=5,
    )
    assert len(chunks[-1]) >= 2
    assert resolve_caption_limits("reels", 42, 7) == (24, 4)
    assert resolve_caption_limits("youtube", 24, 4) == (42, 7)
    assert resolve_caption_limits("custom", 30, 5) == (30, 5)
