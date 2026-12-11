"""SRT formatting, timestamp math, segment splitting, and After Effects sync guards."""

from app.models import SubtitleCue, TranscriptSegment

MIN_CUE_DURATION_SEC = 0.25

CAPTION_PRESETS: dict[str, tuple[int, int]] = {
    "reels": (24, 4),
    "youtube": (42, 7),
}


def resolve_caption_limits(
    preset: str, max_chars: int, max_words: int
) -> tuple[int, int]:
    """Return (max_chars, max_words) for a named preset or custom limits."""
    if preset in CAPTION_PRESETS:
        return CAPTION_PRESETS[preset]
    return max_chars, max_words


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into strict SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _chunk_words(words: list[str], max_chars: int, max_words: int) -> list[list[str]]:
    """Group words into readable caption chunks bounded by max_chars and max_words."""
    if not words:
        return []

    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) if not current else len(word) + 1
        exceeds_chars = bool(current) and (current_len + added_len > max_chars)
        exceeds_words = bool(current) and (len(current) >= max_words)

        if exceeds_chars or exceeds_words:
            chunks.append(current)
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len

    if current:
        chunks.append(current)

    # Rebalance to avoid a 1-word orphan chunk at the end when possible
    if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) >= 3:
        candidate_prev = chunks[-2][:-1]
        candidate_last = [chunks[-2][-1], chunks[-1][0]]
        if (
            len(" ".join(candidate_last)) <= max_chars
            and len(candidate_last) <= max_words
        ):
            chunks[-2] = candidate_prev
            chunks[-1] = candidate_last

    return chunks


def _split_segment(
    segment: TranscriptSegment,
    max_chars: int,
    max_words: int,
) -> list[tuple[float, float, str]]:
    """Split a long segment into well-paced caption chunks."""
    text = " ".join(segment.text.split())
    if not text:
        return []

    words = text.split(" ")
    if len(text) <= max_chars and len(words) <= max_words:
        return [(segment.start, segment.end, text)]

    chunks = _chunk_words(words, max_chars=max_chars, max_words=max_words)
    if len(chunks) == 1:
        return [(segment.start, segment.end, " ".join(chunks[0]))]

    seg_start = max(0.0, segment.start)
    seg_end = max(seg_start + MIN_CUE_DURATION_SEC, segment.end)

    # Use exact word-level timestamps when word counts align 1:1
    if segment.words and len(segment.words) == len(words):
        results: list[tuple[float, float, str]] = []
        cursor = 0
        for idx, chunk in enumerate(chunks):
            first_w = segment.words[cursor]
            last_w = segment.words[cursor + len(chunk) - 1]
            c_start = max(seg_start, first_w.start) if idx > 0 else seg_start
            c_end = min(seg_end, last_w.end) if idx < len(chunks) - 1 else seg_end
            results.append((c_start, max(c_start, c_end), " ".join(chunk)))
            cursor += len(chunk)
        return results

    # Otherwise distribute duration proportionally by character count
    chunk_texts = [" ".join(c) for c in chunks]
    total_chars = sum(len(t) for t in chunk_texts) or 1
    total_dur = seg_end - seg_start

    results = []
    current_start = seg_start
    for idx, chunk_text in enumerate(chunk_texts):
        if idx == len(chunk_texts) - 1:
            chunk_end = seg_end
        else:
            share = (len(chunk_text) / total_chars) * total_dur
            chunk_end = current_start + share
        results.append((current_start, chunk_end, chunk_text))
        current_start = chunk_end

    return results


def build_subtitle_cues(
    segments: list[TranscriptSegment],
    max_chars: int = 42,
    max_words: int = 7,
) -> list[SubtitleCue]:
    """Convert segments into non-overlapping, positive-duration SubtitleCue objects."""
    raw_cues: list[tuple[float, float, str]] = []
    for seg in sorted(segments, key=lambda s: (s.start, s.id)):
        raw_cues.extend(_split_segment(seg, max_chars=max_chars, max_words=max_words))

    cues: list[SubtitleCue] = []
    prev_end = 0.0
    for start, end, text in raw_cues:
        clean_start = max(0.0, start, prev_end)
        clean_end = max(clean_start + MIN_CUE_DURATION_SEC, end)
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start=round(clean_start, 3),
                end=round(clean_end, 3),
                text=text,
            )
        )
        prev_end = clean_end

    return cues


def render_srt(cues: list[SubtitleCue]) -> str:
    """Render SubtitleCue list into strict SRT file content."""
    blocks: list[str] = []
    for cue in cues:
        start_ts = format_srt_timestamp(cue.start)
        end_ts = format_srt_timestamp(cue.end)
        blocks.append(f"{cue.index}\n{start_ts} --> {end_ts}\n{cue.text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
