"""SRT parser and visual beat grouping for After Effects visual direction."""

import re

from app.models import ParsedSrtBlock, VisualBeat

_TIMESTAMP_RE = re.compile(
    r"^(?P<h>\d{2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d),(?P<ms>\d{3})$"
)
_ARROW_LINE_RE = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2},\d{3})(?:\s+.*)?$"
)


class SrtParseError(Exception):
    """Raised when an uploaded .srt file is malformed or has invalid timestamps."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_srt_timestamp(ts: str) -> float:
    """Parse strict HH:MM:SS,mmm timestamp into seconds."""
    match = _TIMESTAMP_RE.match(ts.strip())
    if not match:
        raise SrtParseError(
            f"Invalid SRT timestamp '{ts}'. Expected format HH:MM:SS,mmm."
        )
    hours = int(match.group("h"))
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    millis = int(match.group("ms"))
    return hours * 3600 + minutes * 60 + seconds + (millis / 1000.0)


def parse_srt_content(content: str) -> list[ParsedSrtBlock]:
    """Parse standard .srt content into validated, time-ordered ParsedSrtBlock items."""
    cleaned = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise SrtParseError("Uploaded .srt file is empty.")

    raw_blocks = re.split(r"\n\s*\n", cleaned)
    blocks: list[ParsedSrtBlock] = []
    prev_start = -1.0

    for block_num, raw_block in enumerate(raw_blocks, start=1):
        lines = [line.strip() for line in raw_block.split("\n") if line.strip()]
        if len(lines) < 3:
            raise SrtParseError(
                f"Malformed SRT block #{block_num}: expected index, timestamp line, and caption text."
            )

        try:
            index = int(lines[0])
            if index < 1:
                raise ValueError
        except ValueError as exc:
            raise SrtParseError(
                f"Malformed SRT block #{block_num}: invalid cue index '{lines[0]}'."
            ) from exc

        ts_match = _ARROW_LINE_RE.match(lines[1])
        if not ts_match:
            raise SrtParseError(
                f"Malformed timestamp line in SRT block #{block_num}: '{lines[1]}'."
            )

        start_ts = ts_match.group("start")
        end_ts = ts_match.group("end")
        start_sec = parse_srt_timestamp(start_ts)
        end_sec = parse_srt_timestamp(end_ts)

        if end_sec <= start_sec:
            raise SrtParseError(
                f"Invalid duration in SRT block #{block_num}: end ({end_ts}) must be after start ({start_ts})."
            )

        if start_sec < prev_start:
            raise SrtParseError(
                f"Out-of-order timestamp in SRT block #{block_num}: {start_ts} starts before previous block."
            )
        prev_start = start_sec

        caption_text = " ".join(lines[2:]).strip()
        if not caption_text:
            raise SrtParseError(f"SRT block #{block_num} has empty caption text.")

        blocks.append(
            ParsedSrtBlock(
                index=index,
                start=round(start_sec, 3),
                end=round(end_sec, 3),
                start_ts=start_ts,
                end_ts=end_ts,
                text=caption_text,
            )
        )

    return blocks


def group_blocks_into_beats(
    blocks: list[ParsedSrtBlock],
    min_beat_sec: float = 3.0,
    max_beat_sec: float = 8.0,
    group_beats: bool = True,
    max_gap_sec: float = 1.5,
) -> list[VisualBeat]:
    """Group adjacent short SRT blocks into coherent 3-8s visual beats while preserving exact timestamps."""
    if not blocks:
        return []

    if not group_beats:
        return [
            VisualBeat(
                beat_id=idx,
                start=b.start,
                end=b.end,
                start_ts=b.start_ts,
                end_ts=b.end_ts,
                duration_sec=round(b.end - b.start, 3),
                spoken_text=b.text,
            )
            for idx, b in enumerate(blocks, start=1)
        ]

    beats: list[VisualBeat] = []
    current_group: list[ParsedSrtBlock] = [blocks[0]]

    for block in blocks[1:]:
        group_start = current_group[0].start
        group_dur = current_group[-1].end - group_start
        gap = block.start - current_group[-1].end
        projected_dur = block.end - group_start

        should_merge = (
            gap <= max_gap_sec
            and (group_dur < min_beat_sec or projected_dur <= max_beat_sec)
            and projected_dur <= max_beat_sec
        )

        if should_merge:
            current_group.append(block)
        else:
            first, last = current_group[0], current_group[-1]
            beats.append(
                VisualBeat(
                    beat_id=len(beats) + 1,
                    start=first.start,
                    end=last.end,
                    start_ts=first.start_ts,
                    end_ts=last.end_ts,
                    duration_sec=round(last.end - first.start, 3),
                    spoken_text=" ".join(b.text for b in current_group),
                )
            )
            current_group = [block]

    first, last = current_group[0], current_group[-1]
    beats.append(
        VisualBeat(
            beat_id=len(beats) + 1,
            start=first.start,
            end=last.end,
            start_ts=first.start_ts,
            end_ts=last.end_ts,
            duration_sec=round(last.end - first.start, 3),
            spoken_text=" ".join(b.text for b in current_group),
        )
    )
    return beats
