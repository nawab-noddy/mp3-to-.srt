"""CLI utility to convert a local .mp3 voiceover into a Roman Hindi .srt file."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.config import get_settings
from app.srt import build_subtitle_cues, render_srt
from app.transcription import TranscriptionError, transcribe_audio
from app.transliteration import TransliterationError, transliterate_segments


async def _run(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.is_file() or input_path.suffix.lower() != ".mp3":
        print(f"Error: '{input_path}' must be an existing .mp3 file.", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else input_path.with_suffix(".srt")
    settings = get_settings()
    audio_bytes = input_path.read_bytes()

    try:
        transcript = await transcribe_audio(
            audio_bytes=audio_bytes,
            filename=input_path.name,
            settings=settings,
            context_hint=args.hint,
        )
        roman_segments = await transliterate_segments(
            segments=transcript.segments,
            settings=settings,
        )
    except (TranscriptionError, TransliterationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cues = build_subtitle_cues(
        segments=roman_segments,
        max_chars=args.max_chars,
        max_words=args.max_words,
    )
    srt_content = render_srt(cues)
    output_path.write_text(srt_content, encoding="utf-8")
    print(f"Generated {len(cues)} cues -> {output_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a Hinglish .mp3 voiceover into a Roman Hindi .srt file."
    )
    parser.add_argument("input", help="Path to the input .mp3 file")
    parser.add_argument("-o", "--output", help="Output .srt file path (defaults to <input>.srt)")
    parser.add_argument("--hint", help="Optional Hinglish context hint for Whisper")
    parser.add_argument("--max-chars", type=int, default=42, help="Max characters per caption")
    parser.add_argument("--max-words", type=int, default=7, help="Max words per caption")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
