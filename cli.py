"""CLI utility for .mp3 -> Roman Hindi .srt, AE .jsx scripts, and Visual Plans."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.ae_script import generate_ae_captions_jsx, generate_ae_markers_jsx
from app.config import get_settings
from app.models import SubtitleCue
from app.srt import build_subtitle_cues, render_srt, resolve_caption_limits
from app.srt_parser import SrtParseError, group_blocks_into_beats, parse_srt_content
from app.transcription import TranscriptionError, transcribe_audio
from app.transliteration import TransliterationError, transliterate_segments
from app.visual_director import (
    VisualDirectionError,
    _default_style_guide,
    generate_visual_suggestions,
    render_visual_plan_markdown,
)


async def _run(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Error: '{input_path}' does not exist.", file=sys.stderr)
        return 1

    settings = get_settings()
    suffix = input_path.suffix.lower()

    if suffix == ".mp3":
        output_srt = Path(args.output) if args.output else input_path.with_suffix(".srt")
        max_chars, max_words = resolve_caption_limits(
            args.preset, args.max_chars, args.max_words
        )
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
                context_hint=args.hint,
            )
        except (TranscriptionError, TransliterationError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        cues = build_subtitle_cues(
            segments=roman_segments,
            max_chars=max_chars,
            max_words=max_words,
        )
        srt_content = render_srt(cues)
        output_srt.write_text(srt_content, encoding="utf-8")
        print(f"Generated {len(cues)} cues -> {output_srt}")

        if args.ae_jsx:
            jsx_path = output_srt.with_name(f"{output_srt.stem}_captions.jsx")
            jsx_path.write_text(
                generate_ae_captions_jsx(cues, comp_name=f"{output_srt.stem}_Captions"),
                encoding="utf-8",
            )
            print(f"Generated AE caption script -> {jsx_path}")

        if args.visual_plan:
            return await _generate_visual_outputs(
                srt_content=srt_content,
                source_name=output_srt.name,
                stem_path=output_srt.with_suffix(""),
                args=args,
                settings=settings,
            )
        return 0

    if suffix == ".srt":
        srt_content = input_path.read_text(encoding="utf-8")
        if args.ae_jsx:
            try:
                blocks = parse_srt_content(srt_content)
            except SrtParseError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            cues = [SubtitleCue(index=b.index, start=b.start, end=b.end, text=b.text) for b in blocks]
            jsx_path = input_path.with_name(f"{input_path.stem}_captions.jsx")
            jsx_path.write_text(
                generate_ae_captions_jsx(cues, comp_name=f"{input_path.stem}_Captions"),
                encoding="utf-8",
            )
            print(f"Generated AE caption script -> {jsx_path}")

        stem_path = Path(args.output).with_suffix("") if args.output else input_path.with_suffix("")
        return await _generate_visual_outputs(
            srt_content=srt_content,
            source_name=input_path.name,
            stem_path=stem_path,
            args=args,
            settings=settings,
        )

    print("Error: input file must be .mp3 or .srt.", file=sys.stderr)
    return 1


async def _generate_visual_outputs(
    srt_content: str,
    source_name: str,
    stem_path: Path,
    args: argparse.Namespace,
    settings,  # noqa: ANN001
) -> int:
    try:
        blocks = parse_srt_content(srt_content)
        beats = group_blocks_into_beats(
            blocks=blocks,
            min_beat_sec=args.min_beat,
            max_beat_sec=args.max_beat,
            group_beats=not args.no_group,
        )
        suggestions = await generate_visual_suggestions(
            beats=beats,
            settings=settings,
            video_style=args.style,
            aspect_ratio=args.aspect_ratio,
        )
    except (SrtParseError, VisualDirectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    style_guide = getattr(suggestions, "style_guide", "") or _default_style_guide(
        args.style, args.aspect_ratio
    )
    md_path = stem_path.with_name(f"{stem_path.name}_visual_plan.md")
    md_path.write_text(
        render_visual_plan_markdown(
            source_name,
            suggestions,
            aspect_ratio=args.aspect_ratio,
            style_guide=style_guide,
        ),
        encoding="utf-8",
    )
    print(f"Generated {len(suggestions)} visual beats -> {md_path}")

    if args.ae_jsx:
        markers_path = stem_path.with_name(f"{stem_path.name}_markers.jsx")
        markers_path.write_text(
            generate_ae_markers_jsx(
                suggestions,
                style_guide=style_guide,
                comp_name=f"{stem_path.name}_Edit",
            ),
            encoding="utf-8",
        )
        print(f"Generated AE beat markers script -> {markers_path}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Hinglish .mp3 to Roman Hindi .srt, or an .srt to an After Effects "
            "Visual Edit Sheet (.md) & ExtendScript (.jsx)."
        )
    )
    parser.add_argument("input", help="Path to the input .mp3 or .srt file")
    parser.add_argument("-o", "--output", help="Output path (.srt for mp3, or base path for srt)")
    parser.add_argument("--hint", help="Optional Hinglish/glossary context hint for Whisper & LLM")
    parser.add_argument(
        "--preset",
        choices=["custom", "reels", "youtube"],
        default="custom",
        help="Caption pacing preset (reels=24c/4w, youtube=42c/7w)",
    )
    parser.add_argument("--max-chars", type=int, default=42, help="Max characters per caption")
    parser.add_argument("--max-words", type=int, default=7, help="Max words per caption")
    parser.add_argument(
        "--visual-plan",
        action="store_true",
        help="When input is .mp3, also generate the After Effects Visual Plan (.md)",
    )
    parser.add_argument(
        "--ae-jsx",
        action="store_true",
        help="Also export Adobe After Effects ExtendScript (.jsx) files",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=["9:16", "16:9"],
        default="9:16",
        help="Target aspect ratio for visual plan & Gemini prompts",
    )
    parser.add_argument("--style", help="Optional video style / niche for visual suggestions")
    parser.add_argument("--min-beat", type=float, default=3.0, help="Min beat duration (s)")
    parser.add_argument("--max-beat", type=float, default=8.0, help="Max beat duration (s)")
    parser.add_argument(
        "--no-group",
        action="store_true",
        help="Keep 1:1 SRT blocks instead of grouping into 3-8s visual beats",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
