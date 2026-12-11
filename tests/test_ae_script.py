"""Tests for Adobe After Effects ExtendScript (.jsx) generation."""

from app.ae_script import generate_ae_captions_jsx, generate_ae_markers_jsx
from app.models import SubtitleCue, VisualSuggestion


def test_ae_captions_jsx_es3_compatible_and_safe_escaping() -> None:
    cues = [
        SubtitleCue(index=1, start=0.4, end=2.0, text='Yaar "video" edit karna hai'),
        SubtitleCue(index=2, start=2.0, end=4.0, text="Bilkul mast"),
    ]
    jsx = generate_ae_captions_jsx(cues, comp_name="Reel_Captions")

    assert "app.beginUndoGroup" in jsx
    assert "app.endUndoGroup" in jsx
    assert "KeyframeInterpolationType.HOLD" in jsx
    # Cue 1 ends at 2.0 and Cue 2 starts at 2.0 -> should not insert redundant blank keyframe
    assert "clear: false" in jsx
    assert "clear: true" in jsx
    assert r'Yaar \"video\" edit karna hai' in jsx
    # ES3 compatibility: no let/const/JSON.parse
    assert "JSON.parse" not in jsx
    assert "\n  const " not in jsx


def test_ae_markers_jsx_contains_beats_and_style_guide() -> None:
    suggestions = [
        VisualSuggestion(
            beat_id=1,
            start_ts="00:00:00,400",
            end_ts="00:00:04,000",
            duration_sec=3.6,
            spoken_text="Doston video start karte hain",
            primary_visual="Studio desk shot",
            ae_execution="Scale 100->108 Easy Ease",
            on_screen_graphic="Top title",
            pacing_note="Fast hook",
            sfx_cue="Whoosh + pop",
            gemini_scene_prompt="Clean studio desk, 9:16, no text",
        )
    ]
    jsx = generate_ae_markers_jsx(suggestions, style_guide="Warm cinematic neon")

    assert "AE Visual Beat Guide" in jsx
    assert "Warm cinematic neon" in jsx
    assert "MarkerValue" in jsx
    assert "Whoosh + pop" in jsx
    assert "start: 0.400, duration: 3.600" in jsx
