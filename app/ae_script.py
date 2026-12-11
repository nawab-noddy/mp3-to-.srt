"""Adobe After Effects ExtendScript (.jsx) generators for captions and beat markers.

All emitted JavaScript targets ES3 (var, for-loops, native literals) so scripts
run cleanly across every Adobe After Effects version without JSON/ES6 errors.
"""

import json

from app.models import SubtitleCue, VisualSuggestion
from app.srt_parser import parse_srt_timestamp


def _js_string(value: str) -> str:
    """Safely encode a Python string as an ES3 double-quoted JavaScript string."""
    # Escape unicode line separators that break JS literals
    encoded = json.dumps(value, ensure_ascii=False)
    return encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def generate_ae_captions_jsx(
    cues: list[SubtitleCue],
    comp_name: str = "Hinglish_Captions",
) -> str:
    """Generate an After Effects .jsx script that builds a timed Source Text caption layer."""
    cue_entries: list[str] = []
    max_end = 10.0
    for idx, cue in enumerate(cues):
        next_start = cues[idx + 1].start if idx + 1 < len(cues) else None
        clear_at_end = next_start is None or (next_start - cue.end) > 0.03
        max_end = max(max_end, cue.end + 1.0)
        cue_entries.append(
            "    {start: "
            + f"{cue.start:.3f}"
            + ", end: "
            + f"{cue.end:.3f}"
            + ", clear: "
            + ("true" if clear_at_end else "false")
            + ", text: "
            + _js_string(cue.text)
            + "}"
        )

    cues_js = "[\n" + ",\n".join(cue_entries) + "\n  ]"
    safe_comp = _js_string(comp_name)

    return f"""// Auto-generated Roman Hindi Captions Script for Adobe After Effects
// Usage: File > Scripts > Run Script File...
(function () {{
  if (!app.project) {{
    app.newProject();
  }}

  var cues = {cues_js};
  if (cues.length === 0) {{
    alert("No subtitle cues to import.");
    return;
  }}

  app.beginUndoGroup("Import Roman Hindi Captions");
  try {{
    var comp = app.project.activeItem;
    if (!(comp instanceof CompItem)) {{
      comp = app.project.items.addComp({safe_comp}, 1080, 1920, 1.0, {max_end:.3f}, 30);
      comp.openInViewer();
    }}

    var textLayer = comp.layers.addText("");
    textLayer.name = "Roman Hindi Captions";

    var textProp = textLayer.property("Source Text");
    var baseDoc = textProp.value;
    baseDoc.fontSize = Math.round(comp.height * 0.034);
    baseDoc.fillColor = [1, 1, 1];
    baseDoc.strokeColor = [0, 0, 0];
    baseDoc.strokeWidth = 6;
    baseDoc.applyStroke = true;
    baseDoc.strokeOverFill = false;
    baseDoc.justification = ParagraphJustification.CENTER_JUSTIFY;
    textProp.setValue(baseDoc);

    textLayer.property("Position").setValue([comp.width / 2, comp.height * 0.80]);

    for (var i = 0; i < cues.length; i++) {{
      var c = cues[i];
      var doc = textProp.value;
      doc.text = c.text;
      textProp.setValueAtTime(c.start, doc);
      if (c.clear) {{
        var emptyDoc = textProp.value;
        emptyDoc.text = "";
        textProp.setValueAtTime(c.end, emptyDoc);
      }}
    }}

    for (var k = 1; k <= textProp.numKeys; k++) {{
      textProp.setInterpolationTypeAtKey(k, KeyframeInterpolationType.HOLD, KeyframeInterpolationType.HOLD);
    }}

    alert("Imported " + cues.length + " Roman Hindi caption keyframes into '" + comp.name + "'.");
  }} finally {{
    app.endUndoGroup();
  }}
}})();
"""


def generate_ae_markers_jsx(
    suggestions: list[VisualSuggestion],
    style_guide: str = "",
    comp_name: str = "Hinglish_Visual_Edit",
) -> str:
    """Generate an After Effects .jsx script that adds timestamped Visual Beat markers."""
    beat_entries: list[str] = []
    max_end = 10.0

    for s in suggestions:
        start_sec = parse_srt_timestamp(s.start_ts)
        end_sec = parse_srt_timestamp(s.end_ts)
        dur_sec = max(0.25, end_sec - start_sec)
        max_end = max(max_end, end_sec + 1.0)
        comment_parts = [
            f"Beat {s.beat_id} ({s.pacing_note})",
            f"VO: {s.spoken_text}",
            f"Visual: {s.primary_visual}",
            f"AE: {s.ae_execution}",
        ]
        if s.on_screen_graphic:
            comment_parts.append(f"Graphic: {s.on_screen_graphic}")
        if s.sfx_cue:
            comment_parts.append(f"SFX: {s.sfx_cue}")

        beat_entries.append(
            "    {id: "
            + str(s.beat_id)
            + ", start: "
            + f"{start_sec:.3f}"
            + ", duration: "
            + f"{dur_sec:.3f}"
            + ", label: "
            + _js_string(f"Beat {s.beat_id}: {s.pacing_note}")
            + ", comment: "
            + _js_string("\n".join(comment_parts))
            + "}"
        )

    beats_js = "[\n" + ",\n".join(beat_entries) + "\n  ]"
    safe_comp = _js_string(comp_name)
    safe_style = _js_string(style_guide or "Consistent creator edit")

    return f"""// Auto-generated Visual Beat Markers Script for Adobe After Effects
// Usage: File > Scripts > Run Script File...
(function () {{
  if (!app.project) {{
    app.newProject();
  }}

  var beats = {beats_js};
  var styleGuide = {safe_style};
  if (beats.length === 0) {{
    alert("No visual beats to import.");
    return;
  }}

  app.beginUndoGroup("Import Visual Beat Markers");
  try {{
    var comp = app.project.activeItem;
    if (!(comp instanceof CompItem)) {{
      comp = app.project.items.addComp({safe_comp}, 1080, 1920, 1.0, {max_end:.3f}, 30);
      comp.openInViewer();
    }}

    var guideNull = comp.layers.addNull();
    guideNull.name = "AE Visual Beat Guide";
    guideNull.guideLayer = true;
    guideNull.comment = "Style Guide: " + styleGuide;

    var layerMarkers = guideNull.property("Marker");
    var compMarkers = comp.markerProperty ? comp.markerProperty : null;

    for (var i = 0; i < beats.length; i++) {{
      var b = beats[i];
      var mv = new MarkerValue(b.comment);
      mv.duration = b.duration;
      mv.chapter = b.label;
      layerMarkers.setValueAtTime(b.start, mv);
      if (compMarkers) {{
        var cmv = new MarkerValue(b.label);
        cmv.duration = b.duration;
        compMarkers.setValueAtTime(b.start, cmv);
      }}
    }}

    alert("Added " + beats.length + " visual beat markers to '" + comp.name + "'.");
  }} finally {{
    app.endUndoGroup();
  }}
}})();
"""
