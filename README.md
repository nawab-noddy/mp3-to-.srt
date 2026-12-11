# Hinglish Voiceover Studio (MP3 → Roman Hindi SRT & After Effects Plan)

Lightweight FastAPI + CLI studio that converts Hinglish (Hindi + English) `.mp3` voiceovers for YouTube and Instagram Reels into time-synced, WhatsApp-style Roman Hindi `.srt` subtitles, native **Adobe After Effects ExtendScript (`.jsx`)** importers, and Gemini-ready visual edit sheets—using external Whisper + LLM APIs (Groq or OpenAI) with zero local model downloads.

## Project Structure

```
mp3-to-.srt/
├── app/
│   ├── __init__.py
│   ├── config.py          # .env configuration (Groq / OpenAI providers & models)
│   ├── models.py          # Pydantic schemas for segments, cues, beats & visual plans
│   ├── llm_client.py      # Shared async OpenAI/Groq JSON client with retry & backoff
│   ├── transcription.py   # Whisper API client with Hinglish prompt & word fallback
│   ├── transliteration.py # Concurrent 1:1 WhatsApp-style Roman Hindi LLM converter
│   ├── srt.py             # HH:MM:SS,mmm formatter, presets, orphan-word rebalance & guards
│   ├── srt_parser.py      # .srt parser & 3-8s visual beat grouping
│   ├── visual_director.py # Cohesive style-locked AE direction + Gemini prompts + MD/CSV
│   ├── ae_script.py       # ES3 After Effects .jsx generators (captions & beat markers)
│   └── main.py            # FastAPI server, validation, and API endpoints
├── static/
│   └── index.html         # 2-tab Studio UI with audio preview, inline SRT editor & exports
├── tests/
│   ├── test_ae_script.py
│   ├── test_api.py
│   ├── test_srt.py
│   ├── test_srt_parser.py
│   ├── test_transliteration.py
│   └── test_visual_director.py
├── cli.py                 # CLI runner (.mp3 -> .srt / .jsx / visual plan, or .srt -> plan)
├── .env.example
├── requirements.txt
└── README.md
```

## Setup & Run

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure API keys:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `GROQ_API_KEY` (default, fast & free-tier friendly) or `OPENAI_API_KEY` (set `STT_PROVIDER=openai` and `LLM_PROVIDER=openai`).

3. **Run the Web App & API:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser to:
   - Upload & preview your `.mp3` voiceover, pick a caption preset (`Reels` or `YouTube`), edit generated Roman Hindi captions inline, download `.srt` or **AE Captions (`.jsx`)**, and send captions straight to Tab 2 with one click.
   - Generate a style-locked **After Effects Visual Plan** with per-beat **Gemini Scene Prompts**, `SFX` cues, filterable timeline cards, and downloads for `.md`, `.csv`, `.json`, and **AE Markers (`.jsx`)**.

   Or call the API directly with `curl`:
   ```bash
   # 1. MP3 -> Roman Hindi .SRT (with Reels preset)
   curl -X POST http://127.0.0.1:8000/api/generate-srt \
     -F "file=@voiceover.mp3" \
     -F "preset=reels" \
     -o voiceover.srt

   # 2. .SRT -> After Effects Visual Edit Sheet + Gemini Scene Prompts (.md, .csv, .json, or .jsx)
   curl -X POST http://127.0.0.1:8000/api/visual-suggestions \
     -F "file=@voiceover.srt" \
     -F "group_beats=true" \
     -F "aspect_ratio=9:16" \
     -F "output_format=md" \
     -o voiceover_visual_plan.md
   ```

4. **Run via CLI:**
   ```bash
   # Basic .mp3 -> .srt
   python cli.py path/to/voiceover.mp3

   # Full Reels pipeline: .srt + AE .jsx scripts + Visual Plan (.md)
   python cli.py path/to/voiceover.mp3 --preset reels --visual-plan --ae-jsx --aspect-ratio 9:16

   # From an existing .srt -> Visual Plan (.md) + AE beat markers (.jsx)
   python cli.py path/to/voiceover.srt --ae-jsx --aspect-ratio 9:16
   ```

5. **Run Unit Tests:**
   ```bash
   pytest -v
   ```

## Importing into Adobe After Effects

### Option A: Native One-Click ExtendScript (`.jsx`) — Recommended
1. Open your composition in Adobe After Effects with your `.mp3` placed at `00:00:00:00`.
2. Download **`*_captions.jsx`** (from Tab 1 or `--ae-jsx`) and/or **`*_markers.jsx`** (from Tab 2).
3. In After Effects, go to **File → Scripts → Run Script File...** and select the `.jsx` file:
   - `*_captions.jsx` creates a styled `Roman Hindi Captions` Text Layer with hold keyframes at every exact cue timestamp.
   - `*_markers.jsx` adds duration-accurate Beat Markers (with spoken text, B-roll, AE execution, and SFX cues) directly onto your timeline.

### Option B: Standard `.srt` Import
1. Drag both your `.mp3` voiceover and the generated `.srt` file into the After Effects **Project** panel (or import via Premiere Pro **Text > Captions > Import Captions from File**).
2. Because all cues are strictly non-overlapping and clamped to positive durations, they align 1:1 with the `.mp3` waveform without frame-collision errors.
