# Hinglish MP3 to Roman Hindi SRT

Lightweight FastAPI + CLI tool that converts Hinglish (Hindi + English) `.mp3` voiceovers for YouTube and Instagram Reels into time-synced, WhatsApp-style Roman Hindi `.srt` subtitles using external Whisper + LLM APIs (Groq or OpenAI)—with zero local model downloads.

## Project Structure

```
mp3-to-.srt/
├── app/
│   ├── __init__.py
│   ├── config.py          # .env configuration (Groq / OpenAI providers & models)
│   ├── models.py          # Pydantic schemas for segments, words, and SRT cues
│   ├── transcription.py   # Whisper API client with Hinglish context hint
│   ├── transliteration.py # 1:1 WhatsApp-style Roman Hindi LLM converter
│   ├── srt.py             # HH:MM:SS,mmm formatter, splitting & overlap guards
│   ├── srt_parser.py      # .srt parser & 3-8s visual beat grouping
│   ├── visual_director.py # LLM After Effects visual direction + MD/CSV export
│   └── main.py            # FastAPI server, validation, and API endpoints
├── static/
│   └── index.html         # 2-tab UI: MP3->SRT & SRT->After Effects Visual Plan
├── tests/
│   ├── test_srt.py
│   ├── test_srt_parser.py
│   ├── test_transliteration.py
│   ├── test_visual_director.py
│   └── test_api.py
├── cli.py                 # CLI runner for direct .mp3 -> .srt conversion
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
   Open `http://127.0.0.1:8000` in your browser to upload an `.mp3`, preview the Roman Hindi `.srt`, and download it.

   Or call the API directly with `curl`:
   ```bash
   # 1. MP3 -> Roman Hindi .SRT
   curl -X POST http://127.0.0.1:8000/api/generate-srt \
     -F "file=@voiceover.mp3" \
     -F "max_chars=42" \
     -F "max_words=7" \
     -o voiceover.srt

   # 2. .SRT -> After Effects Visual Edit Sheet (.md or .csv or .json)
   curl -X POST http://127.0.0.1:8000/api/visual-suggestions \
     -F "file=@voiceover.srt" \
     -F "group_beats=true" \
     -F "output_format=md" \
     -o voiceover_visual_plan.md
   ```

4. **Run via CLI:**
   ```bash
   python cli.py path/to/voiceover.mp3
   ```

5. **Run Unit Tests:**
   ```bash
   pytest -v
   ```

## Importing `.srt` into Adobe After Effects

1. Drag both your `.mp3` voiceover and the generated `.srt` file into the After Effects **Project** panel.
2. Add your `.mp3` to your composition timeline starting at `00:00:00:00`.
3. Depending on your After Effects workflow:
   - **After Effects 24+ / Essential Graphics / Premiere Pro:** Drag the `.srt` into Premiere Pro's timeline alongside the `.mp3` (or import via **Text > Captions > Import Captions from File**), style your caption track, or use a free `.srt` import script (like *pt_ImportSubtitles* or *Subtitles Import*) in After Effects to generate animated Text Layers synced to the exact `HH:MM:SS,mmm` timestamps.
   - Because all cues are strictly non-overlapping and clamped to positive durations, they align 1:1 with the `.mp3` waveform without frame-collision errors.
