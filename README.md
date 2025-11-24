# Rubric-Based Transcript Scoring Tool

This project implements the Nirmaan AI case-study solution: paste a transcript (self-introduction) and receive an overall rubric-based score (0–100) plus per-criterion feedback. The tool blends rule-based checks, semantic similarity, and rubric weights, then surfaces detailed diagnostics for each criterion.

## Architecture Overview

- `backend/` – FastAPI app serving both the JSON API (`/api/score`, `/api/health`) and the static frontend. The scorer (`backend/app/scoring.py`) loads `data/rubric_config.json`, runs rule-based metrics (keyword coverage, speech rate, filler words, etc.), computes semantic similarity with sentence-transformer embeddings, and aggregates weighted scores exactly as defined in the Excel rubric.
- `frontend/` – Lightweight HTML/CSS/JS UI. Users paste a transcript, optionally provide duration (seconds), and view the detailed results cards. It calls the backend via `/api/score`.
- `data/rubric_config.json` – Contains weights, keyword definitions, thresholds, filler-word lists, etc. Updating this JSON file adjusts scoring logic without touching code.

## Getting Started (Windows instructions)

```powershell
git clone <repo>
cd nirmaanai-case_study

cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# optional: disable grammar scoring entirely
$env:LANGUAGE_TOOL_MODE = "off"

uvicorn app.main:app --reload --port 8000
```

Now open `http://127.0.0.1:8000/` to use the UI. The same server also exposes:

- Swagger docs: `http://127.0.0.1:8000/docs`
- Health check: `GET /api/health`
- Scoring endpoint: `POST /api/score`

### Example `POST /api/score`

```json
{
  "transcript": "Hello everyone, myself Muskan...",
  "duration_seconds": 52,
  "transcript_name": "Sample"
}
```

Response fields include `overall_score`, `words`, `estimated_wpm`, and `criteria` (array of per-criterion objects with `rule_score`, `semantic_score`, `final_score`, and textual feedback).



## Known Limitations

- Grammar scoring uses the public LanguageTool API by default; heavy use may require hosting your own LanguageTool server or disabling grammar scoring.
- Semantic similarity is informational; final weighted scores strictly follow the rubric to match the provided sample results.


