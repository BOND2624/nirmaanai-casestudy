"""FastAPI entry-point for the rubric scoring service."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .models import ScoreRequest, ScoreResponse
from .scoring import RubricScorer

API_PREFIX = "/api"
BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Rubric Scoring API",
    version="1.0.0",
    description="Scores self-introduction transcripts using rule-based + NLP methods.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

scorer = RubricScorer()


@app.get(f"{API_PREFIX}/health")
def health() -> dict:
    return {"status": "ok"}


@app.post(f"{API_PREFIX}/score", response_model=ScoreResponse)
def score_transcript(payload: ScoreRequest) -> ScoreResponse:
    if not payload.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript is required.")

    criteria, meta = scorer.score(payload.transcript, payload.duration_seconds)
    overall = round(sum(item.final_score for item in criteria), 2)
    return ScoreResponse(
        transcript_name=payload.transcript_name,
        words=meta["words"],
        sentences=meta["sentences"],
        estimated_wpm=meta["estimated_wpm"],
        overall_score=overall,
        criteria=criteria,
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

