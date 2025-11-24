"""Pydantic models and helper dataclasses used by the scoring service."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    """Incoming payload from the UI."""

    transcript: str = Field(..., min_length=10, description="Raw transcript text.")
    duration_seconds: Optional[float] = Field(
        None,
        gt=0,
        description="Optional spoken duration in seconds for computing WPM.",
    )
    transcript_name: Optional[str] = Field(
        None, description="Optional label to echo back in the response."
    )


class CriterionScore(BaseModel):
    """Per-criterion feedback payload."""

    id: str
    group: str
    metric: str
    weight: float
    rule_score: float
    semantic_score: float
    final_score: float
    feedback: str
    details: dict


class ScoreResponse(BaseModel):
    """Envelope returned to consumers."""

    transcript_name: Optional[str]
    words: int
    sentences: int
    estimated_wpm: float
    overall_score: float
    criteria: List[CriterionScore]

