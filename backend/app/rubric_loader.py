"""Utility helpers for loading and accessing rubric configuration."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RUBRIC_PATH = BASE_DIR / "data" / "rubric_config.json"


def _resolve_path(path: str | os.PathLike[str] | None) -> Path:
    candidate = Path(path) if path else Path(os.getenv("RUBRIC_PATH", DEFAULT_RUBRIC_PATH))
    if not candidate.exists():
        raise FileNotFoundError(f"Rubric configuration not found at {candidate}")
    return candidate


@lru_cache
def load_rubric_config(path: str | os.PathLike[str] | None = None) -> Dict[str, Any]:
    rubric_path = _resolve_path(path)
    with rubric_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)

