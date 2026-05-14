"""
Experiment Logger Module
========================
Persists every query + result to a JSON file using TinyDB.
This provides a lightweight experiment log that can be:
  - Browsed in the Streamlit UI (history tab).
  - Exported for offline analysis.
  - Used as a mini benchmark dataset.

Schema of each experiment record:
  {
    "id":           <str uuid>,
    "timestamp":    <ISO 8601 string>,
    "query":        <str>,
    "image_caption":<str | null>,
    "model":        <str>,
    "answer":       <str>,
    "retrieved_count": <int>,
    "evaluation": {
      "relevance":         <float 0-1>,
      "faithfulness":      <float 0-1>,
      "context_coverage":  <float 0-1>,
      "composite_score":   <float 0-1>,
      "llm_faithfulness":  <float 0-10 | null>,
      "llm_quality":       <float 0-10 | null>,
      "total_latency_s":   <float>,
    },
    "tags": [<str>, ...]   # for grouping experiments
  }
"""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from loguru import logger
from tinydb import TinyDB, Query

from backend.config import settings


# ─── DB initialisation ────────────────────────────────────────────────────────

_db: Optional[TinyDB] = None


def _get_db() -> TinyDB:
    """Return (or initialise) the TinyDB instance."""
    global _db
    if _db is None:
        log_path = Path(settings.EXPERIMENT_LOG_PATH)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _db = TinyDB(str(log_path), sort_keys=True, indent=2)
        logger.info(f"Experiment log at: {log_path}")
    return _db


# ─── Public API ───────────────────────────────────────────────────────────────

def log_experiment(
    query: str,
    answer: str,
    metrics: dict,
    image_caption: Optional[str] = None,
    model: str = "unknown",
    retrieved_count: int = 0,
    tags: Optional[List[str]] = None,
) -> str:
    """
    Save an experiment record and return its ID.

    Args:
        query:           User question.
        answer:          Generated answer.
        metrics:         Output of compute_all_metrics() (optionally augmented with judge results).
        image_caption:   Image caption if an image was uploaded.
        model:           Model name used for generation.
        retrieved_count: Number of chunks retrieved.
        tags:            Optional list of string tags (e.g. ["safety", "benchmark"]).

    Returns:
        UUID string identifying this experiment.
    """
    db   = _get_db()
    exp_id = str(uuid.uuid4())

    # Flatten nested metric values for easy querying
    eval_flat = {
        "relevance":        metrics.get("relevance", {}).get("score"),
        "faithfulness":     metrics.get("faithfulness", {}).get("score"),
        "context_coverage": metrics.get("context_coverage", {}).get("score"),
        "composite_score":  metrics.get("composite_score"),
        "total_latency_s":  metrics.get("latency", {}).get("total_s"),
    }

    # Include LLM judge scores if present
    if "llm_judge" in metrics:
        judge = metrics["llm_judge"]
        eval_flat["llm_faithfulness_score"] = judge.get("faithfulness_score")
        eval_flat["llm_quality_score"]      = judge.get("overall_score")

    record = {
        "id":             exp_id,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "query":          query,
        "image_caption":  image_caption,
        "model":          model,
        "answer":         answer,
        "retrieved_count": retrieved_count,
        "evaluation":     eval_flat,
        "tags":           tags or [],
    }

    db.insert(record)
    logger.info(f"Logged experiment {exp_id} | composite={eval_flat['composite_score']}")
    return exp_id


def get_all_experiments(limit: int = 100) -> List[dict]:
    """Return recent experiments (newest first, up to `limit`)."""
    db      = _get_db()
    records = db.all()
    sorted_records = sorted(records, key=lambda r: r.get("timestamp", ""), reverse=True)
    return sorted_records[:limit]


def get_experiment_by_id(exp_id: str) -> Optional[dict]:
    """Fetch a single experiment by UUID."""
    db  = _get_db()
    Exp = Query()
    results = db.search(Exp.id == exp_id)
    return results[0] if results else None


def clear_experiments() -> int:
    """Delete all experiment records. Returns count deleted."""
    db    = _get_db()
    count = len(db.all())
    db.truncate()
    logger.warning(f"Cleared {count} experiment records")
    return count
