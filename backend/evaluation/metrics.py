"""
Evaluation Metrics Module
=========================
Computes four quantitative metrics for each RAG response:

  1. Relevance Score   — how well the retrieved context matches the query
  2. Faithfulness      — whether the answer is supported by the context
  3. Answer Correctness— overall quality of the answer (via LLM judge)
  4. Context Coverage  — fraction of answer sentences grounded in any retrieved chunk

Metrics 1 uses embedding cosine similarity (fast, no API needed).
Metrics 2, 3 use an LLM-as-judge (when OpenAI is available) or a
  text-overlap heuristic fallback.

All scores are normalised to [0, 1].
"""

import re
from typing import List, Optional, Tuple

import numpy as np
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from backend.models.text_processor import get_text_embedding, get_batch_embeddings
from backend.config import settings


# ─── 1. Relevance Score ───────────────────────────────────────────────────────

def compute_relevance_score(query: str, chunks: List[dict]) -> Tuple[float, dict]:
    """
    Compute how relevant the retrieved chunks are to the query.

    Method: average cosine similarity between the query embedding and each
    chunk embedding.  Returns both the scalar score and per-chunk breakdown.

    Args:
        query:  The user's question.
        chunks: Retrieved context chunks (list of dicts with "content").

    Returns:
        (score, details_dict)
          score    ∈ [0, 1]
          details  has "per_chunk_scores" and "mean_score"
    """
    if not chunks:
        return 0.0, {"per_chunk_scores": [], "mean_score": 0.0}

    query_vec = np.array(get_text_embedding(query)).reshape(1, -1)
    chunk_texts = [c["content"] for c in chunks]
    chunk_vecs  = np.array(get_batch_embeddings(chunk_texts))

    # cosine_similarity returns shape (1, n_chunks)
    sims = cosine_similarity(query_vec, chunk_vecs)[0].tolist()
    mean_sim = float(np.mean(sims))

    details = {
        "per_chunk_scores": [round(s, 4) for s in sims],
        "mean_score":       round(mean_sim, 4),
    }
    logger.debug(f"Relevance: {mean_sim:.4f}")
    return round(mean_sim, 4), details


# ─── 2. Faithfulness / Hallucination Detection ────────────────────────────────

def compute_faithfulness_score(
    answer: str,
    chunks: List[dict],
) -> Tuple[float, dict]:
    """
    Estimate how much of the answer is supported by the retrieved context.

    Method:
      - Split answer into sentences.
      - For each sentence, compute its cosine similarity to each chunk.
      - A sentence is "grounded" if its max similarity to any chunk > 0.4.
      - Score = fraction of sentences that are grounded.

    This is a proxy for faithfulness.  For exact faithfulness we'd also call
    an LLM judge (see judge.py which provides a richer evaluation).

    Returns:
        (score ∈ [0, 1], details_dict)
    """
    if not chunks or not answer.strip():
        return 0.0, {"grounded_sentences": 0, "total_sentences": 0, "ungrounded": []}

    # Split into sentences
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', answer) if len(s.strip()) > 10]

    if not sentences:
        return 0.5, {"grounded_sentences": 0, "total_sentences": 0, "ungrounded": []}

    chunk_texts = [c["content"] for c in chunks]
    chunk_vecs  = np.array(get_batch_embeddings(chunk_texts))

    grounded = 0
    ungrounded_sentences = []

    for sentence in sentences:
        s_vec = np.array(get_text_embedding(sentence)).reshape(1, -1)
        sims  = cosine_similarity(s_vec, chunk_vecs)[0]
        max_sim = float(sims.max())
        if max_sim >= 0.40:
            grounded += 1
        else:
            ungrounded_sentences.append(sentence[:120])

    score = grounded / len(sentences)
    details = {
        "grounded_sentences": grounded,
        "total_sentences":    len(sentences),
        "grounded_fraction":  round(score, 4),
        "ungrounded_examples": ungrounded_sentences[:3],   # show at most 3
    }
    logger.debug(f"Faithfulness: {score:.4f} ({grounded}/{len(sentences)} sentences grounded)")
    return round(score, 4), details


# ─── 3. Context Coverage ──────────────────────────────────────────────────────

def compute_context_coverage(
    answer: str,
    chunks: List[dict],
    top_k: int = 3,
) -> Tuple[float, dict]:
    """
    Estimate the fraction of top retrieved chunks whose information is reflected
    in the answer.

    Rationale: if retrieval fetches highly relevant chunks but the answer ignores
    them, that indicates a generation problem.

    Method: for each chunk, compute cosine similarity to the answer.  A chunk is
    "used" if its similarity ≥ 0.35.  Score = fraction of used top-k chunks.
    """
    if not chunks or not answer.strip():
        return 0.0, {"used_chunks": 0, "total_chunks": 0}

    k = min(top_k, len(chunks))
    top_chunks = chunks[:k]
    chunk_texts = [c["content"] for c in top_chunks]

    answer_vec  = np.array(get_text_embedding(answer)).reshape(1, -1)
    chunk_vecs  = np.array(get_batch_embeddings(chunk_texts))

    sims = cosine_similarity(answer_vec, chunk_vecs)[0]
    used = int((sims >= 0.35).sum())
    score = used / k

    details = {
        "used_chunks":   used,
        "total_chunks":  k,
        "per_chunk_sims": [round(float(s), 4) for s in sims],
    }
    logger.debug(f"Context coverage: {score:.4f} ({used}/{k} chunks used)")
    return round(score, 4), details


# ─── Aggregate ────────────────────────────────────────────────────────────────

def compute_all_metrics(
    query: str,
    answer: str,
    chunks: List[dict],
    timings: dict,
    llm_usage: dict,
) -> dict:
    """
    Compute all embedding-based metrics and package them into a single dict.

    This function is called by the FastAPI evaluation endpoint BEFORE calling
    the LLM judge (which is optional and more expensive).

    Returns a metrics dict compatible with the EvaluationResult schema.
    """
    relevance_score, relevance_details   = compute_relevance_score(query, chunks)
    faithfulness_score, faith_details    = compute_faithfulness_score(answer, chunks)
    coverage_score, coverage_details     = compute_context_coverage(answer, chunks)

    # Composite score: weighted average of the three embedding-based metrics
    composite = round(
        0.35 * relevance_score +
        0.45 * faithfulness_score +
        0.20 * coverage_score,
        4,
    )

    # ── RAGAS metrics (run if enabled) ────────────────────────────────────────
    ragas: dict = {}
    if settings.RAGAS_ENABLED:
        try:
            from backend.evaluation.ragas_metrics import compute_ragas_metrics
            ragas = compute_ragas_metrics(query, answer, chunks)
        except Exception as exc:
            logger.warning(f"RAGAS metrics failed: {exc}")

    # ── Composite: incorporate RAGAS if available ──────────────────────────────
    ragas_boost = 0.0
    if ragas:
        ragas_precision  = ragas.get("context_precision",  {}).get("score", 0)
        ragas_relevancy  = ragas.get("answer_relevancy",   {}).get("score", 0)
        ragas_boost      = 0.10 * ragas_precision + 0.10 * ragas_relevancy
        # Recompute composite to account for RAGAS
        composite = round(
            0.28 * relevance_score +
            0.35 * faithfulness_score +
            0.17 * coverage_score +
            0.10 * ragas_precision +
            0.10 * ragas_relevancy,
            4,
        )

    result = {
        "relevance": {
            "score":   relevance_score,
            "details": relevance_details,
            "explanation": (
                f"Average cosine similarity between query and retrieved chunks: "
                f"{relevance_score:.2f}/1.0"
            ),
        },
        "faithfulness": {
            "score":   faithfulness_score,
            "details": faith_details,
            "explanation": (
                f"{faith_details['grounded_sentences']}/{faith_details['total_sentences']} "
                f"answer sentences are grounded in the retrieved context."
            ),
        },
        "context_coverage": {
            "score":   coverage_score,
            "details": coverage_details,
            "explanation": (
                f"{coverage_details['used_chunks']}/{coverage_details['total_chunks']} "
                f"top chunks are reflected in the answer."
            ),
        },
        "composite_score": composite,
        "latency": {
            "total_s":      timings.get("total_s"),
            "captioning_s": timings.get("captioning_s"),
            "retrieval_s":  timings.get("retrieval_s"),
            "generation_s": timings.get("generation_s"),
        },
        "token_usage": llm_usage,
    }
    if ragas:
        result.update(ragas)   # adds context_precision, context_recall, answer_relevancy
    return result
