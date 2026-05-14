"""
Cross-Encoder Re-Ranker
========================
The retrieval pipeline uses a bi-encoder (sentence-transformer) to generate
dense embeddings. Bi-encoders are fast but approximate — they encode query
and passage INDEPENDENTLY and then compare vectors.

A cross-encoder encodes the (query, passage) PAIR jointly, giving it full
attention over both at once. This produces much more accurate relevance scores
but is too slow to run over an entire corpus.

Pipeline:
  Bi-encoder → retrieve top-20 candidates → cross-encoder re-ranks → return top-k

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - ~22M params, runs fast on CPU (~100ms for 20 pairs)
  - Trained on MS MARCO passage re-ranking
  - Outputs a logit (higher = more relevant); no explicit [0,1] range
"""

from functools import lru_cache
from typing import List

from loguru import logger


@lru_cache(maxsize=1)
def _load_cross_encoder():
    """Load and cache the cross-encoder model (loaded once, shared across requests)."""
    from sentence_transformers import CrossEncoder
    from backend.config import settings

    logger.info(f"Loading cross-encoder: {settings.RERANKER_MODEL}")
    model = CrossEncoder(settings.RERANKER_MODEL, max_length=512)
    logger.info("Cross-encoder ready")
    return model


def rerank(query: str, chunks: List[dict], top_k: int) -> List[dict]:
    """
    Re-rank candidate chunks using cross-encoder joint scoring.

    Args:
        query:  The user's original query (NOT the HyDE passage — we want to
                rank by relevance to the actual question).
        chunks: Candidate chunks from bi-encoder + fusion (typically 15-20).
        top_k:  Final number of chunks to return.

    Returns:
        top_k chunks sorted by cross-encoder score (descending).
        Each chunk gains a "rerank_score" field.
    """
    if not chunks:
        return []

    try:
        model = _load_cross_encoder()
    except Exception as exc:
        logger.warning(f"Cross-encoder unavailable: {exc} — skipping re-ranking")
        return chunks[:top_k]

    # Build (query, passage) pairs for joint encoding
    pairs = [(query, chunk["content"]) for chunk in chunks]

    try:
        scores = model.predict(pairs)
    except Exception as exc:
        logger.warning(f"Cross-encoder prediction failed: {exc}")
        return chunks[:top_k]

    # Attach scores
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = round(float(score), 4)

    reranked = sorted(chunks, key=lambda c: c.get("rerank_score", 0), reverse=True)

    logger.debug(
        f"Re-ranked {len(chunks)} → top-{top_k} | "
        f"scores: {reranked[0]['rerank_score']:.3f} … {reranked[-1]['rerank_score']:.3f}"
        if reranked else "empty"
    )
    return reranked[:top_k]
