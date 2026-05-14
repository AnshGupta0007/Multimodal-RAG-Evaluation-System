"""
Advanced RAG Pipeline
=====================
Orchestrates the complete Retrieve-Augment-Generate-Evaluate flow:

  1. (Optional) Semantic cache check  — return immediately on hit
  2. (Optional) Image captioning      — BLIP
  3. Advanced retrieval               — HyDE + multi-query + BM25 + RRF + rerank + MMR + compress
  4. Answer generation                — with conversation history injection
  5. Cache store                      — save result for future cache hits
  6. Return structured result         — includes retrieval_trace for pipeline viz

Conversation memory is maintained per session_id (UUID string).
"""

import time
from typing import Optional, AsyncGenerator

from loguru import logger

from backend.models.image_processor import generate_caption, generate_caption_gpt4v, load_image_from_bytes
from backend.models.llm_handler import generate_answer
from backend.rag.retriever import retrieve
from backend.rag.semantic_cache import check_cache, store_in_cache
from backend.rag.conversation_memory import add_turn, get_history
from backend.config import settings


def run_rag_pipeline(
    query: str,
    image_bytes: Optional[bytes] = None,
    top_k: Optional[int] = None,
    model_override: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict:
    """
    Execute the full advanced multimodal RAG pipeline.

    Args:
        query:          User's question.
        image_bytes:    Raw image bytes (optional).
        top_k:          Override number of retrieved chunks.
        model_override: Override LLM model name.
        session_id:     Conversation session ID for multi-turn support.

    Returns:
        Result dict with:
          query, image_caption, retrieved_chunks, retrieval_scores,
          answer, llm_usage, timings, retrieval_trace, cache_hit, session_id
    """
    timings: dict = {}
    t0 = time.perf_counter()

    # ── Step 1: Semantic cache check ──────────────────────────────────────────
    cache_hit   = False
    cache_score = 0.0
    if settings.SEMANTIC_CACHE_ENABLED:
        t = time.perf_counter()
        cached_result, cache_score = check_cache(query)
        timings["cache_check_s"] = round(time.perf_counter() - t, 3)
        if cached_result is not None:
            cached_result["cache_hit"]   = True
            cached_result["cache_score"] = round(cache_score, 4)
            cached_result["timings"]["total_s"] = round(time.perf_counter() - t0, 3)
            logger.info(f"Returning cached result (similarity={cache_score:.4f})")
            return cached_result

    # ── Step 2: Image captioning ───────────────────────────────────────────────
    image_caption: Optional[str] = None
    if image_bytes:
        t = time.perf_counter()
        try:
            image = load_image_from_bytes(image_bytes)
            if settings.USE_GPT4_VISION and settings.openai_available:
                image_caption = generate_caption_gpt4v(image, query=query)
            else:
                # Query-guided BLIP: conditional text focuses BLIP on relevant details
                image_caption = generate_caption(image, conditional_text=query)
            logger.info(f"Caption: {image_caption!r}")
        except Exception as exc:
            logger.error(f"Image captioning failed: {exc}")
        timings["captioning_s"] = round(time.perf_counter() - t, 3)

    # ── Step 3: Advanced retrieval ────────────────────────────────────────────
    t = time.perf_counter()
    retrieved_chunks, retrieval_scores, retrieval_trace = retrieve(
        query=query,
        image_caption=image_caption,
        top_k=top_k,
        session_id=session_id,
    )
    timings["retrieval_s"] = round(time.perf_counter() - t, 3)
    # Merge retrieval sub-timings
    timings.update({f"ret_{k}": v for k, v in retrieval_trace.get("timings", {}).items()})

    # ── Step 4: Load conversation history ─────────────────────────────────────
    history = get_history(session_id) if session_id else []

    # ── Step 5: Answer generation ─────────────────────────────────────────────
    t = time.perf_counter()
    answer, llm_usage = generate_answer(
        question=query,
        chunks=retrieved_chunks,
        image_caption=image_caption,
        model_override=model_override,
        history=history,
    )
    timings["generation_s"] = round(time.perf_counter() - t, 3)
    timings["total_s"]      = round(time.perf_counter() - t0, 3)

    logger.info(
        f"Pipeline complete in {timings['total_s']}s | "
        f"ret={timings['retrieval_s']}s | gen={timings['generation_s']}s | "
        f"chunks={len(retrieved_chunks)}"
    )

    # ── Step 6: Update conversation memory ────────────────────────────────────
    if session_id:
        add_turn(session_id, "user",      query)
        add_turn(session_id, "assistant", answer)

    result = {
        "query":             query,
        "image_caption":     image_caption,
        "retrieved_chunks":  retrieved_chunks,
        "retrieval_scores":  retrieval_scores,
        "answer":            answer,
        "llm_usage":         llm_usage,
        "timings":           timings,
        "retrieval_trace":   retrieval_trace,
        "cache_hit":         False,
        "session_id":        session_id,
    }

    # ── Step 7: Store in semantic cache ───────────────────────────────────────
    if settings.SEMANTIC_CACHE_ENABLED:
        store_in_cache(query, result)

    return result
