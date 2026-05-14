"""
Advanced Retriever
==================
Orchestrates the full advanced retrieval pipeline:

  1. Semantic cache check        — return immediately if hit
  2. Query condensation          — resolve follow-ups with conversation history
  3. HyDE                        — generate hypothetical answer for better retrieval
  4. Multi-query expansion       — generate N query variations
  5. Hybrid retrieval            — dense (ChromaDB) + sparse (BM25) for each query
  6. Reciprocal Rank Fusion      — merge all result lists into one ranking
  7. Cross-encoder re-ranking    — joint (query, passage) scoring
  8. MMR diversity selection     — remove near-duplicate chunks
  9. Contextual compression      — extract only relevant sentences

Each step is controlled by feature flags in config.py and can be toggled
independently.  The function returns both the final chunks and a detailed
`retrieval_trace` dict with per-step timing and counts (used for pipeline viz).
"""

import time
from typing import List, Optional, Tuple

from loguru import logger

from backend.config import settings
from backend.models.text_processor import get_text_embedding
from backend.rag.document_store import query_similar


# ─── Lazy imports for optional modules ───────────────────────────────────────
# These are imported inside the function to allow server startup even if a
# module fails to import (e.g. rank-bm25 not installed yet).


def retrieve(
    query: str,
    image_caption: Optional[str] = None,
    top_k: Optional[int] = None,
    session_id: Optional[str] = None,
) -> Tuple[List[dict], List[float], dict]:
    """
    Execute the full advanced retrieval pipeline.

    Args:
        query:         User's natural-language question.
        image_caption: Caption for the uploaded image (used as extra query).
        top_k:         Final number of chunks to return.
        session_id:    Conversation session ID for history-aware condensation.

    Returns:
        Tuple of:
          - chunks:          Final retrieved chunks (list of dicts).
          - scores:          Similarity scores for each chunk.
          - retrieval_trace: Per-step metadata dict for pipeline visualisation.
    """
    k = top_k or settings.TOP_K_RETRIEVAL
    candidates = settings.TOP_K_CANDIDATES   # larger initial pool for re-ranking

    trace: dict = {"steps": [], "timings": {}}
    t0 = time.perf_counter()

    # ── Step 1: Query condensation (multi-turn) ────────────────────────────────
    effective_query = query
    if session_id:
        t = time.perf_counter()
        from backend.rag.conversation_memory import condense_query_with_history
        effective_query = condense_query_with_history(session_id, query)
        trace["timings"]["condense_s"] = round(time.perf_counter() - t, 3)
        trace["condensed_query"] = effective_query
        logger.debug(f"Effective query: {effective_query!r}")

    # ── Step 2: HyDE — hypothetical document generation ───────────────────────
    retrieval_texts = [effective_query]   # will embed all of these
    hyde_doc: Optional[str] = None
    if settings.HYDE_ENABLED:
        t = time.perf_counter()
        from backend.rag.hyde import generate_hypothetical_document
        hyde_doc = generate_hypothetical_document(effective_query)
        if hyde_doc:
            retrieval_texts.append(hyde_doc)
        trace["timings"]["hyde_s"] = round(time.perf_counter() - t, 3)
        trace["hyde_doc"] = hyde_doc

    # ── Step 3: Multi-query expansion ────────────────────────────────────────
    multi_queries: List[str] = []
    if settings.MULTI_QUERY_ENABLED:
        t = time.perf_counter()
        from backend.rag.multi_query import generate_query_variations
        multi_queries = generate_query_variations(effective_query, n=settings.MULTI_QUERY_COUNT)
        # Add variations to retrieval pool (avoid duplicating effective_query)
        retrieval_texts.extend([q for q in multi_queries[1:] if q not in retrieval_texts])
        trace["timings"]["multi_query_s"] = round(time.perf_counter() - t, 3)
        trace["multi_queries"] = multi_queries

    # Add image caption as an extra retrieval signal
    if image_caption:
        retrieval_texts.append(image_caption)

    logger.info(f"Retrieving with {len(retrieval_texts)} query texts")

    # ── Step 4: Dense retrieval for all query texts ───────────────────────────
    t = time.perf_counter()
    dense_result_lists = []
    for text in retrieval_texts:
        vec     = get_text_embedding(text)
        results = query_similar(vec, top_k=candidates)
        if results:
            weight = 0.6 if text == effective_query else 0.4
            dense_result_lists.append((results, weight))
    trace["timings"]["dense_s"]   = round(time.perf_counter() - t, 3)
    trace["dense_candidate_count"] = sum(len(r) for r, _ in dense_result_lists)

    # ── Step 5: BM25 sparse retrieval ────────────────────────────────────────
    bm25_results = []
    if settings.BM25_ENABLED:
        t = time.perf_counter()
        try:
            from backend.rag.bm25_store import query_bm25
            bm25_results = query_bm25(effective_query, top_k=candidates)
        except Exception as exc:
            logger.warning(f"BM25 failed: {exc}")
        trace["timings"]["bm25_s"]    = round(time.perf_counter() - t, 3)
        trace["bm25_candidate_count"] = len(bm25_results)

    # ── Step 6: Reciprocal Rank Fusion ────────────────────────────────────────
    t = time.perf_counter()
    from backend.rag.fusion import reciprocal_rank_fusion

    all_ranked_lists = list(dense_result_lists)
    if bm25_results:
        all_ranked_lists.append((bm25_results, 0.4))

    if all_ranked_lists:
        fused = reciprocal_rank_fusion(all_ranked_lists)
    else:
        fused = []
        logger.warning("No results from any retrieval method — is the DB empty?")

    trace["timings"]["fusion_s"]    = round(time.perf_counter() - t, 3)
    trace["fused_candidate_count"]  = len(fused)

    # ── Step 7: Cross-encoder re-ranking ─────────────────────────────────────
    if settings.RERANKER_ENABLED and len(fused) > k:
        t = time.perf_counter()
        try:
            from backend.rag.reranker import rerank
            fused = rerank(query=effective_query, chunks=fused, top_k=k * 3)
        except Exception as exc:
            logger.warning(f"Re-ranking failed: {exc}")
        trace["timings"]["rerank_s"]     = round(time.perf_counter() - t, 3)
        trace["reranked_count"]          = len(fused)

    # ── Step 8: MMR diversity selection ──────────────────────────────────────
    if settings.MMR_ENABLED and len(fused) > k:
        t = time.perf_counter()
        try:
            from backend.rag.mmr import select_with_mmr
            fused = select_with_mmr(query=effective_query, chunks=fused, top_k=k)
        except Exception as exc:
            logger.warning(f"MMR failed: {exc}")
            fused = fused[:k]
        trace["timings"]["mmr_s"]  = round(time.perf_counter() - t, 3)
    else:
        fused = fused[:k]

    # ── Step 9: Contextual compression ────────────────────────────────────────
    if settings.COMPRESSION_ENABLED and fused:
        t = time.perf_counter()
        try:
            from backend.rag.compressor import compress_chunks
            fused = compress_chunks(effective_query, fused, mode="extractive")
        except Exception as exc:
            logger.warning(f"Compression failed: {exc}")
        trace["timings"]["compress_s"] = round(time.perf_counter() - t, 3)
        trace["compressed_count"] = sum(1 for c in fused if c.get("compressed"))

    # ── Finalise ──────────────────────────────────────────────────────────────
    trace["timings"]["total_retrieval_s"] = round(time.perf_counter() - t0, 3)
    trace["final_chunk_count"] = len(fused)

    scores = [c.get("similarity", c.get("rrf_score", 0.0)) for c in fused]

    logger.info(
        f"Advanced retrieval complete: {len(fused)} chunks in "
        f"{trace['timings']['total_retrieval_s']}s | "
        f"steps: HyDE={'✓' if hyde_doc else '✗'} "
        f"BM25={'✓' if bm25_results else '✗'} "
        f"rerank={'✓' if settings.RERANKER_ENABLED else '✗'} "
        f"mmr={'✓' if settings.MMR_ENABLED else '✗'} "
        f"compress={'✓' if settings.COMPRESSION_ENABLED else '✗'}"
    )
    return fused, scores, trace
