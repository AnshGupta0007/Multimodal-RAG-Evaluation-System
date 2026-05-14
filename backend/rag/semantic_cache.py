"""
Semantic Cache
==============
Avoids re-running the entire RAG pipeline for near-duplicate queries.

Unlike exact-match caching (which is brittle — "What is the speed limit?"
and "speed limit?" are the same intent but different strings), semantic
caching checks cosine similarity between the NEW query embedding and all
cached query embeddings.  If the best match exceeds a threshold, we return
the cached result.

Storage: diskcache (persistent across server restarts, file-based, no Redis needed)

Cache entry schema:
  {
    "query":        str,
    "embedding":    List[float],
    "result":       dict,           # full pipeline result
    "hit_count":    int,
    "created_at":   str,
  }
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.models.text_processor import get_text_embedding


# ─── Cache initialisation ─────────────────────────────────────────────────────

_cache_store = None   # diskcache.Cache instance


def _get_cache():
    """Lazy-init the diskcache store."""
    global _cache_store
    if _cache_store is None:
        try:
            import diskcache
            cache_dir = Path(settings.SEMANTIC_CACHE_DIR)
            cache_dir.mkdir(parents=True, exist_ok=True)
            _cache_store = diskcache.Cache(str(cache_dir), size_limit=500 * 1024 * 1024)
            logger.info(f"Semantic cache initialised at {cache_dir} ({len(_cache_store)} entries)")
        except ImportError:
            logger.warning("diskcache not installed — semantic cache disabled")
    return _cache_store


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _get_all_entries() -> List[dict]:
    """Retrieve all cache entries as a list."""
    cache = _get_cache()
    if cache is None:
        return []
    try:
        return [cache[k] for k in cache.iterkeys() if k != "__meta__"]
    except Exception:
        return []


# ─── Public API ───────────────────────────────────────────────────────────────

def check_cache(query: str) -> Tuple[Optional[dict], float]:
    """
    Check if a semantically similar query is cached.

    Args:
        query: Current user query.

    Returns:
        (cached_result, similarity_score) — result is None on cache miss.
    """
    if not settings.SEMANTIC_CACHE_ENABLED:
        return None, 0.0

    cache = _get_cache()
    if cache is None:
        return None, 0.0

    entries = _get_all_entries()
    if not entries:
        return None, 0.0

    query_vec = np.array(get_text_embedding(query)).reshape(1, -1)

    best_score = 0.0
    best_entry = None

    for entry in entries:
        try:
            cached_vec = np.array(entry["embedding"]).reshape(1, -1)
            sim = float(cosine_similarity(query_vec, cached_vec)[0][0])
            if sim > best_score:
                best_score = sim
                best_entry = entry
        except Exception:
            continue

    if best_score >= settings.SEMANTIC_CACHE_THRESHOLD and best_entry is not None:
        # Update hit count
        try:
            best_entry["hit_count"] += 1
            cache[best_entry["cache_key"]] = best_entry
        except Exception:
            pass
        logger.info(f"Cache HIT (similarity={best_score:.4f}): {best_entry['query'][:60]!r}")
        return best_entry["result"], best_score

    logger.debug(f"Cache miss (best_sim={best_score:.4f})")
    return None, best_score


def store_in_cache(query: str, result: dict) -> None:
    """
    Store a query result in the semantic cache.

    Args:
        query:  The user query.
        result: The full pipeline result dict (answer, chunks, metrics, etc.)
    """
    if not settings.SEMANTIC_CACHE_ENABLED:
        return

    cache = _get_cache()
    if cache is None:
        return

    # Evict oldest entries if at capacity
    entries = _get_all_entries()
    if len(entries) >= settings.SEMANTIC_CACHE_MAX_SIZE:
        oldest_key = min(entries, key=lambda e: e.get("created_at", ""))
        try:
            del cache[oldest_key["cache_key"]]
            logger.debug("Evicted oldest cache entry")
        except Exception:
            pass

    import uuid
    cache_key = f"entry_{uuid.uuid4().hex}"
    embedding  = get_text_embedding(query)

    entry = {
        "cache_key":  cache_key,
        "query":      query,
        "embedding":  embedding,
        "result":     result,
        "hit_count":  0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    cache[cache_key] = entry
    logger.debug(f"Cached result for query: {query[:60]!r}")


def cache_stats() -> dict:
    """Return cache statistics."""
    entries = _get_all_entries()
    total_hits = sum(e.get("hit_count", 0) for e in entries)
    return {
        "total_entries": len(entries),
        "total_hits":    total_hits,
        "threshold":     settings.SEMANTIC_CACHE_THRESHOLD,
        "enabled":       settings.SEMANTIC_CACHE_ENABLED,
    }


def clear_cache() -> int:
    """Clear all cache entries. Returns count cleared."""
    cache = _get_cache()
    if cache is None:
        return 0
    count = len(_get_all_entries())
    cache.clear()
    logger.warning(f"Semantic cache cleared ({count} entries)")
    return count
