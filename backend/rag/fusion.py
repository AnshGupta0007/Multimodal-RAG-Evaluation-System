"""
Reciprocal Rank Fusion (RRF)
=============================
RRF merges multiple ranked lists into a single unified ranking without
needing to normalise scores across different retrieval systems (BM25 scores
and cosine similarities are on completely different scales — adding them
directly would be wrong).

Formula:
  RRF_score(doc d) = Σ_{list L} weight_L × 1 / (k + rank_L(d))

  where k = 60 (standard constant that dampens the influence of very high ranks)
  and rank_L(d) is the 1-based rank of d in list L (∞ if d is absent from L).

Why k=60? It was empirically found in the original paper (Cormack et al., 2009)
to produce robust fusion across diverse retrieval systems.

Supports arbitrary number of input lists with per-list weights.
"""

from collections import defaultdict
from typing import List, Dict, Tuple

from loguru import logger


def reciprocal_rank_fusion(
    ranked_lists: List[Tuple[List[dict], float]],
    k: int = 60,
) -> List[dict]:
    """
    Fuse multiple ranked retrieval results using weighted RRF.

    Args:
        ranked_lists: List of (results, weight) tuples.
                      Each `results` is a list of chunk dicts sorted by
                      descending relevance.  `weight` is a float (e.g. 0.6
                      for dense, 0.4 for BM25).
        k:            RRF smoothing constant (default 60).

    Returns:
        De-duplicated list of chunk dicts sorted by descending RRF score.
        Each chunk gains a "rrf_score" field and its "similarity" is set to
        the normalised RRF score for display purposes.
    """
    rrf_scores: Dict[str, float]   = defaultdict(float)
    chunk_store: Dict[str, dict]   = {}
    list_contributions: Dict[str, List[float]] = defaultdict(list)

    for results, weight in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            key = f"{chunk.get('source','')}::{chunk.get('chunk_id', hash(chunk.get('content', '')))}"
            contribution = weight / (k + rank)
            rrf_scores[key] += contribution
            list_contributions[key].append(round(contribution, 6))
            if key not in chunk_store:
                chunk_store[key] = dict(chunk)   # store a copy

    # Sort by fused score
    sorted_keys = sorted(rrf_scores, key=lambda k_: -rrf_scores[k_])

    # Normalise RRF scores to [0, 1] for display (max possible = Σ weight × 1/k)
    max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0

    fused = []
    for key in sorted_keys:
        chunk = dict(chunk_store[key])
        raw_rrf = rrf_scores[key]
        chunk["rrf_score"]   = round(raw_rrf, 6)
        chunk["similarity"]  = round(raw_rrf / max_rrf, 4)   # normalised for UI
        chunk["rrf_contributions"] = list_contributions[key]
        fused.append(chunk)

    total_input = sum(len(r) for r, _ in ranked_lists)
    logger.debug(
        f"RRF: {len(ranked_lists)} lists × {total_input} total docs → "
        f"{len(fused)} unique, top_rrf={fused[0]['rrf_score']:.4f}" if fused else "empty"
    )
    return fused
