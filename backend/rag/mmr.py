"""
Maximal Marginal Relevance (MMR)
==================================
MMR (Carbonell & Goldstein, 1998) addresses a common failure mode in RAG:
retrieving 5 chunks that all say the same thing.  If a topic is mentioned in
many documents, pure similarity retrieval tends to return near-duplicates.

MMR iteratively selects chunks that maximise:
  MMR(c) = λ × sim(c, query) − (1−λ) × max_{s ∈ Selected} sim(c, s)

  - First term: relevance to the query (standard retrieval)
  - Second term: PENALTY for similarity to already-selected chunks

λ controls the tradeoff:
  - λ = 1.0 → pure relevance (same as ranked retrieval)
  - λ = 0.5 → balanced diversity (default)
  - λ = 0.0 → pure diversity (maximally different chunks, ignores relevance)
"""

from typing import List

import numpy as np
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from backend.models.text_processor import get_text_embedding, get_batch_embeddings
from backend.config import settings


def select_with_mmr(
    query: str,
    chunks: List[dict],
    top_k: int,
    lambda_param: float = None,
) -> List[dict]:
    """
    Select top_k chunks from candidates using Maximal Marginal Relevance.

    Args:
        query:        Original user query (used to compute query embedding).
        chunks:       Candidate chunks (pre-sorted by relevance).
        top_k:        Number of chunks to select.
        lambda_param: MMR lambda (0–1); defaults to settings.MMR_LAMBDA.

    Returns:
        top_k chunks selected for relevance + diversity.
        Each selected chunk gains a "mmr_score" field.
    """
    lam = lambda_param if lambda_param is not None else settings.MMR_LAMBDA

    if not chunks:
        return []
    if len(chunks) <= top_k:
        return chunks

    # ── Embed query and all candidate chunks ──────────────────────────────────
    query_vec  = np.array(get_text_embedding(query)).reshape(1, -1)
    chunk_texts = [c["content"] for c in chunks]
    chunk_vecs  = np.array(get_batch_embeddings(chunk_texts))

    # Relevance scores: cosine similarity between query and each chunk
    relevance = cosine_similarity(query_vec, chunk_vecs)[0]   # shape (n,)

    selected_indices: List[int] = []
    remaining_indices = list(range(len(chunks)))

    for _ in range(top_k):
        if not remaining_indices:
            break

        if not selected_indices:
            # First selection: pick the most relevant chunk
            best_idx = max(remaining_indices, key=lambda i: relevance[i])
        else:
            # MMR selection: balance relevance and diversity
            selected_vecs = chunk_vecs[selected_indices]   # shape (n_sel, d)

            best_idx = -1
            best_score = -float("inf")

            for i in remaining_indices:
                rel_score = relevance[i]
                # Max similarity to any already-selected chunk
                redundancy = cosine_similarity(
                    chunk_vecs[i].reshape(1, -1), selected_vecs
                )[0].max()
                mmr_score = lam * rel_score - (1 - lam) * redundancy
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx   = i

            if best_idx == -1:
                break

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    # Build output list in selection order, add mmr metadata
    result = []
    for rank, idx in enumerate(selected_indices):
        chunk = dict(chunks[idx])
        chunk["mmr_rank"] = rank + 1
        result.append(chunk)

    logger.debug(
        f"MMR selected {len(result)}/{len(chunks)} chunks "
        f"(λ={lam}, diversity enforced)"
    )
    return result
