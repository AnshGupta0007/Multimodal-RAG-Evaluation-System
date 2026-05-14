"""
BM25 Sparse Retrieval Store
============================
BM25 (Best Match 25) is a classic probabilistic ranking function that scores
documents based on term frequency and inverse document frequency.

Why use BM25 alongside dense retrieval?
  - Dense embeddings capture semantics but can miss exact keyword matches
  - BM25 excels at exact term matching (product names, IDs, rare terms)
  - Hybrid (BM25 + dense) consistently outperforms either alone

Implementation:
  - Uses rank-bm25 (BM25Okapi variant)
  - Corpus is loaded from ChromaDB on first query (lazy init)
  - Rebuilds automatically after document ingestion
  - Tokenizer: whitespace + lowercase (fast and sufficient for BM25)
"""

import re
from typing import List, Optional

from loguru import logger

# ─── Module-level state ───────────────────────────────────────────────────────

_bm25_model = None
_bm25_corpus: List[dict] = []   # list of chunk dicts, mirrors ChromaDB order
_corpus_size: int = 0


def _tokenize(text: str) -> List[str]:
    """Lowercase + remove punctuation tokenizer."""
    return re.sub(r"\W+", " ", text.lower()).split()


def rebuild_index() -> None:
    """
    Build (or rebuild) the BM25 index from all documents currently in ChromaDB.

    Called:
      - On first BM25 query (lazy init)
      - After document ingestion via scripts/ingest_documents.py
      - Via the POST /api/ingest endpoint
    """
    global _bm25_model, _bm25_corpus, _corpus_size

    try:
        from rank_bm25 import BM25Okapi
        from backend.rag.document_store import get_collection
    except ImportError as exc:
        logger.warning(f"BM25 unavailable: {exc}")
        return

    collection = get_collection()
    total = collection.count()

    if total == 0:
        logger.warning("BM25: collection is empty — skipping index build")
        _bm25_corpus = []
        _bm25_model  = None
        return

    # Fetch ALL documents (no limit) — ChromaDB returns a dict
    result = collection.get(include=["documents", "metadatas"])

    _bm25_corpus = []
    tokenized_corpus = []

    for doc, meta in zip(result["documents"], result["metadatas"]):
        _bm25_corpus.append({
            "content":  doc,
            "source":   meta.get("source",   ""),
            "chunk_id": meta.get("chunk_id", -1),
            "type":     meta.get("type",     "text"),
        })
        tokenized_corpus.append(_tokenize(doc))

    _bm25_model  = BM25Okapi(tokenized_corpus)
    _corpus_size = len(_bm25_corpus)
    logger.info(f"BM25 index rebuilt: {_corpus_size} documents")


def query_bm25(query: str, top_k: int = 20) -> List[dict]:
    """
    Retrieve top-k documents by BM25 score.

    Args:
        query: The search query (raw text).
        top_k: Number of top results to return.

    Returns:
        List of chunk dicts with an added "bm25_score" field,
        sorted descending by score. Only non-zero scored results are returned.
    """
    global _bm25_model, _bm25_corpus

    # Lazy init
    if _bm25_model is None:
        rebuild_index()

    if _bm25_model is None or not _bm25_corpus:
        logger.debug("BM25 unavailable — returning empty results")
        return []

    tokens = _tokenize(query)
    if not tokens:
        return []

    scores = _bm25_model.get_scores(tokens)

    # Get top-k indices sorted by descending score
    top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score <= 0:
            break   # BM25Okapi returns 0 for zero-term-overlap docs
        chunk = dict(_bm25_corpus[idx])
        chunk["bm25_score"] = round(score, 4)
        # Normalise to [0,1] for compatibility with similarity field
        chunk["similarity"] = 0.0   # will be set by RRF
        results.append(chunk)

    logger.debug(f"BM25: retrieved {len(results)} chunks for query={query[:50]!r}")
    return results


def get_corpus_size() -> int:
    """Return the number of documents in the BM25 index."""
    return _corpus_size
