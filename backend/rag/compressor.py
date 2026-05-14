"""
Contextual Compression
=======================
Problem: retrieved chunks often contain only 1–2 relevant sentences buried in
a 500-character block.  Feeding the full block to the LLM wastes context window
space and adds noise.

Solution (Extractive): split each chunk into sentences, score each sentence's
cosine similarity to the query, keep only sentences above a threshold.

This is the approach from LangChain's ContextualCompressionRetriever but implemented
from scratch using the same sentence-transformer already loaded for embeddings.

Two modes:
  1. Extractive (default, no API needed): sentence-level cosine similarity filter
  2. Abstractive (requires OpenAI): ask the LLM to extract relevant sentences
     — more accurate but slower and uses tokens
"""

import re
from typing import List, Optional

import numpy as np
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from backend.models.text_processor import get_text_embedding, get_batch_embeddings
from backend.config import settings


# ─── Sentence splitter ────────────────────────────────────────────────────────

def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using regex (avoids NLTK dependency)."""
    # Split on .!? followed by space or end-of-string, keep short fragments
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 10]


# ─── Extractive compression ───────────────────────────────────────────────────

def _extractive_compress(
    query: str,
    content: str,
    threshold: float = 0.35,
    min_sentences: int = 1,
) -> str:
    """
    Keep only sentences from `content` that are semantically relevant to `query`.

    Args:
        query:         The user's question.
        content:       Full chunk text.
        threshold:     Minimum cosine similarity to keep a sentence.
        min_sentences: Always keep at least this many sentences (top-scored).

    Returns:
        Compressed text (may be the same as input if all sentences pass the threshold).
    """
    sentences = _split_sentences(content)
    if len(sentences) <= 2:
        return content   # Too short to compress meaningfully

    query_vec = np.array(get_text_embedding(query)).reshape(1, -1)
    sent_vecs = np.array(get_batch_embeddings(sentences))
    sims      = cosine_similarity(query_vec, sent_vecs)[0]

    # Keep sentences above threshold, always keeping at least min_sentences
    kept = [sent for sent, sim in zip(sentences, sims) if sim >= threshold]

    if len(kept) < min_sentences:
        # Fall back to keeping the top min_sentences by score
        top_indices = np.argsort(sims)[::-1][:min_sentences]
        kept = [sentences[i] for i in sorted(top_indices)]

    compressed = " ".join(kept)
    reduction = round((1 - len(compressed) / max(len(content), 1)) * 100)
    logger.debug(f"Extracted {len(kept)}/{len(sentences)} sentences ({reduction}% reduction)")
    return compressed


# ─── Abstractive compression (OpenAI) ────────────────────────────────────────

def _abstractive_compress(query: str, content: str) -> str:
    """Extract the most relevant information using an LLM."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        prompt = (
            f"Extract only the sentences from the passage below that directly answer "
            f"or are relevant to the question. Return ONLY the extracted sentences, "
            f"verbatim, no paraphrasing.\n\n"
            f"Question: {query}\n\nPassage: {content}\n\nExtracted:"
        )
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning(f"Abstractive compression failed: {exc} — using extractive")
        return _extractive_compress(query, content)


# ─── Public API ───────────────────────────────────────────────────────────────

def compress_chunks(
    query: str,
    chunks: List[dict],
    mode: str = "extractive",
) -> List[dict]:
    """
    Compress each retrieved chunk to only the query-relevant sentences.

    Args:
        query:  The user's question.
        chunks: Retrieved chunks with "content" field.
        mode:   "extractive" (default, no API needed) or "abstractive" (LLM).

    Returns:
        Chunks with compressed "content" and original content in "original_content".
    """
    if not chunks:
        return []

    compress_fn = (
        _abstractive_compress
        if (mode == "abstractive" and settings.openai_available)
        else _extractive_compress
    )

    compressed = []
    for chunk in chunks:
        original = chunk["content"]
        c = dict(chunk)
        try:
            if mode == "abstractive":
                c["content"] = compress_fn(query, original)
            else:
                c["content"] = compress_fn(query, original)
        except Exception as exc:
            logger.warning(f"Compression failed for chunk: {exc}")
        c["original_content"] = original
        c["compressed"] = c["content"] != original
        compressed.append(c)

    logger.info(
        f"Compressed {len(compressed)} chunks | "
        f"mode={mode} | "
        f"{sum(c['compressed'] for c in compressed)} actually reduced"
    )
    return compressed
