"""
Multi-Query Retrieval
=====================
Single queries can miss relevant documents due to:
  - Vocabulary mismatch (user uses "speed limit" but doc says "velocity restriction")
  - Framing — a question phrased one way may not match passages phrased another way

Multi-query retrieval fixes this by asking the LLM to generate N semantically
distinct rephrasings of the user query, running retrieval for each, and merging
all results (deduplication handled in the retriever layer via RRF fusion).

Fallback: if OpenAI unavailable, uses simple rule-based expansions (add "explain",
"describe", "what is", etc.) so the feature degrades gracefully.
"""

import re
from typing import List
from loguru import logger

from backend.config import settings


# ─── Prompt ───────────────────────────────────────────────────────────────────

_MULTI_QUERY_PROMPT = """Generate {n} different versions of the following question.
Each version should:
  - Preserve the original meaning
  - Use different vocabulary or phrasing
  - Approach the topic from a slightly different angle

Original question: {query}

Output ONLY the {n} questions, one per line, no numbering or bullets."""


# ─── Rule-based fallback ──────────────────────────────────────────────────────

def _rule_based_expansions(query: str, n: int) -> List[str]:
    """Generate simple template-based query variations without an LLM."""
    prefixes = [
        "Describe ",
        "Explain ",
        "What information is available about ",
        "List details regarding ",
        "Summarise the key points about ",
    ]
    variations = [f"{p}{query.rstrip('?.')}" for p in prefixes[:n]]
    return variations


# ─── Core function ────────────────────────────────────────────────────────────

def generate_query_variations(query: str, n: int = None) -> List[str]:
    """
    Generate N semantically diverse reformulations of the query.

    Args:
        query: The original user question.
        n:     Number of variations (defaults to settings.MULTI_QUERY_COUNT).

    Returns:
        List of variation strings (always includes the original as the first item).
    """
    n = n or settings.MULTI_QUERY_COUNT

    if not settings.openai_available:
        logger.debug("Multi-query: no OpenAI key — using rule-based expansions")
        variations = _rule_based_expansions(query, n)
    else:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": _MULTI_QUERY_PROMPT.format(n=n, query=query),
                    }
                ],
                temperature=0.8,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            # Parse lines, strip numbering/bullets
            lines = [
                re.sub(r"^[\d\.\-\*\s]+", "", line).strip()
                for line in raw.splitlines()
                if line.strip()
            ]
            variations = [l for l in lines if len(l) > 5][:n]
            if not variations:
                raise ValueError("LLM returned empty variations")
            logger.debug(f"Multi-query generated {len(variations)} variations")

        except Exception as exc:
            logger.warning(f"Multi-query LLM failed: {exc} — using rule-based fallback")
            variations = _rule_based_expansions(query, n)

    # Always prepend the original query so we don't miss exact-match results
    all_queries = [query] + [v for v in variations if v != query]
    return all_queries[:n + 1]   # original + n variations
