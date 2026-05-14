"""
HyDE — Hypothetical Document Embeddings
========================================
Paper: "Precise Zero-Shot Dense Retrieval without Relevance Labels" (Gao et al., 2022)

Core idea: A question ("What is the speed limit in school zones?") is linguistically
very different from a relevant passage ("School zones enforce a 15 mph limit...").
This distance hurts cosine-similarity retrieval.

HyDE bridges this gap:
  1. Ask the LLM to write a SHORT hypothetical passage that would answer the query.
  2. Embed the hypothetical passage (not the query).
  3. Use that embedding for retrieval — it lives much closer to real answer passages.

When OpenAI is unavailable, we fall back to a lightweight template expansion using
the original query (no generation needed).
"""

from typing import Optional
from loguru import logger

from backend.config import settings


# ─── Prompt ───────────────────────────────────────────────────────────────────

_HYDE_SYSTEM = (
    "You are a document author. Write a SHORT, factual passage (2–4 sentences) "
    "that directly answers the question. Write as if authoring a reference document — "
    "no first person, no hedging, just facts."
)

_HYDE_USER = "Question: {query}\n\nPassage:"


# ─── Core function ────────────────────────────────────────────────────────────

def generate_hypothetical_document(query: str) -> Optional[str]:
    """
    Generate a hypothetical answer passage for retrieval augmentation.

    Returns:
        The generated passage as a string, or None if generation fails
        (caller should fall back to the original query embedding).
    """
    if not settings.openai_available:
        logger.debug("HyDE: no OpenAI key — skipping hypothetical generation")
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _HYDE_SYSTEM},
                {"role": "user",   "content": _HYDE_USER.format(query=query)},
            ],
            temperature=0.7,   # Some creativity helps coverage
            max_tokens=120,
        )
        hypothetical = response.choices[0].message.content.strip()
        logger.debug(f"HyDE passage: {hypothetical[:100]}…")
        return hypothetical

    except Exception as exc:
        logger.warning(f"HyDE generation failed: {exc} — falling back to raw query")
        return None
