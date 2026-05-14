"""
LLM Handler Module
==================
Abstracts answer generation over two backends:
  1. OpenAI  (GPT-3.5-turbo / GPT-4) — used when OPENAI_API_KEY is set.
  2. HuggingFace / fallback         — uses google/flan-t5-base locally.

The module exposes a single public function `generate_answer` that callers
use without caring which backend is active.

Prompt design follows RAG best-practices:
  - System message establishes "answer only from context" constraint.
  - User message includes:
      • Image caption (when an image was uploaded)
      • Retrieved context chunks (numbered for traceability)
      • The user's question
"""

from typing import List, Optional, Tuple
from loguru import logger

from backend.config import settings


# ─── Prompt Templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise, helpful assistant that answers questions using the \
provided image description and context documents.

Rules:
- Combine information from BOTH the image description AND the retrieved context to answer.
- For visual analysis questions (e.g. "what violations are visible?"), describe what the \
image shows and cross-reference against relevant rules/guidelines in the context.
- If the image description mentions specific objects or situations, apply relevant rules \
from the context to identify issues, risks, or violations.
- Do NOT hallucinate facts — only state what is supported by the image description or context.
- Keep your answer concise and well-structured with bullet points where appropriate.
- Cite which context passage(s) you used by referencing [Context N]."""

USER_PROMPT_TEMPLATE = """## Image Description
{image_caption}

## Retrieved Context
{context}

## Question
{question}

Please answer the question based solely on the information above."""


def _build_context_block(chunks: List[dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    if not chunks:
        return "No context retrieved."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "unknown")
        content = chunk.get("content", "")
        parts.append(f"[Context {i}] (source: {source})\n{content}")
    return "\n\n".join(parts)


def _build_user_message(
    question: str,
    chunks: List[dict],
    image_caption: Optional[str],
) -> str:
    """Assemble the full user message string."""
    caption_block = image_caption if image_caption else "No image provided."
    context_block = _build_context_block(chunks)
    return USER_PROMPT_TEMPLATE.format(
        image_caption=caption_block,
        context=context_block,
        question=question,
    )


# ─── OpenAI Backend ───────────────────────────────────────────────────────────

def _generate_openai(
    question: str,
    chunks: List[dict],
    image_caption: Optional[str],
    model: str,
    history: List[dict] = [],
) -> Tuple[str, dict]:
    """
    Call OpenAI Chat Completions API with optional conversation history.

    Returns:
        (answer_text, usage_dict)
        usage_dict keys: prompt_tokens, completion_tokens, total_tokens
    """
    from openai import OpenAI

    client  = OpenAI(api_key=settings.OPENAI_API_KEY)
    user_msg = _build_user_message(question, chunks, image_caption)

    # Build messages: system + conversation history + current user message
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history[-8:])   # last 4 turns (8 messages) for context window safety
    messages.append({"role": "user", "content": user_msg})

    logger.debug(f"Calling OpenAI ({model}): {len(chunks)} chunks, {len(history)} history msgs")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,   # Low temperature for faithful, grounded answers
        max_tokens=1024,
    )

    answer = response.choices[0].message.content.strip()
    usage = {
        "prompt_tokens":     response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens":      response.usage.total_tokens,
        "model":             model,
    }
    logger.debug(f"OpenAI usage: {usage}")
    return answer, usage


# ─── HuggingFace / Local Fallback ─────────────────────────────────────────────

_hf_pipeline = None  # module-level cache for HF pipeline

def _load_hf_pipeline():
    """Load google/flan-t5-base for local inference (lazy, cached)."""
    global _hf_pipeline
    if _hf_pipeline is not None:
        return _hf_pipeline

    from transformers import pipeline
    import torch

    device = 0 if torch.cuda.is_available() else -1
    logger.info("Loading HuggingFace flan-t5-base for local inference…")
    _hf_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=device,
        max_new_tokens=512,
    )
    logger.info("HuggingFace pipeline ready")
    return _hf_pipeline


def _generate_hf(
    question: str,
    chunks: List[dict],
    image_caption: Optional[str],
) -> Tuple[str, dict]:
    """
    Generate answer using local HuggingFace model (no API key required).

    flan-t5-base understands instruction-following prompts without fine-tuning.
    """
    pipe = _load_hf_pipeline()

    # Compose a compact prompt suitable for T5 (context window is small)
    context_snippet = _build_context_block(chunks[:3])[:1200]  # keep it within T5 limits
    caption_part = f"Image: {image_caption}. " if image_caption else ""
    prompt = (
        f"Answer the question using only the context below. "
        f"{caption_part}"
        f"Context: {context_snippet} "
        f"Question: {question}"
    )

    result = pipe(prompt)[0]["generated_text"].strip()
    usage = {"model": "google/flan-t5-base", "prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
    return result, usage


# ─── Public API ───────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    chunks: List[dict],
    image_caption: Optional[str] = None,
    model_override: Optional[str] = None,
    history: Optional[List[dict]] = None,
) -> Tuple[str, dict]:
    """
    Generate a grounded answer to `question` given retrieved context `chunks`.

    Automatically selects OpenAI if the API key is configured, otherwise falls
    back to a local HuggingFace model.

    Args:
        question:       User's natural-language question.
        chunks:         Retrieved context chunks (list of dicts with "content" key).
        image_caption:  Caption for the uploaded image (optional).
        model_override: Override the model name (e.g. "gpt-4").

    Returns:
        Tuple of (answer_text, usage_metadata_dict).
    """
    if settings.openai_available:
        model = model_override or settings.OPENAI_MODEL
        return _generate_openai(question, chunks, image_caption, model, history or [])
    else:
        logger.warning("OpenAI key not set — using local HuggingFace fallback")
        return _generate_hf(question, chunks, image_caption)
