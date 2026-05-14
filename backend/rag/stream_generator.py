"""
Streaming Answer Generator
===========================
Wraps OpenAI's streaming Chat Completions API in an async generator that
yields raw token strings.  Used by the `/api/stream` SSE endpoint.

Each yielded value is a single token (or small chunk) that the frontend
displays in real-time, giving users immediate feedback instead of waiting
for the full answer to generate.

Falls back to yielding the complete answer in one chunk when streaming
is unavailable (e.g. when using the local HuggingFace model).
"""

import asyncio
from typing import AsyncGenerator, List, Optional

from loguru import logger

from backend.config import settings
from backend.models.llm_handler import (
    SYSTEM_PROMPT,
    _build_user_message,
    _generate_hf,
)


async def stream_answer(
    question: str,
    chunks: List[dict],
    image_caption: Optional[str] = None,
    model_override: Optional[str] = None,
    history: Optional[List[dict]] = None,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields answer tokens as they are produced.

    Usage (in FastAPI endpoint):
        async for token in stream_answer(...):
            yield f"data: {token}\n\n"

    Args:
        question:       User's question.
        chunks:         Retrieved context chunks.
        image_caption:  Image caption (optional).
        model_override: LLM model name override.
        history:        Conversation history messages.

    Yields:
        Token strings (may be partial words).
    """
    if not settings.openai_available:
        # Fallback: generate full answer and yield it as a single token
        logger.debug("Streaming: no OpenAI key — yielding full HF answer")
        answer, _ = _generate_hf(question, chunks, image_caption)
        yield answer
        return

    from openai import AsyncOpenAI

    client   = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    model    = model_override or settings.OPENAI_MODEL
    user_msg = _build_user_message(question, chunks, image_caption)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend((history or [])[-8:])
    messages.append({"role": "user", "content": user_msg})

    logger.debug(f"Streaming from OpenAI ({model}): {len(chunks)} chunks")

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=1024,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as exc:
        logger.error(f"Streaming failed: {exc}")
        # Fallback to non-streaming
        from backend.models.llm_handler import _generate_openai
        answer, _ = _generate_openai(question, chunks, image_caption, model, history or [])
        yield answer
