"""
Image Processor Module
======================
Handles two tasks:
  1. Caption generation  — given a PIL Image, produce a natural-language description
                           using the BLIP model from Salesforce.
  2. Embedding generation — convert the caption (text) into a dense vector using
                           the same sentence-transformer used for text chunks so
                           image captions live in the same vector space.

The BLIP model is loaded lazily on first use to avoid slowing down server startup
when image captioning is not immediately needed.
"""

import base64
import io
from functools import lru_cache
from typing import List, Optional

import numpy as np
from loguru import logger
from PIL import Image


# ─── Lazy model loaders ───────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_blip():
    """Load BLIP captioning model once and cache it."""
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch
    from backend.config import settings

    logger.info(f"Loading BLIP caption model: {settings.CAPTION_MODEL}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained(settings.CAPTION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(settings.CAPTION_MODEL).to(device)
    model.eval()
    logger.info(f"BLIP model loaded on {device}")
    return processor, model, device


@lru_cache(maxsize=1)
def _load_sentence_transformer():
    """Load sentence-transformer embedding model once and cache it."""
    from sentence_transformers import SentenceTransformer
    from backend.config import settings

    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    logger.info("Embedding model loaded")
    return model


# ─── Public API ───────────────────────────────────────────────────────────────

def generate_caption(image: Image.Image, conditional_text: str = "") -> str:
    """
    Generate a natural-language caption for an image using BLIP.

    Args:
        image:            PIL Image object.
        conditional_text: Optional text prompt to guide caption toward specific details.

    Returns:
        Caption string.
    """
    import torch

    processor, model, device = _load_blip()

    try:
        if conditional_text:
            inputs = processor(image, conditional_text, return_tensors="pt").to(device)
        else:
            inputs = processor(image, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.5,
                length_penalty=1.0,
            )

        caption = processor.decode(output_ids[0], skip_special_tokens=True)
        logger.debug(f"Generated BLIP caption: {caption!r}")
        return caption

    except Exception as exc:
        logger.error(f"Caption generation failed: {exc}")
        raise


def generate_caption_gpt4v(image: Image.Image, query: Optional[str] = None) -> str:
    """
    Generate a detailed caption using GPT-4o Vision.

    Falls back to BLIP if the OpenAI call fails.

    Args:
        image: PIL Image object.
        query: User query to focus the description on relevant visual attributes.

    Returns:
        Caption string.
    """
    from openai import OpenAI
    from backend.config import settings

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    focus = f" Focus especially on: {query}." if query else ""
    prompt = f"Describe this image in detail, including colors, objects, and scene context.{focus}"

    try:
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=settings.GPT4_VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            max_tokens=256,
        )
        caption = response.choices[0].message.content.strip()
        logger.debug(f"Generated GPT-4o Vision caption: {caption!r}")
        return caption
    except Exception as exc:
        logger.warning(f"GPT-4o Vision captioning failed, falling back to BLIP: {exc}")
        return generate_caption(image, conditional_text=query or "")


def get_image_embedding(caption: str) -> List[float]:
    """
    Convert an image caption into an embedding vector.

    We embed the caption (not the raw image pixels) so that image and text
    representations share the same vector space, enabling unified retrieval.

    Args:
        caption: Text caption of the image.

    Returns:
        List of floats (embedding vector).
    """
    model = _load_sentence_transformer()
    embedding: np.ndarray = model.encode(caption, normalize_embeddings=True)
    return embedding.tolist()


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Load a PIL Image from raw bytes (e.g. uploaded file content)."""
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        logger.debug(f"Loaded image: {image.size} px, mode={image.mode}")
        return image
    except Exception as exc:
        logger.error(f"Failed to load image from bytes: {exc}")
        raise ValueError(f"Could not decode image: {exc}") from exc
