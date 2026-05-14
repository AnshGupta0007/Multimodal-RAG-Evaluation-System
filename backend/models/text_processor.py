"""
Text Processor Module
=====================
Responsible for:
  1. Reading raw documents (txt, pdf, docx).
  2. Splitting them into overlapping chunks suitable for vector storage.
  3. Generating dense embeddings for each chunk using sentence-transformers.

Design choices:
  - RecursiveCharacterTextSplitter from LangChain handles semantic-friendly splitting.
  - sentence-transformers/all-MiniLM-L6-v2 is fast (~14k tokens/sec on CPU) and
    produces 384-dim vectors that work well for semantic search.
"""

import os
from pathlib import Path
from typing import List, Tuple
from functools import lru_cache

import numpy as np
from loguru import logger
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ─── Lazy loader ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_embedding_model():
    """Load and cache the sentence-transformer model."""
    from sentence_transformers import SentenceTransformer
    from backend.config import settings

    logger.info(f"Loading sentence-transformer: {settings.EMBEDDING_MODEL}")
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    logger.info("Sentence-transformer ready")
    return model


# ─── Document Reading ─────────────────────────────────────────────────────────

def read_text_file(path: str) -> str:
    """Read a plain-text file and return its content."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def read_pdf_file(path: str) -> str:
    """Extract text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    except ImportError:
        raise ImportError("pypdf is required for PDF support: pip install pypdf")


def read_docx_file(path: str) -> str:
    """Extract text from a .docx file using python-docx."""
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        raise ImportError("python-docx is required: pip install python-docx")


def read_document(path: str) -> str:
    """
    Auto-detect file type and return raw text.

    Supported: .txt, .md, .pdf, .docx
    """
    ext = Path(path).suffix.lower()
    readers = {
        ".txt": read_text_file,
        ".md": read_text_file,
        ".pdf": read_pdf_file,
        ".docx": read_docx_file,
    }
    reader = readers.get(ext)
    if reader is None:
        raise ValueError(f"Unsupported file type: {ext!r}. Supported: {list(readers)}")
    logger.debug(f"Reading document: {path} ({ext})")
    return reader(path)


# ─── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    source: str = "unknown",
) -> List[dict]:
    """
    Split text into overlapping chunks.

    Each chunk is a dict with keys:
      - "content": the text fragment
      - "source":  file path / identifier
      - "chunk_id": zero-based index within the source

    Args:
        text:         Full document text.
        chunk_size:   Target character length per chunk.
        chunk_overlap:Characters shared between consecutive chunks for context continuity.
        source:       Identifier for the source document.

    Returns:
        List of chunk dicts.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on paragraph / sentence boundaries first
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    logger.debug(f"Split '{source}' into {len(raw_chunks)} chunks")
    return [
        {"content": chunk, "source": source, "chunk_id": i}
        for i, chunk in enumerate(raw_chunks)
    ]


def process_document(
    path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[dict]:
    """
    End-to-end: read a file, chunk it, and return chunk dicts.

    Convenience wrapper used by the ingestion script.
    """
    text = read_document(path)
    return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap, source=path)


# ─── Embedding ────────────────────────────────────────────────────────────────

def get_text_embedding(text: str) -> List[float]:
    """
    Encode a single string into an L2-normalised embedding vector.

    Args:
        text: Any string (query or document chunk).

    Returns:
        List[float] of length 384 (for all-MiniLM-L6-v2).
    """
    model = _load_embedding_model()
    vec: np.ndarray = model.encode(text, normalize_embeddings=True)
    return vec.tolist()


def get_batch_embeddings(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """
    Encode a list of strings in batches for efficiency.

    Args:
        texts:      Strings to embed.
        batch_size: Batch size for the encoder.

    Returns:
        List of embedding vectors.
    """
    model = _load_embedding_model()
    logger.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 100,
    )
    return embeddings.tolist()
