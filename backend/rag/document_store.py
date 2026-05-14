"""
Document Store Module
=====================
Wraps ChromaDB as the persistent vector store for this system.

Responsibilities:
  - Create / open a persistent ChromaDB collection.
  - Add document chunks with their pre-computed embeddings and metadata.
  - Query by embedding vector to retrieve the top-k most similar chunks.
  - Delete / reset the collection (for development / re-indexing).

Why ChromaDB?
  - Persistent on disk (no external service needed in development).
  - Supports custom embeddings (we supply our own instead of using Chroma's default).
  - Built-in metadata filtering.
  - Easy migration to a hosted service if needed.
"""

import uuid
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from backend.config import settings


# ─── Singleton client & collection ───────────────────────────────────────────

_client: Optional[chromadb.PersistentClient] = None
_collection = None


def _get_client() -> chromadb.PersistentClient:
    """Return (or create) the ChromaDB persistent client."""
    global _client
    if _client is None:
        persist_dir = Path(settings.CHROMA_PERSIST_DIR).resolve()
        persist_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Opening ChromaDB at: {persist_dir}")
        _client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    """Return (or create) the main document collection."""
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            # Use cosine distance so dot-product between unit vectors equals similarity
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"Collection '{settings.COLLECTION_NAME}' ready "
            f"({_collection.count()} existing docs)"
        )
    return _collection


# ─── CRUD Operations ──────────────────────────────────────────────────────────

def add_chunks(chunks: List[dict], embeddings: List[List[float]]) -> int:
    """
    Insert document chunks into the vector store.

    Args:
        chunks:     List of chunk dicts (must have "content", "source", "chunk_id").
        embeddings: Pre-computed embedding for each chunk (same order).

    Returns:
        Number of chunks actually added (skips duplicates by source+chunk_id).
    """
    assert len(chunks) == len(embeddings), "chunks and embeddings must have equal length"

    collection = get_collection()

    ids, docs, metas, vecs = [], [], [], []
    for chunk, embedding in zip(chunks, embeddings):
        # Deterministic ID: prevents re-inserting the same chunk on repeated ingestion
        doc_id = f"{chunk['source']}::{chunk['chunk_id']}"
        ids.append(doc_id)
        docs.append(chunk["content"])
        metas.append({
            "source":   chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "type":     chunk.get("type", "text"),   # "text" or "image_caption"
        })
        vecs.append(embedding)

    # upsert silently skips IDs that already exist
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vecs)
    logger.info(f"Upserted {len(ids)} chunks into '{settings.COLLECTION_NAME}'")
    return len(ids)


def query_similar(
    query_embedding: List[float],
    top_k: int = 5,
    filter_type: Optional[str] = None,
) -> List[dict]:
    """
    Retrieve the top-k chunks most similar to the query embedding.

    Args:
        query_embedding: Dense vector for the query.
        top_k:           Number of results to return.
        filter_type:     Optionally filter by metadata "type" ("text" / "image_caption").

    Returns:
        List of result dicts with keys:
          id, content, source, chunk_id, type, distance, similarity
    """
    collection = get_collection()
    total_docs = collection.count()

    if total_docs == 0:
        logger.warning("Vector store is empty — run the ingestion script first.")
        return []

    # Cap top_k to the number of docs in the collection
    k = min(top_k, total_docs)

    where_filter = {"type": filter_type} if filter_type else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB cosine distance ∈ [0, 2]; similarity = 1 - distance/2
        similarity = round(1.0 - dist / 2.0, 4)
        output.append({
            "content":   doc,
            "source":    meta.get("source", ""),
            "chunk_id":  meta.get("chunk_id", -1),
            "type":      meta.get("type", "text"),
            "distance":  round(dist, 4),
            "similarity": similarity,
        })

    logger.debug(f"Retrieved {len(output)} chunks (top similarity={output[0]['similarity'] if output else 'n/a'})")
    return output


def collection_stats() -> dict:
    """Return basic stats about the collection (doc count, etc.)."""
    collection = get_collection()
    return {
        "collection_name": settings.COLLECTION_NAME,
        "total_documents": collection.count(),
        "persist_dir":     settings.CHROMA_PERSIST_DIR,
    }


def get_all_documents() -> List[dict]:
    """
    Fetch all documents and metadata from the collection.
    Used by bm25_store to rebuild its in-memory index.

    Returns:
        List of dicts with "content", "source", "chunk_id", "type" keys.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.get(include=["documents", "metadatas"])
    docs = []
    for doc, meta in zip(result["documents"], result["metadatas"]):
        docs.append({
            "content":  doc,
            "source":   meta.get("source",   ""),
            "chunk_id": meta.get("chunk_id", -1),
            "type":     meta.get("type",     "text"),
        })
    return docs


def reset_collection() -> None:
    """
    Drop and re-create the collection.
    WARNING: This permanently deletes all stored documents.
    """
    global _collection
    client = _get_client()
    try:
        client.delete_collection(settings.COLLECTION_NAME)
        logger.warning(f"Deleted collection '{settings.COLLECTION_NAME}'")
    except Exception:
        pass  # collection didn't exist
    _collection = None
    get_collection()  # re-create empty collection
    logger.info("Collection reset complete")
