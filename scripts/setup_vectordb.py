"""
Vector DB Setup Script
======================
Verifies ChromaDB is accessible and the collection is initialised.
Also runs a quick sanity check by inserting and retrieving a test document.

Usage:
    python scripts/setup_vectordb.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger
from backend.rag.document_store import get_collection, add_chunks, query_similar, collection_stats
from backend.models.text_processor import get_text_embedding, get_batch_embeddings


def main():
    logger.info("Setting up ChromaDB vector store…")

    # 1. Verify collection opens correctly
    collection = get_collection()
    stats = collection_stats()
    logger.success(f"Collection '{stats['collection_name']}' is ready ({stats['total_documents']} docs)")

    # 2. Sanity check: insert a test chunk and retrieve it
    test_chunk = [{"content": "This is a sanity check document for testing retrieval.", "source": "setup_test", "chunk_id": 0}]
    test_embed = get_batch_embeddings([test_chunk[0]["content"]])
    add_chunks(test_chunk, test_embed)

    query_vec  = get_text_embedding("sanity check retrieval test")
    results    = query_similar(query_vec, top_k=1)

    if results and results[0]["source"] == "setup_test":
        logger.success("Sanity check passed: insert + retrieval works correctly.")
    else:
        logger.error("Sanity check FAILED: could not retrieve the test document.")
        sys.exit(1)

    logger.success("Vector DB setup complete.")


if __name__ == "__main__":
    main()
