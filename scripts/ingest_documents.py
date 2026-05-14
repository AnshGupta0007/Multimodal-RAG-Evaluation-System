"""
Document Ingestion Script
=========================
Reads all documents from data/sample_docs/ (and any additional paths
passed as command-line arguments), chunks them, generates embeddings,
and stores them in ChromaDB.

Usage:
    # Ingest all sample docs
    python scripts/ingest_documents.py

    # Ingest specific files
    python scripts/ingest_documents.py path/to/doc1.txt path/to/doc2.pdf

    # Reset the collection first, then ingest
    python scripts/ingest_documents.py --reset
"""

import sys
import argparse
from pathlib import Path

# ── Ensure project root is on the path ───────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger
from backend.config import settings
from backend.models.text_processor import process_document, get_batch_embeddings
from backend.rag.document_store import add_chunks, collection_stats, reset_collection


# ─── Helpers ──────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

def discover_documents(directory: Path) -> list[Path]:
    """Return all supported document files under `directory`."""
    docs = []
    for ext in SUPPORTED_EXTENSIONS:
        docs.extend(directory.glob(f"**/*{ext}"))
    return sorted(docs)


def ingest_file(path: Path) -> int:
    """
    Chunk, embed, and store a single document.

    Returns the number of chunks added.
    """
    logger.info(f"Processing: {path.name}")
    try:
        chunks = process_document(
            str(path),
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
    except Exception as exc:
        logger.error(f"Failed to read '{path}': {exc}")
        return 0

    if not chunks:
        logger.warning(f"No chunks produced for '{path}'")
        return 0

    texts      = [c["content"] for c in chunks]
    embeddings = get_batch_embeddings(texts)
    added      = add_chunks(chunks, embeddings)

    logger.success(f"  ✓ {added} chunks ingested from '{path.name}'")
    return added


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or directories to ingest (default: data/sample_docs/)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset the vector store before ingesting.",
    )
    args = parser.parse_args()

    if args.reset:
        logger.warning("Resetting vector store…")
        reset_collection()

    # Resolve target paths
    if args.paths:
        targets = [Path(p) for p in args.paths]
    else:
        targets = [PROJECT_ROOT / "data" / "sample_docs"]

    # Collect all files
    all_files: list[Path] = []
    for target in targets:
        target = target.resolve()
        if target.is_file() and target.suffix.lower() in SUPPORTED_EXTENSIONS:
            all_files.append(target)
        elif target.is_dir():
            found = discover_documents(target)
            logger.info(f"Found {len(found)} documents in '{target}'")
            all_files.extend(found)
        else:
            logger.warning(f"Skipping unrecognised path: {target}")

    if not all_files:
        logger.warning("No documents to ingest.")
        return

    logger.info(f"Ingesting {len(all_files)} file(s)…")
    total_chunks = 0
    for doc_path in all_files:
        total_chunks += ingest_file(doc_path)

    # Final stats
    stats = collection_stats()
    logger.success(
        f"\n{'='*50}\n"
        f"Ingestion complete!\n"
        f"  Files processed : {len(all_files)}\n"
        f"  Chunks added    : {total_chunks}\n"
        f"  Total in DB     : {stats['total_documents']}\n"
        f"  DB location     : {stats['persist_dir']}\n"
        f"{'='*50}"
    )


if __name__ == "__main__":
    main()
