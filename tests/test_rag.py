"""
Tests for RAG pipeline components.
Run with: pytest tests/
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Text Processor Tests ─────────────────────────────────────────────────────

class TestTextProcessor:
    def test_chunk_text_basic(self):
        from backend.models.text_processor import chunk_text
        text   = "This is a sample document. " * 50   # ~1350 chars
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20, source="test.txt")
        assert len(chunks) > 1
        assert all("content" in c and "source" in c and "chunk_id" in c for c in chunks)
        assert all(c["source"] == "test.txt" for c in chunks)

    def test_chunk_ids_sequential(self):
        from backend.models.text_processor import chunk_text
        text   = "word " * 300
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=10, source="seq.txt")
        ids = [c["chunk_id"] for c in chunks]
        assert ids == list(range(len(ids))), "Chunk IDs must be sequential"

    def test_get_text_embedding_returns_list(self):
        from backend.models.text_processor import get_text_embedding
        vec = get_text_embedding("hello world")
        assert isinstance(vec, list)
        assert len(vec) == 384    # all-MiniLM-L6-v2 dimension
        assert all(isinstance(v, float) for v in vec)

    def test_embedding_normalised(self):
        """Embeddings should be approximately unit vectors."""
        from backend.models.text_processor import get_text_embedding
        import math
        vec  = get_text_embedding("normalisation test")
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-4, f"Expected unit vector, got norm={norm}"

    def test_batch_embeddings_shape(self):
        from backend.models.text_processor import get_batch_embeddings
        texts = ["first document", "second document", "third document"]
        vecs  = get_batch_embeddings(texts)
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)


# ─── Document Store Tests ─────────────────────────────────────────────────────

class TestDocumentStore:
    """Uses a temporary in-memory ChromaDB collection to avoid polluting production DB."""

    @pytest.fixture(autouse=True)
    def _patch_settings(self, tmp_path, monkeypatch):
        """Redirect ChromaDB to a temp directory and use a test collection name."""
        from backend import config
        monkeypatch.setattr(config.settings, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
        monkeypatch.setattr(config.settings, "COLLECTION_NAME", "test_collection")
        # Reset singletons so the patched settings take effect
        import backend.rag.document_store as ds
        ds._client     = None
        ds._collection = None
        yield
        ds._client     = None
        ds._collection = None

    def test_add_and_query_chunks(self):
        from backend.rag.document_store import add_chunks, query_similar
        from backend.models.text_processor import get_batch_embeddings, get_text_embedding

        chunks = [
            {"content": "Python is a high-level programming language.", "source": "prog.txt", "chunk_id": 0},
            {"content": "Machine learning uses statistics to learn from data.", "source": "ml.txt",   "chunk_id": 0},
        ]
        embeddings = get_batch_embeddings([c["content"] for c in chunks])
        add_chunks(chunks, embeddings)

        q_vec   = get_text_embedding("programming language syntax")
        results = query_similar(q_vec, top_k=2)
        assert len(results) >= 1
        # The Python chunk should be most similar
        assert "Python" in results[0]["content"]

    def test_upsert_is_idempotent(self):
        from backend.rag.document_store import add_chunks, collection_stats
        from backend.models.text_processor import get_batch_embeddings

        chunk = [{"content": "Upsert should not duplicate.", "source": "dup.txt", "chunk_id": 0}]
        emb   = get_batch_embeddings([chunk[0]["content"]])
        add_chunks(chunk, emb)
        add_chunks(chunk, emb)   # second insert
        stats = collection_stats()
        assert stats["total_documents"] == 1


# ─── Evaluation Metrics Tests ─────────────────────────────────────────────────

class TestEvaluationMetrics:
    CHUNKS = [
        {"content": "Fire extinguishers must be placed every 75 feet in commercial buildings.", "source": "safety.txt", "chunk_id": 0},
        {"content": "All exits must be clearly marked and unobstructed at all times.",           "source": "safety.txt", "chunk_id": 1},
    ]

    def test_relevance_score_range(self):
        from backend.evaluation.metrics import compute_relevance_score
        score, details = compute_relevance_score("fire safety equipment", self.CHUNKS)
        assert 0.0 <= score <= 1.0
        assert len(details["per_chunk_scores"]) == len(self.CHUNKS)

    def test_faithfulness_fully_grounded_answer(self):
        from backend.evaluation.metrics import compute_faithfulness_score
        # Answer paraphrases the context closely
        answer = "Fire extinguishers are required every 75 feet and all exits must be unobstructed."
        score, details = compute_faithfulness_score(answer, self.CHUNKS)
        assert score > 0.5, f"Expected high faithfulness, got {score}"

    def test_faithfulness_empty_answer(self):
        from backend.evaluation.metrics import compute_faithfulness_score
        score, _ = compute_faithfulness_score("", self.CHUNKS)
        assert score == 0.0

    def test_context_coverage(self):
        from backend.evaluation.metrics import compute_context_coverage
        answer = "Buildings need fire extinguishers and clearly marked exits."
        score, details = compute_context_coverage(answer, self.CHUNKS)
        assert 0.0 <= score <= 1.0

    def test_compute_all_metrics_keys(self):
        from backend.evaluation.metrics import compute_all_metrics
        metrics = compute_all_metrics(
            query="fire safety",
            answer="Fire extinguishers are required every 75 feet.",
            chunks=self.CHUNKS,
            timings={"total_s": 1.0, "retrieval_s": 0.1, "generation_s": 0.9},
            llm_usage={"model": "test", "total_tokens": 50},
        )
        assert "relevance"        in metrics
        assert "faithfulness"     in metrics
        assert "context_coverage" in metrics
        assert "composite_score"  in metrics
        assert "latency"          in metrics
