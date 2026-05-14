"""
FastAPI endpoint tests using TestClient (no real HTTP server needed).
Run with: pytest tests/
"""

import sys
import io
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "openai_available" in data


class TestStatsEndpoint:
    def test_stats_structure(self):
        resp = client.get("/api/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "collection_name" in data
        assert "total_documents" in data


class TestIngestEndpoint:
    def test_ingest_text_file(self):
        text_content = b"This is a test document about fire safety procedures.\n" * 20
        resp = client.post(
            "/api/ingest",
            files=[("files", ("test_safety.txt", io.BytesIO(text_content), "text/plain"))],
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_chunks"] >= 1
        assert "test_safety.txt" in data["files"]

    def test_ingest_empty_file_rejected(self):
        # Empty content should still work (0 chunks ingested gracefully)
        resp = client.post(
            "/api/ingest",
            files=[("files", ("empty.txt", io.BytesIO(b""), "text/plain"))],
        )
        # Should not 500 — either 200 with 0 chunks or a graceful response
        assert resp.status_code in (200, 422)


class TestQueryEndpoint:
    """
    These tests require documents to be in the vector store.
    We ingest a small doc first.
    """

    @pytest.fixture(autouse=True)
    def _ingest_test_doc(self):
        content = (
            b"Fire safety regulations require extinguishers every 75 feet. "
            b"All exit doors must be clearly labelled and never blocked. "
        ) * 5
        client.post(
            "/api/ingest",
            files=[("files", ("fire_safety.txt", io.BytesIO(content), "text/plain"))],
        )

    def test_query_returns_answer(self):
        resp = client.post(
            "/api/query",
            data={
                "query":         "What are the fire extinguisher placement requirements?",
                "top_k":         "3",
                "run_llm_judge": "false",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "answer"           in data
        assert "evaluation"       in data
        assert "retrieved_chunks" in data
        assert "experiment_id"    in data

    def test_query_evaluation_scores_in_range(self):
        resp = client.post(
            "/api/query",
            data={
                "query":         "Are exits required to be labelled?",
                "top_k":         "3",
                "run_llm_judge": "false",
            },
        )
        assert resp.status_code == 200
        ev = resp.json()["evaluation"]
        assert 0.0 <= ev["relevance"]["score"]        <= 1.0
        assert 0.0 <= ev["faithfulness"]["score"]     <= 1.0
        assert 0.0 <= ev["context_coverage"]["score"] <= 1.0
        assert 0.0 <= ev["composite_score"]           <= 1.0
