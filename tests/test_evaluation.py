"""
Tests for the evaluation judge module (heuristic path, no OpenAI key required).
Run with: pytest tests/
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


SAMPLE_CHUNKS = [
    {
        "content": "Pedestrians must use designated crosswalks and obey traffic signals.",
        "source":  "traffic.txt",
        "chunk_id": 0,
    },
    {
        "content": "Cyclists must wear helmets and obey all traffic signals.",
        "source":  "traffic.txt",
        "chunk_id": 1,
    },
]


class TestJudgeHeuristics:
    """Test the heuristic fallback paths (no OpenAI dependency)."""

    @pytest.fixture(autouse=True)
    def _disable_openai(self, monkeypatch):
        """Ensure OpenAI is not available so heuristics are tested."""
        from backend import config
        monkeypatch.setattr(config.settings, "OPENAI_API_KEY", "")

    def test_faithfulness_returns_score(self):
        from backend.evaluation.judge import judge_faithfulness
        result = judge_faithfulness(
            answer="Pedestrians should cross at crosswalks and follow signals.",
            chunks=SAMPLE_CHUNKS,
        )
        assert "faithfulness_score" in result
        assert 0 <= result["faithfulness_score"] <= 10

    def test_quality_returns_dimensions(self):
        from backend.evaluation.judge import judge_answer_quality
        result = judge_answer_quality(
            question="What should pedestrians do at crossings?",
            answer="Pedestrians must use crosswalks and obey signals.",
            chunks=SAMPLE_CHUNKS,
        )
        assert "overall_score" in result
        assert "reasoning"     in result

    def test_empty_answer_faithfulness(self):
        from backend.evaluation.judge import judge_faithfulness
        result = judge_faithfulness(answer="", chunks=SAMPLE_CHUNKS)
        assert isinstance(result.get("faithfulness_score"), int)


class TestExperimentLogger:
    @pytest.fixture(autouse=True)
    def _use_temp_db(self, tmp_path, monkeypatch):
        from backend import config
        monkeypatch.setattr(
            config.settings,
            "EXPERIMENT_LOG_PATH",
            str(tmp_path / "test_experiments.json"),
        )
        import backend.evaluation.logger as el
        el._db = None
        yield
        el._db = None

    def test_log_and_retrieve(self):
        from backend.evaluation.logger import log_experiment, get_all_experiments
        metrics = {
            "relevance":        {"score": 0.8},
            "faithfulness":     {"score": 0.7},
            "context_coverage": {"score": 0.6},
            "composite_score":  0.73,
            "latency":          {"total_s": 2.1},
        }
        exp_id = log_experiment(
            query="test query",
            answer="test answer",
            metrics=metrics,
            model="gpt-3.5-turbo",
            retrieved_count=3,
        )
        assert len(exp_id) == 36   # UUID format

        experiments = get_all_experiments()
        assert len(experiments) >= 1
        assert experiments[0]["query"] == "test query"

    def test_clear_experiments(self):
        from backend.evaluation.logger import log_experiment, clear_experiments, get_all_experiments
        metrics = {"relevance": {"score": 0.5}, "faithfulness": {"score": 0.5},
                   "context_coverage": {"score": 0.5}, "composite_score": 0.5,
                   "latency": {"total_s": 1.0}}
        log_experiment("q1", "a1", metrics)
        log_experiment("q2", "a2", metrics)
        deleted = clear_experiments()
        assert deleted == 2
        assert len(get_all_experiments()) == 0
