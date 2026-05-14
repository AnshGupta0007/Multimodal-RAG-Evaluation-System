"""
Benchmark Script
================
Runs all queries from data/benchmarks/test_queries.json through the RAG pipeline,
computes evaluation metrics for each, and produces a summary report.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --output results/benchmark_run1.json
    python scripts/benchmark.py --model gpt-4
"""

import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger
from backend.rag.pipeline import run_rag_pipeline
from backend.evaluation.metrics import compute_all_metrics


BENCHMARK_FILE = PROJECT_ROOT / "data" / "benchmarks" / "test_queries.json"


def run_benchmark(model_override: str | None = None, output_path: str | None = None):
    """
    Execute the full benchmark suite and save results.
    """
    with open(BENCHMARK_FILE, "r") as fh:
        queries = json.load(fh)

    logger.info(f"Running {len(queries)} benchmark queries…")
    results = []

    for q in queries:
        qid   = q["id"]
        query = q["query"]
        logger.info(f"[{qid}] {query[:60]}…")

        t_start = time.perf_counter()
        try:
            pipeline_result = run_rag_pipeline(
                query=query,
                image_bytes=None,
                model_override=model_override,
            )
            metrics = compute_all_metrics(
                query=query,
                answer=pipeline_result["answer"],
                chunks=pipeline_result["retrieved_chunks"],
                timings=pipeline_result["timings"],
                llm_usage=pipeline_result["llm_usage"],
            )

            # Simple keyword hit rate for expected answer coverage
            answer_lower = pipeline_result["answer"].lower()
            keywords     = q.get("expected_answer_keywords", [])
            hits         = sum(1 for kw in keywords if kw.lower() in answer_lower)
            keyword_rate = hits / len(keywords) if keywords else None

            results.append({
                "id":            qid,
                "query":         query,
                "answer":        pipeline_result["answer"],
                "metrics":       {
                    "relevance":        metrics["relevance"]["score"],
                    "faithfulness":     metrics["faithfulness"]["score"],
                    "context_coverage": metrics["context_coverage"]["score"],
                    "composite":        metrics["composite_score"],
                    "latency_s":        metrics["latency"]["total_s"],
                },
                "keyword_hit_rate": keyword_rate,
                "status":        "success",
            })
            logger.success(
                f"  composite={metrics['composite_score']:.3f}  "
                f"kw_hits={keyword_rate:.0%}" if keyword_rate is not None else ""
            )

        except Exception as exc:
            logger.error(f"  FAILED: {exc}")
            results.append({"id": qid, "query": query, "status": "error", "error": str(exc)})

    # ── Summary statistics ────────────────────────────────────────────────────
    successful = [r for r in results if r["status"] == "success"]
    if successful:
        avg = lambda key: sum(r["metrics"][key] for r in successful) / len(successful)
        summary = {
            "total_queries":   len(queries),
            "successful":      len(successful),
            "avg_relevance":   round(avg("relevance"),        4),
            "avg_faithfulness":round(avg("faithfulness"),     4),
            "avg_coverage":    round(avg("context_coverage"), 4),
            "avg_composite":   round(avg("composite"),        4),
            "avg_latency_s":   round(avg("latency_s"),        3),
            "avg_kw_hit_rate": round(
                sum(r["keyword_hit_rate"] for r in successful if r.get("keyword_hit_rate") is not None)
                / len(successful), 4
            ),
        }
    else:
        summary = {"error": "All queries failed"}

    report = {
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "model":       model_override or "default",
        "summary":     summary,
        "results":     results,
    }

    # ── Print summary ─────────────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("="*60)
    for k, v in summary.items():
        logger.info(f"  {k:<25}: {v}")
    logger.info("="*60)

    # ── Save to file ──────────────────────────────────────────────────────────
    if output_path:
        out = Path(output_path)
    else:
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = PROJECT_ROOT / "data" / "experiments" / f"benchmark_{ts}.json"

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    logger.success(f"Results saved to: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG evaluation benchmark")
    parser.add_argument("--model",  default=None, help="LLM model to use (e.g. gpt-4)")
    parser.add_argument("--output", default=None, help="Path to save benchmark results JSON")
    args = parser.parse_args()

    run_benchmark(model_override=args.model, output_path=args.output)
