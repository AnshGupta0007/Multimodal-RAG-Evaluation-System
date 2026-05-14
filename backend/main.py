"""
FastAPI Backend — Advanced Multimodal RAG Evaluation System
===========================================================
Endpoints:
  POST   /api/query          — Full RAG pipeline + evaluation
  POST   /api/stream         — SSE streaming answer endpoint
  POST   /api/ingest         — Ingest documents into vector store
  GET    /api/stats          — Collection + cache statistics
  GET    /api/history        — Experiment history
  POST   /api/compare        — Side-by-side model comparison
  DELETE /api/reset          — Reset vector store
  POST   /api/session/clear  — Clear conversation session
  GET    /api/cache/stats    — Semantic cache statistics
  DELETE /api/cache/clear    — Clear semantic cache
"""

import io
import os
import sys
import uuid
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.config import settings
from backend.rag.pipeline import run_rag_pipeline
from backend.evaluation.metrics import compute_all_metrics
from backend.evaluation.judge import judge_faithfulness, judge_answer_quality
from backend.evaluation.logger import log_experiment, get_all_experiments
from backend.rag.document_store import collection_stats, reset_collection, add_chunks
from backend.rag.bm25_store import rebuild_index as rebuild_bm25
from backend.rag.semantic_cache import cache_stats, clear_cache
from backend.rag.conversation_memory import clear_session
from backend.models.text_processor import process_document, get_batch_embeddings


# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Advanced Multimodal RAG Evaluation System",
    description=(
        "Multimodal RAG with HyDE, multi-query, BM25 hybrid search, "
        "cross-encoder re-ranking, MMR, contextual compression, RAGAS metrics, "
        "streaming, and conversation memory."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Startup ──────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Pre-warm BM25 index on server start."""
    try:
        rebuild_bm25()
    except Exception as exc:
        logger.warning(f"BM25 index warm-up failed (will retry on first query): {exc}")


# ─── Schemas ──────────────────────────────────────────────────────────────────

class QueryResponse(BaseModel):
    query:            str
    image_caption:    Optional[str]
    answer:           str
    retrieved_chunks: List[dict]
    evaluation:       dict
    timings:          dict
    retrieval_trace:  dict
    experiment_id:    str
    session_id:       str
    cache_hit:        bool


class IngestResponse(BaseModel):
    message:      str
    files:        List[str]
    total_chunks: int


class CompareResponse(BaseModel):
    query:   str
    results: List[dict]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status":          "ok",
        "openai_available": settings.openai_available,
        "advanced_features": {
            "hyde":        settings.HYDE_ENABLED,
            "multi_query": settings.MULTI_QUERY_ENABLED,
            "bm25":        settings.BM25_ENABLED,
            "reranker":    settings.RERANKER_ENABLED,
            "mmr":         settings.MMR_ENABLED,
            "compression": settings.COMPRESSION_ENABLED,
            "cache":       settings.SEMANTIC_CACHE_ENABLED,
            "ragas":       settings.RAGAS_ENABLED,
        }
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(
    query:          str                  = Form(...),
    image:          Optional[UploadFile] = File(None),
    top_k:          int                  = Form(default=5),
    model_override: Optional[str]        = Form(default=None),
    run_llm_judge:  bool                 = Form(default=True),
    session_id:     Optional[str]        = Form(default=None),
):
    """
    Main RAG endpoint. Runs the full advanced pipeline:
    cache check → caption → HyDE+BM25+multi-query+RRF+rerank+MMR+compress → LLM → evaluate.
    """
    # Generate session ID if not provided
    if not session_id:
        session_id = str(uuid.uuid4())

    # Read image bytes
    image_bytes: Optional[bytes] = None
    if image and image.filename:
        image_bytes = await image.read()
        logger.info(f"Image: {image.filename} ({len(image_bytes):,} bytes)")

    # ── Pipeline ──────────────────────────────────────────────────────────────
    try:
        pipeline_result = run_rag_pipeline(
            query=query,
            image_bytes=image_bytes,
            top_k=top_k,
            model_override=model_override or None,
            session_id=session_id,
        )
    except Exception as exc:
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    metrics = compute_all_metrics(
        query=query,
        answer=pipeline_result["answer"],
        chunks=pipeline_result["retrieved_chunks"],
        timings=pipeline_result["timings"],
        llm_usage=pipeline_result["llm_usage"],
    )

    if run_llm_judge and settings.openai_available and not pipeline_result.get("cache_hit"):
        faith  = judge_faithfulness(pipeline_result["answer"], pipeline_result["retrieved_chunks"])
        qual   = judge_answer_quality(query, pipeline_result["answer"], pipeline_result["retrieved_chunks"])
        metrics["llm_judge"] = {"faithfulness": faith, "quality": qual}

    # ── Log ───────────────────────────────────────────────────────────────────
    exp_id = log_experiment(
        query=query,
        answer=pipeline_result["answer"],
        metrics=metrics,
        image_caption=pipeline_result.get("image_caption"),
        model=pipeline_result["llm_usage"].get("model", "unknown"),
        retrieved_count=len(pipeline_result["retrieved_chunks"]),
        tags=["session:" + session_id[:8]],
    )

    return QueryResponse(
        query=query,
        image_caption=pipeline_result.get("image_caption"),
        answer=pipeline_result["answer"],
        retrieved_chunks=pipeline_result["retrieved_chunks"],
        evaluation=metrics,
        timings=pipeline_result["timings"],
        retrieval_trace=pipeline_result.get("retrieval_trace", {}),
        experiment_id=exp_id,
        session_id=session_id,
        cache_hit=pipeline_result.get("cache_hit", False),
    )


@app.post("/api/stream")
async def stream_endpoint(
    query:          str                  = Form(...),
    image:          Optional[UploadFile] = File(None),
    top_k:          int                  = Form(default=5),
    model_override: Optional[str]        = Form(default=None),
    session_id:     Optional[str]        = Form(default=None),
):
    """
    Streaming answer endpoint using Server-Sent Events.
    Tokens are yielded as they are generated by the LLM.

    Runs retrieval synchronously first, then streams generation.

    SSE format:
      data: <token>\n\n
      data: [DONE]\n\n   (signals end of stream)
    """
    if not session_id:
        session_id = str(uuid.uuid4())

    image_bytes: Optional[bytes] = None
    if image and image.filename:
        image_bytes = await image.read()

    # Run retrieval synchronously (fast, no streaming needed here)
    try:
        from backend.rag.retriever import retrieve
        from backend.models.image_processor import generate_caption, generate_caption_gpt4v, load_image_from_bytes
        from backend.rag.conversation_memory import get_history, add_turn
        from backend.rag.stream_generator import stream_answer

        image_caption = None
        if image_bytes:
            try:
                img = load_image_from_bytes(image_bytes)
                if settings.USE_GPT4_VISION and settings.openai_available:
                    image_caption = generate_caption_gpt4v(img, query=query)
                else:
                    image_caption = generate_caption(img, conditional_text=query)
            except Exception:
                pass

        chunks, scores, trace = retrieve(
            query=query, image_caption=image_caption, top_k=top_k, session_id=session_id
        )
        history = get_history(session_id)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    async def event_generator():
        full_answer = []
        try:
            async for token in stream_answer(
                question=query,
                chunks=chunks,
                image_caption=image_caption,
                model_override=model_override or None,
                history=history,
            ):
                full_answer.append(token)
                # Escape newlines for SSE
                safe = token.replace("\n", "\\n")
                yield f"data: {safe}\n\n"
        finally:
            # Update conversation memory after stream completes
            if full_answer:
                add_turn(session_id, "user",      query)
                add_turn(session_id, "assistant", "".join(full_answer))
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Session-Id": session_id,
        },
    )


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_documents(files: List[UploadFile] = File(...)):
    """Ingest uploaded documents. Rebuilds BM25 index after ingestion."""
    import tempfile

    total_chunks    = 0
    processed_files = []

    for uploaded_file in files:
        if not uploaded_file.filename:
            continue
        suffix = Path(uploaded_file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await uploaded_file.read())
            tmp_path = tmp.name

        try:
            chunks = process_document(
                tmp_path,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )
            for chunk in chunks:
                chunk["source"] = uploaded_file.filename

            embeddings = get_batch_embeddings([c["content"] for c in chunks])
            add_chunks(chunks, embeddings)
            total_chunks += len(chunks)
            processed_files.append(uploaded_file.filename)
            logger.info(f"Ingested {len(chunks)} chunks from '{uploaded_file.filename}'")
        except Exception as exc:
            logger.error(f"Ingestion failed for '{uploaded_file.filename}': {exc}")
            raise HTTPException(status_code=422, detail=str(exc))
        finally:
            os.unlink(tmp_path)

    # Rebuild BM25 after new documents are added
    try:
        rebuild_bm25()
    except Exception as exc:
        logger.warning(f"BM25 rebuild after ingest failed: {exc}")

    return IngestResponse(
        message=f"Ingested {total_chunks} chunks from {len(processed_files)} file(s).",
        files=processed_files,
        total_chunks=total_chunks,
    )


@app.get("/api/stats")
def get_stats():
    """Collection + cache + BM25 statistics."""
    from backend.rag.bm25_store import get_corpus_size
    db_stats    = collection_stats()
    c_stats     = cache_stats()
    return {
        **db_stats,
        "bm25_corpus_size": get_corpus_size(),
        "semantic_cache":   c_stats,
    }


@app.get("/api/history")
def get_history_endpoint(limit: int = 50):
    experiments = get_all_experiments(limit=limit)
    return {"experiments": experiments, "count": len(experiments)}


@app.post("/api/compare", response_model=CompareResponse)
async def compare_models(
    query:   str                  = Form(...),
    image:   Optional[UploadFile] = File(None),
    models:  str                  = Form(default="gpt-3.5-turbo,gpt-4"),
    top_k:   int                  = Form(default=5),
):
    """Run the same query through multiple models side-by-side."""
    image_bytes: Optional[bytes] = None
    if image and image.filename:
        image_bytes = await image.read()

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    results    = []

    for model_name in model_list:
        try:
            pr = run_rag_pipeline(
                query=query,
                image_bytes=image_bytes,
                top_k=top_k,
                model_override=model_name,
            )
            metrics = compute_all_metrics(
                query=query,
                answer=pr["answer"],
                chunks=pr["retrieved_chunks"],
                timings=pr["timings"],
                llm_usage=pr["llm_usage"],
            )
            results.append({
                "model":           model_name,
                "answer":          pr["answer"],
                "timings":         pr["timings"],
                "evaluation":      metrics,
                "retrieval_trace": pr.get("retrieval_trace", {}),
            })
        except Exception as exc:
            logger.error(f"{model_name} failed: {exc}")
            results.append({"model": model_name, "error": str(exc), "answer": None})

    return CompareResponse(query=query, results=results)


@app.post("/api/session/clear")
def clear_session_endpoint(session_id: str = Form(...)):
    """Clear conversation history for a session."""
    clear_session(session_id)
    return {"message": f"Session {session_id[:8]}… cleared"}


@app.get("/api/cache/stats")
def get_cache_stats():
    """Semantic cache statistics."""
    return cache_stats()


@app.delete("/api/cache/clear")
def clear_cache_endpoint():
    """Clear the semantic cache."""
    count = clear_cache()
    return {"message": f"Cleared {count} cache entries"}


@app.delete("/api/reset")
def reset_vector_store():
    """Reset the vector store and BM25 index. Dev only."""
    reset_collection()
    rebuild_bm25()
    return {"message": "Vector store and BM25 index reset."}


# ─── Dev server ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=True,
        reload_dirs=["backend", "frontend"],
        log_level="info",
    )
