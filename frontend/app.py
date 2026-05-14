"""
Advanced Multimodal RAG Evaluation System — Streamlit Dashboard v2
===================================================================
Tabs:
  1. Query     — Run advanced RAG query with full pipeline trace
  2. Chat      — Multi-turn conversation with memory
  3. Ingest    — Upload documents to knowledge base
  4. Compare   — Side-by-side model comparison
  5. History   — Experiment log with charts
  6. About     — System architecture
"""

import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from frontend.components.upload      import render_image_upload, render_query_input, render_document_upload, render_settings_sidebar
from frontend.components.results     import render_answer, render_retrieved_context, render_evaluation_scores, render_latency_info
from frontend.components.comparison  import render_model_comparison
from frontend.components.pipeline_viz import render_pipeline_viz
from frontend.components.chat        import render_chat_interface

# ─── Config ───────────────────────────────────────────────────────────────────

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Advanced Multimodal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stTabs [data-baseweb="tab"]      { border-radius: 6px 6px 0 0; padding: 8px 16px; }
  .stTabs [data-baseweb="tab-list"] { gap: 6px; }
  div[data-testid="metric-container"] > label { font-size: 12px !important; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

sidebar_settings = render_settings_sidebar()

# Backend health + feature flags
try:
    health = requests.get(f"{BACKEND_URL}/health", timeout=3).json()
    adv    = health.get("advanced_features", {})
    st.sidebar.success("Backend: online")
    st.sidebar.info(
        "OpenAI: " + ("✅ Connected" if health.get("openai_available") else "⚠️ Not set")
    )
    with st.sidebar.expander("Advanced Features"):
        for feat, enabled in adv.items():
            icon = "✅" if enabled else "⚪"
            st.sidebar.caption(f"{icon} {feat.replace('_',' ').title()}")
except Exception:
    st.sidebar.error("Backend offline — run:\nuvicorn backend.main:app --reload --reload-dir backend --reload-dir frontend")

# Stats
try:
    stats = requests.get(f"{BACKEND_URL}/api/stats", timeout=3).json()
    st.sidebar.metric("Docs in Vector DB", stats.get("total_documents", "?"))
    st.sidebar.metric("BM25 Index Size",   stats.get("bm25_corpus_size", "?"))
    cache_info = stats.get("semantic_cache", {})
    if cache_info.get("total_entries"):
        st.sidebar.caption(
            f"Cache: {cache_info['total_entries']} entries, "
            f"{cache_info['total_hits']} hits"
        )
except Exception:
    pass


# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab_query, tab_chat, tab_ingest, tab_compare, tab_history, tab_about = st.tabs([
    "🔍 Query", "💬 Chat", "📄 Ingest", "⚖️ Compare", "📊 History", "ℹ️ About"
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Query (with full pipeline trace)
# ════════════════════════════════════════════════════════════════════════════════

with tab_query:
    st.title("Advanced RAG Query")
    st.caption(
        "HyDE + Multi-query + BM25 Hybrid + Cross-Encoder Re-ranking + "
        "MMR + Contextual Compression + RAGAS Evaluation"
    )

    left, right = st.columns([1, 2])
    with left:
        image_bytes = render_image_upload()
    with right:
        query  = render_query_input()
        submit = st.button("Run Query", type="primary", use_container_width=True)

    if submit:
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Running advanced RAG pipeline…"):
                try:
                    files   = {}
                    payload = {
                        "query":         query,
                        "top_k":         str(sidebar_settings["top_k"]),
                        "run_llm_judge": str(sidebar_settings["run_judge"]).lower(),
                    }
                    if sidebar_settings.get("model"):
                        payload["model_override"] = sidebar_settings["model"]
                    if image_bytes:
                        files["image"] = ("image.jpg", image_bytes, "image/jpeg")

                    resp = requests.post(
                        f"{BACKEND_URL}/api/query",
                        data=payload,
                        files=files or None,
                        timeout=180,
                    )
                    resp.raise_for_status()
                    result = resp.json()

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to backend.")
                    st.stop()
                except Exception as exc:
                    st.error(f"Request failed: {exc}")
                    st.stop()

            # ── Display ───────────────────────────────────────────────────────
            st.success(f"Experiment: `{result['experiment_id']}`  |  Session: `{result.get('session_id','')[:8]}…`")
            st.markdown("---")

            render_answer(
                result["answer"],
                result.get("image_caption"),
                cache_hit=result.get("cache_hit", False),
            )
            st.markdown("---")
            render_evaluation_scores(result["evaluation"])
            st.markdown("---")
            render_pipeline_viz(
                result.get("retrieval_trace", {}),
                result["evaluation"].get("latency", result["timings"]),
            )
            render_latency_info(result["evaluation"])
            st.markdown("---")
            render_retrieved_context(result["retrieved_chunks"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Chat (multi-turn conversation)
# ════════════════════════════════════════════════════════════════════════════════

with tab_chat:
    st.title("Multi-Turn Chat")
    st.caption(
        "Ask follow-up questions — the system remembers conversation context. "
        "Follow-up questions are automatically condensed into standalone queries for retrieval."
    )
    render_chat_interface(
        top_k=sidebar_settings["top_k"],
        model=sidebar_settings.get("model"),
    )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Ingest
# ════════════════════════════════════════════════════════════════════════════════

with tab_ingest:
    st.title("Knowledge Base")
    st.caption("Upload documents (.txt, .pdf, .docx). BM25 index is rebuilt automatically after ingestion.")

    doc_files  = render_document_upload()
    ingest_btn = st.button("Ingest Documents", type="primary")

    if ingest_btn:
        if not doc_files:
            st.warning("Please upload at least one document.")
        else:
            with st.spinner(f"Ingesting {len(doc_files)} file(s)…"):
                try:
                    files_payload = [
                        ("files", (name, data, "application/octet-stream"))
                        for name, data in doc_files
                    ]
                    resp = requests.post(
                        f"{BACKEND_URL}/api/ingest",
                        files=files_payload,
                        timeout=180,
                    )
                    resp.raise_for_status()
                    r = resp.json()
                    st.success(r["message"])
                    st.json({"files": r["files"], "total_chunks": r["total_chunks"]})
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.markdown("---")
    st.subheader("Cache & Vector Store Management")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Semantic Cache"):
            try:
                r = requests.delete(f"{BACKEND_URL}/api/cache/clear", timeout=10)
                st.success(r.json().get("message", "Cache cleared"))
            except Exception as exc:
                st.error(str(exc))
    with col2:
        if st.button("Reset Vector Store", type="secondary"):
            try:
                r = requests.delete(f"{BACKEND_URL}/api/reset", timeout=30)
                st.success(r.json().get("message", "Reset done"))
            except Exception as exc:
                st.error(str(exc))


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Compare
# ════════════════════════════════════════════════════════════════════════════════

with tab_compare:
    st.title("Model Comparison")
    cmp_query  = st.text_area("Question", height=80)
    cmp_models = st.text_input("Models (comma-separated)", value="gpt-3.5-turbo,gpt-4")
    cmp_img    = st.file_uploader("Image (optional)", type=["png","jpg","jpeg"], key="cmp_img")
    cmp_btn    = st.button("Compare", type="primary")

    if cmp_btn and cmp_query.strip():
        with st.spinner("Running comparison…"):
            try:
                files = {}
                if cmp_img:
                    files["image"] = (cmp_img.name, cmp_img.read(), "image/jpeg")
                resp = requests.post(
                    f"{BACKEND_URL}/api/compare",
                    data={"query": cmp_query, "models": cmp_models},
                    files=files or None,
                    timeout=180,
                )
                resp.raise_for_status()
                render_model_comparison(resp.json()["results"])
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — History
# ════════════════════════════════════════════════════════════════════════════════

with tab_history:
    st.title("Experiment History")

    try:
        experiments = requests.get(
            f"{BACKEND_URL}/api/history?limit=100", timeout=10
        ).json().get("experiments", [])
    except Exception:
        experiments = []
        st.error("Could not fetch history.")

    if not experiments:
        st.info("No experiments yet.")
    else:
        import pandas as pd
        import plotly.express as px

        rows = []
        for exp in experiments:
            ev = exp.get("evaluation", {})
            rows.append({
                "ID":           exp.get("id", "")[:8],
                "Time":         exp.get("timestamp", "")[:19],
                "Model":        exp.get("model", ""),
                "Query":        exp.get("query", "")[:55] + "…",
                "Relevance":    ev.get("relevance"),
                "Faithfulness": ev.get("faithfulness"),
                "Composite":    ev.get("composite_score"),
                "Latency":      ev.get("total_latency_s"),
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Score trend chart
        if len(df) > 1:
            fig = px.line(
                df.dropna(subset=["Composite"]),
                x="Time", y=["Relevance", "Faithfulness", "Composite"],
                title="Score Trends Over Time",
                labels={"value": "Score", "variable": "Metric"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download CSV", data=df.to_csv(index=False),
            file_name="rag_experiments.csv", mime="text/csv"
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — About
# ════════════════════════════════════════════════════════════════════════════════

with tab_about:
    st.title("System Architecture")
    st.markdown("""
## Advanced Multimodal RAG Evaluation System v2

### Retrieval Pipeline

```
Query + Image
   │
   ├─ [Semantic Cache]   Return immediately if near-duplicate query cached (cosine ≥ 0.95)
   │
   ├─ [BLIP Caption]     Image → natural-language description
   │
   ├─ [HyDE]             Query → hypothetical answer passage → embed for retrieval
   │
   ├─ [Multi-Query]      Query → 3 variations → retrieve for each
   │
   ├─ [Dense Retrieval]  All query texts → ChromaDB cosine search (top-20 each)
   │
   ├─ [BM25 Retrieval]   Query → BM25 keyword search (top-20)
   │
   ├─ [RRF Fusion]       Merge all ranked lists with Reciprocal Rank Fusion
   │
   ├─ [Cross-Encoder]    Re-rank fused pool with joint (query, passage) scoring
   │
   ├─ [MMR]              Select diverse chunks (λ=0.5 relevance/diversity tradeoff)
   │
   └─ [Compression]      Extract only query-relevant sentences from each chunk
```

### Evaluation (7 metrics)

| Metric | Method | Range |
|---|---|---|
| Relevance | cosine(query, chunks) | 0–1 |
| Faithfulness | sentence-level grounding | 0–1 |
| Context Coverage | cosine(answer, chunks) | 0–1 |
| Context Precision (RAGAS) | LLM/embedding judge per chunk | 0–1 |
| Context Recall (RAGAS) | sentence attribution to context | 0–1 |
| Answer Relevancy (RAGAS) | reverse-question similarity | 0–1 |
| Composite | weighted average of above | 0–1 |
| LLM Judge Faithfulness | GPT 0–10 score | 0–10 |
| LLM Judge Quality | GPT accuracy/completeness/clarity | 0–10 |

### Tech Stack

| Component | Technology |
|---|---|
| Image Captioning | BLIP (Salesforce/blip-image-captioning-base) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Dense Retrieval | ChromaDB (persistent, cosine space) |
| Sparse Retrieval | BM25Okapi (rank-bm25) |
| Fusion | Reciprocal Rank Fusion |
| Re-ranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM Generation | OpenAI GPT / flan-t5-base (fallback) |
| Semantic Cache | diskcache + embedding similarity |
| Conversation | In-memory session store with condensation |
| Streaming | FastAPI SSE + async generator |
| Evaluation | Embedding similarity + RAGAS + LLM judge |
| Frontend | Streamlit + Plotly |
| Backend | FastAPI + Uvicorn |
""")
