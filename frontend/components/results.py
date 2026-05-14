"""
Results Display Components — v2 (Advanced RAG)
=============================================
Renders the full evaluation dashboard:
  Row 1 — Core metrics  (Relevance, Faithfulness, Context Coverage, Composite)
  Row 2 — RAGAS metrics (Context Precision, Context Recall, Answer Relevancy)
  LLM Judge panel
  Latency breakdown
"""

from typing import Optional
import streamlit as st
import plotly.graph_objects as go


# ─── Answer Panel ─────────────────────────────────────────────────────────────

def render_answer(answer: str, image_caption: Optional[str] = None, cache_hit: bool = False):
    col1, col2 = st.columns([6, 1])
    with col1:
        st.subheader("Generated Answer")
    with col2:
        if cache_hit:
            st.success("⚡ Cache Hit")

    if image_caption:
        st.info(f"**Image Caption (BLIP):** {image_caption}")
    st.markdown(answer)


# ─── Retrieved Context ────────────────────────────────────────────────────────

def render_retrieved_context(chunks: list):
    st.subheader(f"Retrieved Context ({len(chunks)} chunks)")
    if not chunks:
        st.warning("No chunks retrieved — ingest documents first.")
        return

    for i, chunk in enumerate(chunks, 1):
        sim     = chunk.get("similarity", 0.0)
        rerank  = chunk.get("rerank_score")
        src     = chunk.get("source", "unknown")
        mmr_rank = chunk.get("mmr_rank", "")
        compressed = chunk.get("compressed", False)

        color = "🟢" if sim > 0.7 else ("🟡" if sim > 0.45 else "🔴")
        tags  = []
        if rerank   is not None: tags.append(f"rerank={rerank:.2f}")
        if mmr_rank:             tags.append(f"MMR#{mmr_rank}")
        if compressed:           tags.append("compressed")

        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        label = f"{color} [{i}] {src}  —  sim={sim:.3f}{tag_str}"

        with st.expander(label):
            if compressed and chunk.get("original_content"):
                st.caption("Compressed — showing relevant sentences only")
            st.markdown(chunk.get("content", ""))


# ─── Gauge helper ─────────────────────────────────────────────────────────────

def _gauge(value: float, label: str, color: str = "#4C78A8") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        title={"text": label, "font": {"size": 12}},
        number={"suffix": "%", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  40], "color": "#ffcccc"},
                {"range": [40, 70], "color": "#fff3cc"},
                {"range": [70,100], "color": "#ccffcc"},
            ],
        },
    ))
    fig.update_layout(height=180, margin=dict(l=15, r=15, t=45, b=5))
    return fig


# ─── Evaluation Scores ────────────────────────────────────────────────────────

def render_evaluation_scores(evaluation: dict):
    st.subheader("Evaluation Scores")

    # ── Row 1: Core metrics ───────────────────────────────────────────────────
    st.markdown("**Core Metrics**")
    rel   = evaluation.get("relevance",        {}).get("score", 0)
    faith = evaluation.get("faithfulness",     {}).get("score", 0)
    cov   = evaluation.get("context_coverage", {}).get("score", 0)
    comp  = evaluation.get("composite_score",  0)

    c1, c2, c3, c4 = st.columns(4)
    c1.plotly_chart(_gauge(rel,   "Relevance",    "#4C78A8"), use_container_width=True)
    c2.plotly_chart(_gauge(faith, "Faithfulness", "#F58518"), use_container_width=True)
    c3.plotly_chart(_gauge(cov,   "Ctx Coverage", "#54A24B"), use_container_width=True)
    c4.plotly_chart(_gauge(comp,  "Composite",    "#B279A2"), use_container_width=True)

    # ── Row 2: RAGAS metrics ──────────────────────────────────────────────────
    precision  = evaluation.get("context_precision",  {}).get("score")
    recall     = evaluation.get("context_recall",     {}).get("score")
    relevancy  = evaluation.get("answer_relevancy",   {}).get("score")

    if any(v is not None for v in [precision, recall, relevancy]):
        st.markdown("**RAGAS Metrics**")
        r1, r2, r3, r4 = st.columns(4)
        if precision  is not None:
            r1.plotly_chart(_gauge(precision,  "Ctx Precision",    "#E45756"), use_container_width=True)
        if recall     is not None:
            r2.plotly_chart(_gauge(recall,     "Ctx Recall",       "#72B7B2"), use_container_width=True)
        if relevancy  is not None:
            r3.plotly_chart(_gauge(relevancy,  "Answer Relevancy", "#EECA3B"), use_container_width=True)
        r4.empty()

    # ── Explanations ──────────────────────────────────────────────────────────
    with st.expander("Score Explanations"):
        for key, label in [
            ("relevance",         "Relevance"),
            ("faithfulness",      "Faithfulness"),
            ("context_coverage",  "Context Coverage"),
            ("context_precision", "Context Precision (RAGAS)"),
            ("context_recall",    "Context Recall (RAGAS)"),
            ("answer_relevancy",  "Answer Relevancy (RAGAS)"),
        ]:
            m = evaluation.get(key, {})
            if m:
                st.markdown(f"**{label}:** {m.get('explanation', 'N/A')}")

    # ── LLM Judge ─────────────────────────────────────────────────────────────
    llm_judge = evaluation.get("llm_judge")
    if llm_judge:
        st.markdown("---")
        st.subheader("LLM-as-Judge")
        faith_j = llm_judge.get("faithfulness", {})
        qual_j  = llm_judge.get("quality",      {})

        j1, j2 = st.columns(2)
        with j1:
            st.metric("Faithfulness (LLM)", f"{faith_j.get('faithfulness_score', '?')}/10")
            if faith_j.get("unsupported_claims"):
                st.error("Unsupported claims:")
                for c in faith_j["unsupported_claims"]:
                    st.caption(f"• {c}")
            st.caption(faith_j.get("reasoning", ""))

        with j2:
            st.metric("Quality (LLM)", f"{qual_j.get('overall_score', '?')}/10")
            sc1, sc2 = st.columns(2)
            for i, (dim, lbl) in enumerate([
                ("accuracy", "Accuracy"), ("completeness", "Complete"),
                ("clarity",  "Clarity"),  ("conciseness",  "Concise"),
            ]):
                [sc1, sc2][i % 2].metric(lbl, f"{qual_j.get(dim,'?')}/10")
            st.caption(qual_j.get("reasoning", ""))


# ─── Latency & Usage ─────────────────────────────────────────────────────────

def render_latency_info(evaluation: dict):
    lat   = evaluation.get("latency",     {})
    usage = evaluation.get("token_usage", {})

    with st.expander("Latency & Token Usage"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total",      f"{lat.get('total_s','?')}s")
        c2.metric("Caption",    f"{lat.get('captioning_s', 0)}s")
        c3.metric("Retrieval",  f"{lat.get('retrieval_s','?')}s")
        c4.metric("Generation", f"{lat.get('generation_s','?')}s")
        if usage.get("total_tokens"):
            t1, t2, t3 = st.columns(3)
            t1.metric("Prompt Tokens",     usage.get("prompt_tokens",     "?"))
            t2.metric("Completion Tokens", usage.get("completion_tokens", "?"))
            t3.metric("Total Tokens",      usage.get("total_tokens",      "?"))
