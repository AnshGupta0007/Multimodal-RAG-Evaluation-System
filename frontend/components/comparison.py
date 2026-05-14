"""
Model Comparison Component
==========================
Renders a side-by-side comparison of answers from two or more models,
including a bar chart of evaluation scores for easy visual comparison.
"""

from typing import List
import streamlit as st
import plotly.graph_objects as go


def render_model_comparison(results: List[dict]):
    """
    Render a tabbed side-by-side model comparison.

    Args:
        results: List of model result dicts (from /api/compare).
                 Each dict has: model, answer, timings, evaluation.
    """
    if not results:
        st.info("No comparison results yet.")
        return

    # ── Score radar / bar chart ───────────────────────────────────────────────
    st.subheader("Score Comparison")
    metrics_labels = ["Relevance", "Faithfulness", "Context Coverage", "Composite"]
    metric_keys    = ["relevance", "faithfulness", "context_coverage", "composite_score"]

    fig = go.Figure()
    for r in results:
        if r.get("error"):
            continue
        ev = r.get("evaluation", {})
        scores = []
        for key in metric_keys:
            if key == "composite_score":
                scores.append(ev.get(key, 0))
            else:
                scores.append(ev.get(key, {}).get("score", 0))

        fig.add_trace(go.Bar(
            name=r["model"],
            x=metrics_labels,
            y=[round(s * 100, 1) for s in scores],
        ))

    fig.update_layout(
        barmode="group",
        yaxis_title="Score (%)",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Side-by-side answer columns ───────────────────────────────────────────
    st.subheader("Answers")
    cols = st.columns(len(results))

    for col, r in zip(cols, results):
        with col:
            st.markdown(f"**{r['model']}**")
            if r.get("error"):
                st.error(r["error"])
                continue
            st.markdown(r.get("answer", "No answer"))
            # Latency chip
            total_s = r.get("timings", {}).get("total_s", "?")
            st.caption(f"Latency: {total_s}s")
