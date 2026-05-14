"""
Pipeline Visualisation Component
==================================
Renders a waterfall chart of retrieval pipeline stages and their latencies,
plus a table showing what each advanced step contributed.
"""

from typing import Optional
import streamlit as st
import plotly.graph_objects as go


def render_pipeline_viz(retrieval_trace: dict, timings: dict):
    """
    Render a full pipeline visualisation:
      1. Waterfall latency chart for all stages
      2. Advanced features summary (what fired, what counts)
      3. Condensed query + HyDE passage display
    """
    with st.expander("Pipeline Trace", expanded=False):
        _render_latency_waterfall(timings)
        _render_feature_table(retrieval_trace, timings)

        # Show HyDE hypothetical document
        hyde_doc = retrieval_trace.get("hyde_doc")
        if hyde_doc:
            st.markdown("**HyDE Hypothetical Passage:**")
            st.info(hyde_doc)

        # Show condensed query (if changed)
        condensed = retrieval_trace.get("condensed_query")
        if condensed:
            st.markdown("**Condensed Query (for retrieval):**")
            st.caption(condensed)

        # Show multi-query variations
        multi_queries = retrieval_trace.get("multi_queries", [])
        if multi_queries and len(multi_queries) > 1:
            st.markdown("**Multi-Query Variations:**")
            for i, q in enumerate(multi_queries):
                st.caption(f"{i}. {q}")


def _render_latency_waterfall(timings: dict):
    """Horizontal bar chart of per-stage latencies."""
    # Map timing keys to display labels
    stage_map = {
        "captioning_s":     "Image Captioning (BLIP)",
        "ret_hyde_s":        "HyDE Generation",
        "ret_multi_query_s": "Multi-Query Expansion",
        "ret_dense_s":       "Dense Retrieval (ChromaDB)",
        "ret_bm25_s":        "BM25 Sparse Retrieval",
        "ret_fusion_s":      "RRF Fusion",
        "ret_rerank_s":      "Cross-Encoder Re-rank",
        "ret_mmr_s":         "MMR Diversity",
        "ret_compress_s":    "Contextual Compression",
        "generation_s":      "LLM Generation",
    }

    labels, values, colors = [], [], []
    color_map = {
        "Image Captioning": "#4C78A8",
        "HyDE":            "#F58518",
        "Multi-Query":     "#E45756",
        "Dense":           "#72B7B2",
        "BM25":            "#54A24B",
        "RRF":             "#EECA3B",
        "Cross-Encoder":   "#B279A2",
        "MMR":             "#FF9DA6",
        "Compression":     "#9D755D",
        "LLM":             "#BAB0AC",
    }

    for key, label in stage_map.items():
        val = timings.get(key)
        if val and val > 0:
            labels.append(label)
            values.append(round(val * 1000))   # ms
            # Pick colour by partial match
            color = "#AEC6CF"
            for k, c in color_map.items():
                if k.lower() in label.lower():
                    color = c
                    break
            colors.append(color)

    if not labels:
        st.caption("No timing data available yet.")
        return

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v}ms" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Pipeline Stage Latency (ms)",
        xaxis_title="Time (ms)",
        height=max(200, len(labels) * 35),
        margin=dict(l=180, r=60, t=40, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_feature_table(retrieval_trace: dict, timings: dict):
    """Table showing which advanced features fired and their outputs."""
    import pandas as pd

    rows = [
        {
            "Feature":    "HyDE",
            "Status":     "✅ Active" if retrieval_trace.get("hyde_doc") else "⚪ Skipped",
            "Output":     "Hypothetical passage generated" if retrieval_trace.get("hyde_doc") else "—",
            "Time (ms)":  round(timings.get("ret_hyde_s", 0) * 1000),
        },
        {
            "Feature":    "Multi-Query",
            "Status":     "✅ Active" if retrieval_trace.get("multi_queries") else "⚪ Skipped",
            "Output":     f"{len(retrieval_trace.get('multi_queries', []))} variations",
            "Time (ms)":  round(timings.get("ret_multi_query_s", 0) * 1000),
        },
        {
            "Feature":    "BM25 Hybrid",
            "Status":     "✅ Active" if retrieval_trace.get("bm25_candidate_count") else "⚪ Skipped",
            "Output":     f"{retrieval_trace.get('bm25_candidate_count', 0)} candidates",
            "Time (ms)":  round(timings.get("ret_bm25_s", 0) * 1000),
        },
        {
            "Feature":    "RRF Fusion",
            "Status":     "✅ Active" if retrieval_trace.get("fused_candidate_count") else "⚪ Skipped",
            "Output":     f"{retrieval_trace.get('fused_candidate_count', 0)} unique after merge",
            "Time (ms)":  round(timings.get("ret_fusion_s", 0) * 1000),
        },
        {
            "Feature":    "Cross-Encoder",
            "Status":     "✅ Active" if retrieval_trace.get("reranked_count") else "⚪ Skipped",
            "Output":     f"{retrieval_trace.get('reranked_count', 0)} re-scored",
            "Time (ms)":  round(timings.get("ret_rerank_s", 0) * 1000),
        },
        {
            "Feature":    "MMR Diversity",
            "Status":     "✅ Active" if retrieval_trace.get("final_chunk_count") else "⚪ Skipped",
            "Output":     f"{retrieval_trace.get('final_chunk_count', 0)} diverse chunks",
            "Time (ms)":  round(timings.get("ret_mmr_s", 0) * 1000),
        },
        {
            "Feature":    "Compression",
            "Status":     "✅ Active" if retrieval_trace.get("compressed_count") else "⚪ Skipped",
            "Output":     f"{retrieval_trace.get('compressed_count', 0)} chunks compressed",
            "Time (ms)":  round(timings.get("ret_compress_s", 0) * 1000),
        },
    ]

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
