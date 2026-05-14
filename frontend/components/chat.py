"""
Multi-Turn Chat Component
==========================
Renders a persistent conversation interface in Streamlit.
Maintains session_id and message history in st.session_state.
"""

import uuid
import requests
import streamlit as st
from typing import Optional


BACKEND_URL = "http://localhost:8000"


def _init_session():
    """Initialise session state for chat."""
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = str(uuid.uuid4())
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "chat_context" not in st.session_state:
        st.session_state.chat_context = []   # list of retrieved chunks per turn


def render_chat_interface(top_k: int = 5, model: Optional[str] = None):
    """
    Render a full multi-turn chat interface.

    Maintains conversation state across Streamlit reruns using session_state.
    Each user message triggers the RAG pipeline with conversation context,
    and the assistant response is displayed with evaluation scores inline.
    """
    _init_session()

    session_id = st.session_state.chat_session_id

    # ── Session controls ──────────────────────────────────────────────────────
    col1, col2 = st.columns([4, 1])
    with col1:
        st.caption(f"Session: `{session_id[:16]}…`")
    with col2:
        if st.button("New Session", use_container_width=True):
            st.session_state.chat_session_id = str(uuid.uuid4())
            st.session_state.chat_messages   = []
            st.session_state.chat_context    = []
            try:
                requests.post(
                    f"{BACKEND_URL}/api/session/clear",
                    data={"session_id": session_id},
                    timeout=5,
                )
            except Exception:
                pass
            st.rerun()

    # ── Render message history ────────────────────────────────────────────────
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show evaluation scores inline for assistant turns
            if msg["role"] == "assistant" and "evaluation" in msg:
                ev = msg["evaluation"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Relevance",    f"{ev.get('relevance',{}).get('score', 0):.2f}")
                c2.metric("Faithfulness", f"{ev.get('faithfulness',{}).get('score', 0):.2f}")
                c3.metric("Composite",    f"{ev.get('composite_score', 0):.2f}")
                if ev.get("cache_hit"):
                    c4.success("Cache Hit")
                else:
                    c4.metric("Latency", f"{ev.get('latency',{}).get('total_s', '?')}s")

    # ── Chat input ────────────────────────────────────────────────────────────
    user_input = st.chat_input("Ask a follow-up question…")

    if user_input:
        # Show user message immediately
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # ── Call backend ──────────────────────────────────────────────────────
        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("Thinking…")

            try:
                resp = requests.post(
                    f"{BACKEND_URL}/api/query",
                    data={
                        "query":         user_input,
                        "top_k":         str(top_k),
                        "run_llm_judge": "false",
                        "session_id":    session_id,
                        **({"model_override": model} if model else {}),
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                result = resp.json()
                answer = result["answer"]
                ev     = result["evaluation"]
                ev["cache_hit"] = result.get("cache_hit", False)

            except requests.exceptions.ConnectionError:
                answer = "Backend is offline. Start it with `uvicorn backend.main:app --reload`."
                ev     = {}
            except Exception as exc:
                answer = f"Error: {exc}"
                ev     = {}

            placeholder.markdown(answer)

            # Inline evaluation metrics
            if ev:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Relevance",    f"{ev.get('relevance',{}).get('score', 0):.2f}")
                c2.metric("Faithfulness", f"{ev.get('faithfulness',{}).get('score', 0):.2f}")
                c3.metric("Composite",    f"{ev.get('composite_score', 0):.2f}")
                if ev.get("cache_hit"):
                    c4.success("Cache Hit")
                else:
                    c4.metric("Latency", f"{ev.get('latency',{}).get('total_s','?')}s")

        # Persist assistant turn
        st.session_state.chat_messages.append({
            "role":       "assistant",
            "content":    answer,
            "evaluation": ev,
        })
