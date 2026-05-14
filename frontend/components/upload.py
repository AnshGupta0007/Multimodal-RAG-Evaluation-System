"""
Upload Components
=================
Reusable Streamlit widgets for:
  - Image upload (returns bytes)
  - Document upload (for ingestion)
  - Text query input
"""

from typing import Optional, List, Tuple
import streamlit as st


def render_image_upload() -> Optional[bytes]:
    """
    Render a file uploader for a single image.

    Returns the raw bytes of the uploaded image, or None if nothing uploaded.
    """
    uploaded = st.file_uploader(
        "Upload an image (optional)",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        help="The image will be captioned automatically using BLIP.",
    )
    if uploaded:
        st.image(uploaded, caption="Uploaded image", use_container_width=True)
        return uploaded.read()
    return None


def render_query_input() -> str:
    """Render a text area for the user query. Returns the query string."""
    return st.text_area(
        "Your question",
        placeholder="e.g. What safety risks are visible in this scene?",
        height=80,
    )


def render_document_upload() -> List[Tuple[str, bytes]]:
    """
    Render a multi-file uploader for documents.

    Returns list of (filename, bytes) tuples.
    """
    uploaded_files = st.file_uploader(
        "Upload documents to add to the knowledge base",
        type=["txt", "pdf", "docx", "md"],
        accept_multiple_files=True,
        help="Supported: .txt, .pdf, .docx, .md",
    )
    results = []
    for f in (uploaded_files or []):
        results.append((f.name, f.read()))
    return results


def render_settings_sidebar() -> dict:
    """
    Render retrieval / model settings in the sidebar.

    Returns a dict of settings values.
    """
    st.sidebar.header("Settings")
    top_k = st.sidebar.slider(
        "Top-K Retrieval", min_value=1, max_value=15, value=5,
        help="Number of context chunks to retrieve.",
    )
    run_judge = st.sidebar.checkbox(
        "Run LLM Judge", value=True,
        help="Run the LLM-as-judge evaluation (requires OpenAI key, adds latency).",
    )
    model = st.sidebar.selectbox(
        "Generation Model",
        options=["gpt-3.5-turbo", "gpt-4", "gpt-4o", "local (flan-t5)"],
        index=0,
    )
    # Map display name → API name
    model_map = {
        "gpt-3.5-turbo": "gpt-3.5-turbo",
        "gpt-4":         "gpt-4",
        "gpt-4o":        "gpt-4o",
        "local (flan-t5)": None,
    }
    return {
        "top_k":       top_k,
        "run_judge":   run_judge,
        "model":       model_map[model],
    }
