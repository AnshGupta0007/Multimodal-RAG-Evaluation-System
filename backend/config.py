"""
Central configuration for the Multimodal RAG Evaluation System.
All settings are loaded from environment variables (or .env file).
"""

import os
from pydantic_settings import BaseSettings
from pydantic import field_validator
from loguru import logger


class Settings(BaseSettings):
    # ── OpenAI ────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    OPENAI_EVAL_MODEL: str = "gpt-3.5-turbo"

    # ── HuggingFace ───────────────────────────────────────────────────────────
    HUGGINGFACE_API_TOKEN: str = ""

    # ── Embedding Model ───────────────────────────────────────────────────────
    # sentence-transformers model name (runs locally, no API key needed)
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # ── Image Captioning ──────────────────────────────────────────────────────
    CAPTION_MODEL: str = "Salesforce/blip-image-captioning-base"
    # Set to True to use GPT-4o Vision instead of BLIP (requires OPENAI_API_KEY)
    USE_GPT4_VISION: bool = False
    GPT4_VISION_MODEL: str = "gpt-4o"

    # ── Vector Database ───────────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    COLLECTION_NAME: str = "multimodal_rag"

    # ── RAG Settings ──────────────────────────────────────────────────────────
    TOP_K_RETRIEVAL: int = 5
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # ── Backend Server ────────────────────────────────────────────────────────
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000

    # ── Experiment Logging ────────────────────────────────────────────────────
    EXPERIMENT_LOG_PATH: str = "./data/experiments/experiments.json"

    # ── Advanced Retrieval Strategies ─────────────────────────────────────────
    HYDE_ENABLED: bool = True               # Hypothetical Document Embeddings
    MULTI_QUERY_ENABLED: bool = True        # Generate query variations
    MULTI_QUERY_COUNT: int = 3              # Number of query variations
    BM25_ENABLED: bool = True               # BM25 hybrid search
    RERANKER_ENABLED: bool = True           # Cross-encoder re-ranking
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    MMR_ENABLED: bool = True                # Maximal Marginal Relevance diversity
    MMR_LAMBDA: float = 0.5                 # 1.0=pure relevance, 0.0=pure diversity
    COMPRESSION_ENABLED: bool = True        # Contextual compression of chunks
    TOP_K_CANDIDATES: int = 20             # Larger pool fetched before re-ranking

    # ── Semantic Cache ────────────────────────────────────────────────────────
    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.95  # Cosine similarity to trigger hit
    SEMANTIC_CACHE_MAX_SIZE: int = 500
    SEMANTIC_CACHE_DIR: str = "./data/cache"

    # ── Conversation Memory ───────────────────────────────────────────────────
    MAX_CONVERSATION_TURNS: int = 10        # Number of turns to keep in context

    # ── Streaming ────────────────────────────────────────────────────────────
    STREAMING_ENABLED: bool = True

    # ── RAGAS Evaluation ─────────────────────────────────────────────────────
    RAGAS_ENABLED: bool = True              # Run RAGAS-style additional metrics

    model_config = {"env_file": ".env", "extra": "ignore"}

    @field_validator("OPENAI_API_KEY")
    @classmethod
    def warn_if_missing_key(cls, v: str) -> str:
        if not v:
            logger.warning(
                "OPENAI_API_KEY not set — answer generation will use fallback mode. "
                "Set it in .env for full functionality."
            )
        return v

    @property
    def openai_available(self) -> bool:
        return bool(self.OPENAI_API_KEY)


# Singleton settings instance used throughout the application
settings = Settings()
