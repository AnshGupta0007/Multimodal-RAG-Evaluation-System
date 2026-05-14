# Multimodal RAG Evaluation System

A production-ready system that accepts image + text queries, retrieves relevant
context using RAG, generates grounded answers via an LLM, and evaluates quality
using four automated metrics plus an optional LLM-as-judge.

---

## Architecture

```
User (Image + Text Query)
         │
         ▼
┌────────────────────────────────────────────────────────────────┐
│  Multimodal Processor                                          │
│   • BLIP (Salesforce/blip-image-captioning-base)               │
│     → Converts uploaded image → natural-language caption       │
│   • sentence-transformers/all-MiniLM-L6-v2                     │
│     → Encodes caption + query text → 384-dim embeddings        │
└───────────────────────────────┬────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│  RAG Retriever (ChromaDB backend)                              │
│   • Embed text query → search ChromaDB                         │
│   • Embed image caption → search ChromaDB                      │
│   • Merge + de-duplicate results                               │
│   • Return top-K chunks by cosine similarity                   │
└───────────────────────────────┬────────────────────────────────┘
                                │  top-K context chunks
                                ▼
┌────────────────────────────────────────────────────────────────┐
│  LLM Answer Generator                                          │
│   Primary: OpenAI GPT-3.5 / GPT-4  (set OPENAI_API_KEY)       │
│   Fallback: google/flan-t5-base     (runs locally, free)       │
│   Grounded prompt: "answer only from the provided context"     │
└───────────────────────────────┬────────────────────────────────┘
                                │  generated answer
                                ▼
┌────────────────────────────────────────────────────────────────┐
│  Evaluation Module                                             │
│   1. Relevance Score      — avg cosine(query, chunks)          │
│   2. Faithfulness         — sentence-level grounding check     │
│   3. Context Coverage     — chunks reflected in answer         │
│   4. LLM Judge            — GPT-based faithfulness + quality   │
│   5. Latency + Token Usage — full timing breakdown             │
└────────────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
Multimodal RAG Evaluation System/
├── backend/
│   ├── config.py                   # Centralised settings (pydantic-settings)
│   ├── main.py                     # FastAPI app with all REST endpoints
│   ├── models/
│   │   ├── image_processor.py      # BLIP captioning + image embedding
│   │   ├── text_processor.py       # Document reading, chunking, embeddings
│   │   └── llm_handler.py          # OpenAI + HuggingFace answer generation
│   ├── rag/
│   │   ├── document_store.py       # ChromaDB CRUD operations
│   │   ├── retriever.py            # Multimodal retrieval (text + image)
│   │   └── pipeline.py             # End-to-end RAG orchestration
│   └── evaluation/
│       ├── metrics.py              # Embedding-based evaluation metrics
│       ├── judge.py                # LLM-as-judge (OpenAI + heuristic fallback)
│       └── logger.py               # TinyDB experiment logging
├── frontend/
│   ├── app.py                      # Streamlit 5-tab dashboard
│   └── components/
│       ├── upload.py               # Image/document upload widgets
│       ├── results.py              # Answer, gauge charts, evaluation display
│       └── comparison.py           # Model comparison bar chart
├── data/
│   ├── sample_docs/                # 3 pre-built knowledge base documents
│   │   ├── safety_guidelines.txt
│   │   ├── traffic_rules.txt
│   │   └── general_knowledge.txt
│   ├── benchmarks/
│   │   └── test_queries.json       # 10 benchmark queries with expected answers
│   └── experiments/                # Auto-generated experiment logs
├── scripts/
│   ├── ingest_documents.py         # Bulk document ingestion CLI
│   ├── setup_vectordb.py           # DB sanity check
│   └── benchmark.py                # Run full benchmark suite
├── tests/
│   ├── test_rag.py                 # Text processor + vector store tests
│   ├── test_evaluation.py          # Evaluation metrics + logger tests
│   └── test_api.py                 # FastAPI endpoint integration tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
cd "Multimodal RAG Evaluation System"
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **GPU (optional):** if you have a CUDA GPU, PyTorch will automatically use it
> for BLIP captioning, significantly speeding up image processing.

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and set your `OPENAI_API_KEY`.  
The system **works without an OpenAI key** — it falls back to `google/flan-t5-base`
for answer generation and uses heuristic scoring for evaluation.

### 3. Ingest sample documents

```bash
python scripts/ingest_documents.py
```

You should see output like:
```
Files processed : 3
Chunks added    : ~60
Total in DB     : ~60
```

### 4. Start the backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### 5. Start the frontend

In a second terminal:
```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

---

## Example Workflow

1. Navigate to the **Query** tab.
2. Upload an image (e.g. a street scene photo).
3. Type: _"What safety risks are present in this scene?"_
4. Click **Run Query**.
5. The system will:
   - Caption the image using BLIP
   - Retrieve relevant safety guideline chunks
   - Generate a grounded answer
   - Display 4 evaluation metric gauges + LLM judge scores

---

## API Reference

| Method | Endpoint        | Description                              |
|--------|-----------------|------------------------------------------|
| GET    | `/health`       | Liveness + OpenAI availability check     |
| POST   | `/api/query`    | Run full RAG pipeline + evaluation       |
| POST   | `/api/ingest`   | Ingest documents into vector store       |
| GET    | `/api/stats`    | Collection statistics                    |
| GET    | `/api/history`  | Experiment history                       |
| POST   | `/api/compare`  | Side-by-side model comparison            |
| DELETE | `/api/reset`    | Reset vector store (dev only)            |

### POST /api/query — form fields

| Field          | Type     | Default | Description                        |
|----------------|----------|---------|------------------------------------|
| `query`        | string   | —       | User's question (required)         |
| `image`        | file     | None    | Uploaded image (optional)          |
| `top_k`        | int      | 5       | Number of context chunks to fetch  |
| `model_override`| string  | None    | Override LLM model name            |
| `run_llm_judge`| bool     | true    | Run OpenAI LLM judge evaluation    |

---

## Evaluation Metrics

| Metric            | Method                          | Range | Meaning                              |
|-------------------|---------------------------------|-------|--------------------------------------|
| Relevance         | Cosine similarity (query↔chunks)| 0–1   | How well context matches query       |
| Faithfulness      | Sentence-level grounding check  | 0–1   | Fraction of answer sentences grounded|
| Context Coverage  | Cosine similarity (answer↔chunks)| 0–1  | Fraction of top chunks used in answer|
| Composite         | Weighted average (0.35/0.45/0.20)| 0–1  | Overall RAG pipeline quality         |
| LLM Faithfulness  | GPT judge prompt                | 0–10  | GPT-rated factual grounding          |
| LLM Quality       | GPT multi-dimension judge       | 0–10  | Accuracy, completeness, clarity      |

---

## Running Tests

```bash
pytest tests/ -v
```

Tests that require the embedding model will download it on first run
(~90 MB, cached in `~/.cache/torch/`).

---

## Adding Your Own Documents

Drop `.txt`, `.pdf`, or `.docx` files into `data/sample_docs/` and re-run:
```bash
python scripts/ingest_documents.py
```

Or ingest specific files:
```bash
python scripts/ingest_documents.py path/to/my_doc.pdf path/to/another.txt
```

---

## Running the Benchmark

```bash
python scripts/benchmark.py
```

Results are saved to `data/experiments/benchmark_<timestamp>.json`.
Use `--model gpt-4` to benchmark a specific model.

---

## Tech Stack

| Layer              | Technology                                  |
|--------------------|---------------------------------------------|
| Frontend           | Streamlit 1.39, Plotly                      |
| Backend API        | FastAPI 0.115, Uvicorn                      |
| Image Captioning   | BLIP (Salesforce, via HuggingFace)          |
| Embeddings         | sentence-transformers/all-MiniLM-L6-v2      |
| Vector Store       | ChromaDB 0.5 (persistent, local)            |
| LLM Generation     | OpenAI GPT / flan-t5-base (free fallback)   |
| Evaluation         | Embedding similarity + LLM-as-Judge         |
| Experiment Logging | TinyDB (zero-infrastructure JSON store)     |
| Document Parsing   | pypdf, python-docx                          |
| Text Splitting     | LangChain RecursiveCharacterTextSplitter    |

---

## Environment Variables Reference

| Variable               | Default                        | Description                      |
|------------------------|--------------------------------|----------------------------------|
| `OPENAI_API_KEY`       | _(empty)_                      | OpenAI secret key                |
| `OPENAI_MODEL`         | `gpt-3.5-turbo`                | Model for answer generation      |
| `OPENAI_EVAL_MODEL`    | `gpt-3.5-turbo`                | Model for LLM judge              |
| `EMBEDDING_MODEL`      | `all-MiniLM-L6-v2`             | sentence-transformers model      |
| `CAPTION_MODEL`        | `Salesforce/blip-image-captioning-base` | BLIP variant          |
| `CHROMA_PERSIST_DIR`   | `./data/chroma_db`             | ChromaDB on-disk location        |
| `COLLECTION_NAME`      | `multimodal_rag`               | ChromaDB collection name         |
| `TOP_K_RETRIEVAL`      | `5`                            | Default number of chunks to fetch|
| `CHUNK_SIZE`           | `500`                          | Characters per document chunk    |
| `CHUNK_OVERLAP`        | `50`                           | Overlap between consecutive chunks|
| `EXPERIMENT_LOG_PATH`  | `./data/experiments/experiments.json` | TinyDB log location   |
