"""
RAGAS-Style Evaluation Metrics
================================
RAGAS (Retrieval Augmented Generation Assessment) defines a framework for
evaluating RAG pipelines without human-labeled data.

We implement three core metrics:

1. Context Precision
   "Of the retrieved chunks, what fraction are actually relevant to the answer?"
   Method: LLM judge rates each chunk as relevant (1) or not (0) to the question.
   Precision = |relevant chunks| / |retrieved chunks|

2. Context Recall
   "Does the retrieved context contain enough information to produce the answer?"
   Method: LLM judges whether each sentence in the answer is attributable to
   the retrieved context. Recall = |attributed sentences| / |answer sentences|
   (Approximated without a ground-truth reference using the generated answer itself)

3. Answer Relevancy
   "Does the answer actually address the question?"
   Method (embedding-based, no API needed):
     - Generate N reverse questions from the answer
     - Score = avg cosine similarity between generated questions and original question
     High score → answer was about the same thing as the question

All metrics return values in [0, 1] and have graceful heuristic fallbacks.
"""

import re
from typing import List, Optional, Tuple

import numpy as np
from loguru import logger
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.models.text_processor import get_text_embedding, get_batch_embeddings


# ── 1. Context Precision ──────────────────────────────────────────────────────

_PRECISION_PROMPT = """You are evaluating a RAG system.

Question: {question}

Retrieved chunk:
\"\"\"{chunk}\"\"\"

Is this chunk relevant to answering the question? Answer with ONLY "yes" or "no"."""


def compute_context_precision(
    question: str,
    chunks: List[dict],
) -> Tuple[float, dict]:
    """
    Compute context precision: fraction of retrieved chunks that are relevant.

    Uses LLM judge when available, otherwise embedding similarity threshold.
    """
    if not chunks:
        return 0.0, {"relevant": 0, "total": 0, "per_chunk_relevant": []}

    if settings.openai_available:
        return _llm_context_precision(question, chunks)
    else:
        return _embedding_context_precision(question, chunks)


def _llm_context_precision(question: str, chunks: List[dict]) -> Tuple[float, dict]:
    """LLM-based precision: ask GPT if each chunk is relevant."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)

        relevant_flags = []
        for chunk in chunks[:8]:   # Cap at 8 to limit API calls
            resp = client.chat.completions.create(
                model=settings.OPENAI_EVAL_MODEL,
                messages=[{
                    "role": "user",
                    "content": _PRECISION_PROMPT.format(
                        question=question, chunk=chunk["content"][:500]
                    )
                }],
                temperature=0,
                max_tokens=5,
            )
            answer = resp.choices[0].message.content.strip().lower()
            relevant_flags.append("yes" in answer)

        relevant = sum(relevant_flags)
        score = relevant / len(relevant_flags) if relevant_flags else 0
        return round(score, 4), {
            "relevant": relevant,
            "total": len(relevant_flags),
            "per_chunk_relevant": relevant_flags,
        }
    except Exception as exc:
        logger.warning(f"LLM context precision failed: {exc}")
        return _embedding_context_precision(question, chunks)


def _embedding_context_precision(question: str, chunks: List[dict]) -> Tuple[float, dict]:
    """Embedding-based precision: chunk is relevant if sim(chunk, query) > threshold."""
    q_vec   = np.array(get_text_embedding(question)).reshape(1, -1)
    c_texts = [c["content"] for c in chunks]
    c_vecs  = np.array(get_batch_embeddings(c_texts))
    sims    = cosine_similarity(q_vec, c_vecs)[0]
    flags   = (sims > 0.35).tolist()
    relevant = sum(flags)
    score = relevant / len(flags) if flags else 0
    return round(score, 4), {
        "relevant": relevant, "total": len(flags), "per_chunk_relevant": flags
    }


# ── 2. Context Recall ─────────────────────────────────────────────────────────

def compute_context_recall(
    answer: str,
    chunks: List[dict],
) -> Tuple[float, dict]:
    """
    Estimate what fraction of the answer is attributable to the retrieved context.

    Uses sentence-level cosine similarity (no API needed).
    A sentence is 'supported' if its max similarity to any chunk > 0.40.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 10]
    if not sentences or not chunks:
        return 0.0, {"supported": 0, "total": 0}

    chunk_texts = [c["content"] for c in chunks]
    chunk_vecs  = np.array(get_batch_embeddings(chunk_texts))

    supported = 0
    unsupported_examples = []

    for sent in sentences:
        s_vec = np.array(get_text_embedding(sent)).reshape(1, -1)
        sims  = cosine_similarity(s_vec, chunk_vecs)[0]
        if sims.max() >= 0.40:
            supported += 1
        else:
            unsupported_examples.append(sent[:100])

    score = supported / len(sentences)
    return round(score, 4), {
        "supported": supported,
        "total": len(sentences),
        "unsupported_examples": unsupported_examples[:3],
    }


# ── 3. Answer Relevancy ───────────────────────────────────────────────────────

_REVERSE_Q_PROMPT = """Given the following answer, generate {n} questions that this answer \
is responding to. Output ONLY the questions, one per line."""


def compute_answer_relevancy(
    question: str,
    answer: str,
    n_reverse: int = 3,
) -> Tuple[float, dict]:
    """
    Measure how well the answer addresses the question.

    Method:
      1. Generate N reverse questions from the answer.
      2. Embed the reverse questions and the original question.
      3. Score = average cosine similarity between original and reverse questions.

    High score → the answer was generated about the same topic as the question.
    """
    reverse_questions = _generate_reverse_questions(answer, n=n_reverse)
    if not reverse_questions:
        # Fallback: direct query-answer embedding similarity
        q_vec = np.array(get_text_embedding(question)).reshape(1, -1)
        a_vec = np.array(get_text_embedding(answer)).reshape(1, -1)
        score = float(cosine_similarity(q_vec, a_vec)[0][0])
        return round(score, 4), {"method": "direct_similarity", "reverse_questions": []}

    q_vec  = np.array(get_text_embedding(question)).reshape(1, -1)
    rq_vecs = np.array(get_batch_embeddings(reverse_questions))
    sims   = cosine_similarity(q_vec, rq_vecs)[0]
    score  = float(sims.mean())

    return round(score, 4), {
        "method": "reverse_question",
        "reverse_questions": reverse_questions,
        "per_question_sims": [round(float(s), 4) for s in sims],
    }


def _generate_reverse_questions(answer: str, n: int = 3) -> List[str]:
    """Generate reverse questions from an answer (LLM or simple heuristic)."""
    if settings.openai_available:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=settings.OPENAI_EVAL_MODEL,
                messages=[{
                    "role": "user",
                    "content": _REVERSE_Q_PROMPT.format(n=n) + f"\n\nAnswer: {answer[:600]}"
                }],
                temperature=0.5,
                max_tokens=150,
            )
            lines = [
                re.sub(r"^[\d\.\-\*\s]+", "", l).strip()
                for l in resp.choices[0].message.content.strip().splitlines()
                if l.strip()
            ]
            return [l for l in lines if len(l) > 5][:n]
        except Exception as exc:
            logger.debug(f"Reverse question generation failed: {exc}")

    # Heuristic fallback: extract noun phrases as pseudo-questions
    words = answer.split()[:20]
    return [f"What is {' '.join(words[:6])}?"]


# ── Aggregate ─────────────────────────────────────────────────────────────────

def compute_ragas_metrics(
    question: str,
    answer: str,
    chunks: List[dict],
) -> dict:
    """
    Compute all three RAGAS-style metrics.

    Returns a dict with keys: context_precision, context_recall, answer_relevancy.
    """
    precision_score, precision_details = compute_context_precision(question, chunks)
    recall_score,    recall_details    = compute_context_recall(answer, chunks)
    relevancy_score, relevancy_details = compute_answer_relevancy(question, answer)

    return {
        "context_precision": {
            "score":       precision_score,
            "details":     precision_details,
            "explanation": (
                f"{precision_details['relevant']}/{precision_details['total']} "
                f"retrieved chunks are relevant to the question."
            ),
        },
        "context_recall": {
            "score":       recall_score,
            "details":     recall_details,
            "explanation": (
                f"{recall_details['supported']}/{recall_details['total']} "
                f"answer sentences are attributable to the retrieved context."
            ),
        },
        "answer_relevancy": {
            "score":       relevancy_score,
            "details":     relevancy_details,
            "explanation": (
                f"Answer relevancy to the question: {relevancy_score:.2f}/1.0 "
                f"(via {relevancy_details.get('method','embedding')} method)"
            ),
        },
    }
