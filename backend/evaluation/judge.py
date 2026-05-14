"""
LLM-as-a-Judge Module
=====================
Provides a richer, language-model-based evaluation of RAG outputs.

Two judgements are implemented:

  1. Faithfulness judgement
     — Asks the LLM: "Is this answer fully supported by this context?
       Identify any statements not found in the context."
     — Returns a score 0–10 and a list of unsupported claims.

  2. Answer quality judgement
     — Asks the LLM to score the answer on: accuracy, completeness,
       clarity, and conciseness.
     — Returns a per-dimension score and an overall 0–10 score.

Both use structured JSON output to make parsing reliable.

Fallback: if no OpenAI key is set, heuristic scoring is used instead.
"""

import json
import re
from typing import List, Optional

from loguru import logger

from backend.config import settings


# ─── Prompt Templates ─────────────────────────────────────────────────────────

FAITHFULNESS_JUDGE_PROMPT = """You are an expert evaluator assessing whether an AI-generated \
answer is fully supported by the provided context.

## Context
{context}

## Answer to Evaluate
{answer}

## Task
1. Identify each factual claim in the answer.
2. For each claim, determine if it is explicitly or strongly implied by the context.
3. List any claims NOT supported by the context ("unsupported claims").
4. Assign a faithfulness score from 0 to 10:
   - 10 = every claim is directly supported by the context
   - 0  = the answer is entirely hallucinated

Respond ONLY with valid JSON in this exact format:
{{
  "faithfulness_score": <int 0-10>,
  "supported_claims": ["...", "..."],
  "unsupported_claims": ["...", "..."],
  "reasoning": "<1-2 sentence explanation>"
}}"""


QUALITY_JUDGE_PROMPT = """You are an expert QA evaluator. Evaluate the quality of an AI answer \
given a question and context.

## Question
{question}

## Context (Retrieved Documents)
{context}

## Answer to Evaluate
{answer}

## Task
Score the answer on four dimensions (each 0–10):
  - accuracy:     Is the answer factually correct based on context?
  - completeness: Does it address all parts of the question?
  - clarity:      Is it well-structured and easy to understand?
  - conciseness:  Is it appropriately brief without omitting key info?

Respond ONLY with valid JSON in this exact format:
{{
  "accuracy":      <int 0-10>,
  "completeness":  <int 0-10>,
  "clarity":       <int 0-10>,
  "conciseness":   <int 0-10>,
  "overall_score": <float 0-10, weighted average>,
  "strengths":     ["...", "..."],
  "improvements":  ["...", "..."],
  "reasoning":     "<2-3 sentence explanation>"
}}"""


# ─── OpenAI Judge Calls ───────────────────────────────────────────────────────

def _call_judge(prompt: str) -> dict:
    """
    Call the LLM with a judge prompt and parse the JSON response.

    Returns the parsed dict, or an empty dict on failure.
    """
    from openai import OpenAI

    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    try:
        response = client.chat.completions.create(
            model=settings.OPENAI_EVAL_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert evaluator. Always respond with valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,    # Deterministic for reproducibility
            max_tokens=800,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error(f"Failed to parse judge JSON: {exc}")
        return {}
    except Exception as exc:
        logger.error(f"Judge API call failed: {exc}")
        return {}


# ─── Heuristic Fallbacks ──────────────────────────────────────────────────────

def _heuristic_faithfulness(answer: str, context: str) -> dict:
    """
    Simple word-overlap heuristic when no LLM judge is available.
    Score = fraction of answer words that appear in the context.
    """
    answer_words  = set(re.sub(r'\W+', ' ', answer.lower()).split())
    context_words = set(re.sub(r'\W+', ' ', context.lower()).split())

    if not answer_words:
        return {"faithfulness_score": 5, "reasoning": "Empty answer", "unsupported_claims": []}

    overlap = len(answer_words & context_words) / len(answer_words)
    score   = round(overlap * 10)
    return {
        "faithfulness_score": score,
        "supported_claims":   [],
        "unsupported_claims": [],
        "reasoning": f"Heuristic word-overlap score: {overlap:.2f} (no LLM judge available)",
    }


def _heuristic_quality(answer: str, question: str) -> dict:
    """Basic length/structure heuristic when no LLM judge is available."""
    word_count  = len(answer.split())
    has_bullet  = bool(re.search(r'^\s*[-•*]', answer, re.MULTILINE))
    completeness = min(10, max(1, word_count // 15))
    clarity      = 7 if has_bullet else 5
    return {
        "accuracy":      5,
        "completeness":  completeness,
        "clarity":       clarity,
        "conciseness":   7 if word_count < 150 else 4,
        "overall_score": round((5 + completeness + clarity + 7) / 4, 1),
        "strengths":     [],
        "improvements":  [],
        "reasoning":     "Heuristic scoring (no LLM judge available — set OPENAI_API_KEY)",
    }


# ─── Public API ───────────────────────────────────────────────────────────────

def judge_faithfulness(answer: str, chunks: List[dict]) -> dict:
    """
    Evaluate whether the answer is faithful to (supported by) the context.

    Args:
        answer: The generated answer string.
        chunks: Retrieved context chunks.

    Returns:
        Dict with keys: faithfulness_score (0-10), supported_claims,
        unsupported_claims, reasoning.
    """
    context = "\n\n".join(
        f"[{i+1}] {c['content']}" for i, c in enumerate(chunks[:5])
    )

    if not settings.openai_available:
        logger.debug("Using heuristic faithfulness (no OpenAI key)")
        return _heuristic_faithfulness(answer, context)

    prompt = FAITHFULNESS_JUDGE_PROMPT.format(context=context, answer=answer)
    result = _call_judge(prompt)

    if not result:
        return _heuristic_faithfulness(answer, context)

    # Normalise score to 0–1 range for consistency with other metrics
    result["faithfulness_score_normalized"] = round(result.get("faithfulness_score", 5) / 10, 3)
    return result


def judge_answer_quality(question: str, answer: str, chunks: List[dict]) -> dict:
    """
    Evaluate the overall quality of the answer using a multi-dimension LLM judge.

    Args:
        question: The user's original question.
        answer:   The generated answer.
        chunks:   Retrieved context chunks.

    Returns:
        Dict with dimension scores (0-10) and overall_score, reasoning.
    """
    context = "\n\n".join(
        f"[{i+1}] {c['content']}" for i, c in enumerate(chunks[:5])
    )

    if not settings.openai_available:
        logger.debug("Using heuristic quality scoring (no OpenAI key)")
        return _heuristic_quality(answer, question)

    prompt = QUALITY_JUDGE_PROMPT.format(
        question=question, context=context, answer=answer
    )
    result = _call_judge(prompt)

    if not result:
        return _heuristic_quality(answer, question)

    result["overall_score_normalized"] = round(result.get("overall_score", 5) / 10, 3)
    return result
