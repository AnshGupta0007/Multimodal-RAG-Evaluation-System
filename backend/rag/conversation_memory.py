"""
Conversation Memory
====================
Enables multi-turn dialogue by:
  1. Storing (query, answer) pairs per session_id
  2. Injecting prior turns into the LLM prompt
  3. Condensing the raw query with conversation context so follow-ups
     like "What about cyclists?" become standalone retrievable questions

Session data is stored in-memory (resets on server restart).
For production, swap the dict for Redis with a TTL.

Condensation prompt: Given history + new question, generate a standalone
question that contains all necessary context from the conversation.
Example:
  History:  Q: "What are speed limits?" A: "..."
  New Q:    "What about in school zones?"
  Condensed: "What are the speed limits specifically in school zones?"
"""

from datetime import datetime, timezone
from typing import List, Dict, Optional
from loguru import logger

from backend.config import settings


# ─── In-memory session store ──────────────────────────────────────────────────
# Format: { session_id: [{"role": "user"|"assistant", "content": str, "ts": str}, ...] }

_sessions: Dict[str, List[dict]] = {}


# ─── Core functions ───────────────────────────────────────────────────────────

def add_turn(session_id: str, role: str, content: str) -> None:
    """Append a turn to the session history."""
    if session_id not in _sessions:
        _sessions[session_id] = []
    _sessions[session_id].append({
        "role":    role,
        "content": content,
        "ts":      datetime.now(timezone.utc).isoformat(),
    })
    # Trim to max turns (keep the most recent)
    max_entries = settings.MAX_CONVERSATION_TURNS * 2   # user + assistant = 2 per turn
    if len(_sessions[session_id]) > max_entries:
        _sessions[session_id] = _sessions[session_id][-max_entries:]


def get_history(session_id: str) -> List[dict]:
    """
    Return the conversation history for LLM injection.

    Returns list of {"role": ..., "content": ...} dicts,
    suitable for direct use as OpenAI messages.
    """
    turns = _sessions.get(session_id, [])
    # Strip internal 'ts' field before returning for LLM use
    return [{"role": t["role"], "content": t["content"]} for t in turns]


def clear_session(session_id: str) -> None:
    """Delete a session's history."""
    _sessions.pop(session_id, None)
    logger.info(f"Session {session_id[:8]}… cleared")


def get_all_session_ids() -> List[str]:
    """Return all active session IDs."""
    return list(_sessions.keys())


def condense_query_with_history(session_id: str, new_query: str) -> str:
    """
    Condense a follow-up question with conversation history into a
    standalone, self-contained question suitable for retrieval.

    Example:
      History:  "What are speed limits?" → "Speed limits are 30 mph in urban areas..."
      New:      "What about in school zones?"
      Condensed:"What are the speed limits in school zones?"

    Falls back to returning new_query unchanged if no history or no OpenAI.
    """
    history = get_history(session_id)
    if not history or len(history) < 2:
        return new_query   # No prior context to condense

    if not settings.openai_available:
        # Lightweight fallback: prepend the last user question as context
        last_user = next(
            (t["content"] for t in reversed(history) if t["role"] == "user"),
            ""
        )
        return f"{new_query} (context: {last_user[:80]})" if last_user else new_query

    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)

        # Format last 4 turns as a summary
        recent = history[-4:]
        history_text = "\n".join(
            f"{t['role'].upper()}: {t['content']}" for t in recent
        )

        prompt = (
            f"Given the conversation history below and a follow-up question, "
            f"rewrite the follow-up question as a fully standalone question. "
            f"If the follow-up already makes sense on its own, return it unchanged.\n\n"
            f"Conversation:\n{history_text}\n\n"
            f"Follow-up: {new_query}\n\n"
            f"Standalone question:"
        )

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=100,
        )
        condensed = response.choices[0].message.content.strip()
        if condensed and condensed != new_query:
            logger.debug(f"Condensed: {new_query!r} → {condensed!r}")
        return condensed or new_query

    except Exception as exc:
        logger.warning(f"Query condensation failed: {exc}")
        return new_query
