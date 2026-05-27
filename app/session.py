"""
chatbot/app/session.py

Redis-based conversation session storage.
Stores full message history (user + assistant turns) for multi-turn context.
"""
import json
import logging
from typing import Any

import redis

from app.config import (
    REDIS_HOST, REDIS_PORT, REDIS_DB,
    REDIS_PASSWORD, REDIS_SESSION_TTL, SESSION_MAX_TURNS,
)

logger = logging.getLogger(__name__)

_client: redis.Redis | None = None


def _get_client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
    return _client


def load_history(session_id: str) -> list[dict[str, Any]]:
    """Load conversation history. Returns [] on miss or error."""
    try:
        data = _get_client().get(f"chatbot:session:{session_id}")
        return json.loads(data) if data else []
    except Exception as exc:
        logger.warning("Failed to load session %s: %s", session_id, exc)
        return []


def save_history(session_id: str, history: list[dict[str, Any]]) -> None:
    """Persist conversation history with TTL."""
    try:
        _get_client().setex(
            f"chatbot:session:{session_id}",
            REDIS_SESSION_TTL,
            json.dumps(history),
        )
    except Exception as exc:
        logger.warning("Failed to save session %s: %s", session_id, exc)


def append_turn(session_id: str, role: str, content: str) -> None:
    """
    Append a single turn {role, content} to the session.
    Keeps only the last SESSION_MAX_TURNS turns.
    role: 'user' | 'assistant'
    """
    history = load_history(session_id)
    history.append({"role": role, "content": content})
    if len(history) > SESSION_MAX_TURNS:
        history = history[-SESSION_MAX_TURNS:]
    save_history(session_id, history)


def delete_session(session_id: str) -> None:
    try:
        _get_client().delete(f"chatbot:session:{session_id}")
    except Exception as exc:
        logger.warning("Failed to delete session %s: %s", session_id, exc)


def ping() -> bool:
    try:
        return _get_client().ping()
    except Exception:
        return False
