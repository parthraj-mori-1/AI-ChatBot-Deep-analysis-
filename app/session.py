"""
chatbot/app/session.py

PostgreSQL-based conversation session storage.
Replaces Redis — reuses the existing DB engine from app.db.

Table: ai_chat_history
  - One row per message turn (user or assistant)
  - Ordered by id (auto-increment) — preserves exact insertion order
  - load_history fetches the last SESSION_MAX_TURNS rows for a session
  - append_turn is a single INSERT — no read-modify-write needed
  - delete_session removes all rows for a session_id
  - No per-request cleanup — run a periodic job to purge old sessions:
      DELETE FROM ai_chat_history WHERE created_at < NOW() - INTERVAL '30 days'

Table is created automatically on first startup via ensure_table().
"""
import asyncio
import logging
from typing import Any

from sqlalchemy import text

from app.db import _SessionLocal
from app.config import SESSION_MAX_TURNS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Table bootstrap
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ai_chat_history (
    id          BIGSERIAL    PRIMARY KEY,
    session_id  TEXT         NOT NULL,
    role        VARCHAR(10)  NOT NULL,
    content     TEXT         NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_chat_history_session
    ON ai_chat_history (session_id, id);
"""


def ensure_table() -> None:
    """Create ai_chat_history table + index if they don't exist. Called at startup."""
    try:
        with _SessionLocal() as session:
            session.execute(text(_CREATE_TABLE_SQL))
            session.commit()
        logger.info("ai_chat_history table ready.")
    except Exception as exc:
        logger.error("Failed to create ai_chat_history table: %s", exc)


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------

def load_history(session_id: str) -> list[dict[str, Any]]:
    """
    Load the last SESSION_MAX_TURNS turns for a session.
    Returns list of {role, content} dicts — same shape as before.
    Returns [] on miss or error (graceful degradation).
    """
    try:
        with _SessionLocal() as db:
            rows = db.execute(
                text("""
                    SELECT role, content
                    FROM ai_chat_history
                    WHERE session_id = :sid
                    ORDER BY id DESC
                    LIMIT :limit
                """),
                {"sid": session_id, "limit": SESSION_MAX_TURNS},
            ).fetchall()
        # Rows come back newest-first (DESC), reverse to get chronological order
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]
    except Exception as exc:
        logger.warning("Failed to load session %s: %s", session_id, exc)
        return []


def append_turn(session_id: str, role: str, content: str) -> None:
    """
    Insert a single turn into ai_chat_history.
    role: 'user' | 'assistant'
    No read-modify-write — just a plain INSERT.
    """
    try:
        with _SessionLocal() as db:
            db.execute(
                text("""
                    INSERT INTO ai_chat_history (session_id, role, content)
                    VALUES (:sid, :role, :content)
                """),
                {"sid": session_id, "role": role, "content": content},
            )
            db.commit()
    except Exception as exc:
        logger.warning("Failed to append turn for session %s: %s", session_id, exc)


def delete_session(session_id: str) -> None:
    """Delete all history rows for a session (used by DELETE /chat/session/{id})."""
    try:
        with _SessionLocal() as db:
            db.execute(
                text("DELETE FROM ai_chat_history WHERE session_id = :sid"),
                {"sid": session_id},
            )
            db.commit()
        logger.debug("Deleted session %s", session_id)
    except Exception as exc:
        logger.warning("Failed to delete session %s: %s", session_id, exc)


def ping() -> bool:
    """Check DB connectivity — replaces redis ping() used in health check."""
    try:
        with _SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
