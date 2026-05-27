"""
chatbot/app/usage.py

Token usage tracking with aggregated counters.

Table: chatbot_usage_counters
  - Two rows per day  (period_type='daily',   period_key='2026-05-25')
  - Two rows per month (period_type='monthly', period_key='2026-05')
  - Max ~377 rows/year — negligible storage

All DB calls are synchronous SQLAlchemy wrapped in asyncio.to_thread
so they never block the event loop.
"""
import asyncio
import logging
from datetime import date, timezone, datetime

from sqlalchemy import text

from app.db import _SessionLocal
from app.config import DAILY_TOKEN_LIMIT, MONTHLY_TOKEN_LIMIT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Table bootstrap — called once at startup
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chatbot_usage_counters (
    period_type     TEXT    NOT NULL,
    period_key      TEXT    NOT NULL,
    input_tokens    BIGINT  NOT NULL DEFAULT 0,
    output_tokens   BIGINT  NOT NULL DEFAULT 0,
    total_tokens    BIGINT  NOT NULL DEFAULT 0,
    request_count   INTEGER NOT NULL DEFAULT 0,
    updated_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (period_type, period_key)
);
"""


def ensure_table() -> None:
    """Create chatbot_usage_counters if it doesn't exist. Called at startup."""
    try:
        with _SessionLocal() as session:
            session.execute(text(_CREATE_TABLE_SQL))
            session.commit()
        logger.info("chatbot_usage_counters table ready.")
    except Exception as exc:
        logger.error("Failed to create usage table: %s", exc)


# ---------------------------------------------------------------------------
# Period key helpers
# ---------------------------------------------------------------------------

def _today_key() -> str:
    return date.today().isoformat()          # '2026-05-25'


def _month_key() -> str:
    return date.today().strftime("%Y-%m")    # '2026-05'


# ---------------------------------------------------------------------------
# Read current totals (for limit check)
# ---------------------------------------------------------------------------

def _get_total_sync(period_type: str, period_key: str) -> int:
    """Return total_tokens for a given period. Returns 0 if no row exists."""
    with _SessionLocal() as session:
        row = session.execute(
            text("""
                SELECT total_tokens
                FROM chatbot_usage_counters
                WHERE period_type = :pt AND period_key = :pk
            """),
            {"pt": period_type, "pk": period_key},
        ).fetchone()
        return int(row[0]) if row else 0


async def get_daily_total() -> int:
    return await asyncio.to_thread(_get_total_sync, "daily", _today_key())


async def get_monthly_total() -> int:
    return await asyncio.to_thread(_get_total_sync, "monthly", _month_key())


# ---------------------------------------------------------------------------
# Limit check — call BEFORE running the agent
# ---------------------------------------------------------------------------

class TokenLimitExceeded(Exception):
    """Raised when daily or monthly token limit is reached."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


async def check_limits() -> None:
    """
    Check daily and monthly token limits.
    Raises TokenLimitExceeded if either limit is reached.
    Runs both checks concurrently for minimal latency (~2-5ms total).
    """
    daily_total, monthly_total = await asyncio.gather(
        get_daily_total(),
        get_monthly_total(),
    )

    logger.debug(
        "Token usage — daily: %d/%d | monthly: %d/%d",
        daily_total, DAILY_TOKEN_LIMIT,
        monthly_total, MONTHLY_TOKEN_LIMIT,
    )

    if daily_total >= DAILY_TOKEN_LIMIT:
        raise TokenLimitExceeded(
            f"Daily token limit reached ({DAILY_TOKEN_LIMIT:,}). Resets at midnight UTC."
        )

    if monthly_total >= MONTHLY_TOKEN_LIMIT:
        raise TokenLimitExceeded(
            f"Monthly token limit reached ({MONTHLY_TOKEN_LIMIT:,}). "
            f"Resets on the 1st of next month."
        )


# ---------------------------------------------------------------------------
# Record usage — call AFTER agent returns (fire-and-forget)
# ---------------------------------------------------------------------------

_UPSERT_SQL = """
INSERT INTO chatbot_usage_counters
    (period_type, period_key, input_tokens, output_tokens, total_tokens, request_count, updated_at)
VALUES
    (:pt, :pk, :inp, :out, :tot, 1, CURRENT_TIMESTAMP)
ON CONFLICT (period_type, period_key) DO UPDATE SET
    input_tokens  = chatbot_usage_counters.input_tokens  + EXCLUDED.input_tokens,
    output_tokens = chatbot_usage_counters.output_tokens + EXCLUDED.output_tokens,
    total_tokens  = chatbot_usage_counters.total_tokens  + EXCLUDED.total_tokens,
    request_count = chatbot_usage_counters.request_count + 1,
    updated_at    = CURRENT_TIMESTAMP;
"""


def _upsert_sync(input_tokens: int, output_tokens: int) -> None:
    """Upsert daily and monthly counters in a single transaction."""
    total = input_tokens + output_tokens
    today = _today_key()
    month = _month_key()

    with _SessionLocal() as session:
        for period_type, period_key in [("daily", today), ("monthly", month)]:
            session.execute(
                text(_UPSERT_SQL),
                {
                    "pt": period_type,
                    "pk": period_key,
                    "inp": input_tokens,
                    "out": output_tokens,
                    "tot": total,
                },
            )
        session.commit()

    logger.debug(
        "Usage recorded — input: %d | output: %d | total: %d",
        input_tokens, output_tokens, total,
    )


async def record_usage(input_tokens: int, output_tokens: int) -> None:
    """
    Async wrapper for the UPSERT. Called as a background task —
    never blocks the HTTP response.
    """
    try:
        await asyncio.to_thread(_upsert_sync, input_tokens, output_tokens)
    except Exception as exc:
        # Log but never raise — a failed usage record must not affect the user
        logger.error("Failed to record token usage: %s", exc)


# ---------------------------------------------------------------------------
# Admin helper — get current usage summary (for /usage endpoint)
# ---------------------------------------------------------------------------

def _get_summary_sync() -> dict:
    with _SessionLocal() as session:
        rows = session.execute(
            text("""
                SELECT period_type, period_key, input_tokens, output_tokens,
                       total_tokens, request_count, updated_at
                FROM chatbot_usage_counters
                ORDER BY period_type, period_key DESC
                LIMIT 40
            """)
        ).fetchall()
        return [
            {
                "period_type":   r[0],
                "period_key":    r[1],
                "input_tokens":  r[2],
                "output_tokens": r[3],
                "total_tokens":  r[4],
                "request_count": r[5],
                "updated_at":    str(r[6]),
            }
            for r in rows
        ]


async def get_usage_summary() -> dict:
    rows = await asyncio.to_thread(_get_summary_sync)
    today = _today_key()
    month = _month_key()

    daily   = next((r for r in rows if r["period_type"] == "daily"   and r["period_key"] == today),  None)
    monthly = next((r for r in rows if r["period_type"] == "monthly" and r["period_key"] == month), None)

    return {
        "today": {
            "date":           today,
            "total_tokens":   daily["total_tokens"]   if daily   else 0,
            "input_tokens":   daily["input_tokens"]   if daily   else 0,
            "output_tokens":  daily["output_tokens"]  if daily   else 0,
            "request_count":  daily["request_count"]  if daily   else 0,
            "limit":          DAILY_TOKEN_LIMIT,
            "remaining":      max(0, DAILY_TOKEN_LIMIT   - (daily["total_tokens"]   if daily   else 0)),
            "pct_used":       round((daily["total_tokens"]   / DAILY_TOKEN_LIMIT   * 100) if daily   else 0, 1),
        },
        "this_month": {
            "month":          month,
            "total_tokens":   monthly["total_tokens"]  if monthly else 0,
            "input_tokens":   monthly["input_tokens"]  if monthly else 0,
            "output_tokens":  monthly["output_tokens"] if monthly else 0,
            "request_count":  monthly["request_count"] if monthly else 0,
            "limit":          MONTHLY_TOKEN_LIMIT,
            "remaining":      max(0, MONTHLY_TOKEN_LIMIT - (monthly["total_tokens"] if monthly else 0)),
            "pct_used":       round((monthly["total_tokens"] / MONTHLY_TOKEN_LIMIT * 100) if monthly else 0, 1),
        },
        "history": rows,
    }
