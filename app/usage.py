"""
chatbot/app/usage.py

Cost-based usage tracking with aggregated counters.

Tracks actual USD cost (not raw tokens) because:
  - Cache creation tokens cost 1.25× normal input price
  - Cache read tokens cost only 0.10× normal input price
  - Output tokens cost 5× input price
  - Raw token counts don't reflect actual billing

Table: chatbot_usage_counters
  - Two rows per day   (period_type='daily',   period_key='2026-05-25')
  - Two rows per month (period_type='monthly', period_key='2026-05')
  - Max ~377 rows/year — negligible storage

Limits enforced:
  - Daily:   $4.00  (prevents single bad day from blowing monthly budget)
  - Monthly: $100.00 (hard cap)
"""
import asyncio
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import text

from app.db import _SessionLocal
from app.config import DAILY_COST_LIMIT_USD, MONTHLY_COST_LIMIT_USD, USAGE_TIMEZONE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Table bootstrap — called once at startup
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chatbot_usage_counters (
    period_type     TEXT             NOT NULL,
    period_key      TEXT             NOT NULL,
    input_tokens    BIGINT           NOT NULL DEFAULT 0,
    output_tokens   BIGINT           NOT NULL DEFAULT 0,
    cost_usd        NUMERIC(12, 6)   NOT NULL DEFAULT 0,
    request_count   INTEGER          NOT NULL DEFAULT 0,
    updated_at      TIMESTAMP        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (period_type, period_key)
);
"""

# Add cost_usd column if table already exists without it (migration)
_ADD_COST_COLUMN_SQL = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'chatbot_usage_counters'
          AND column_name = 'cost_usd'
    ) THEN
        ALTER TABLE chatbot_usage_counters
        ADD COLUMN cost_usd NUMERIC(12, 6) NOT NULL DEFAULT 0;
    END IF;
END$$;
"""


def ensure_table() -> None:
    """Create chatbot_usage_counters if it doesn't exist. Called at startup."""
    try:
        with _SessionLocal() as session:
            session.execute(text(_CREATE_TABLE_SQL))
            session.execute(text(_ADD_COST_COLUMN_SQL))
            session.commit()
        logger.info("chatbot_usage_counters table ready.")
    except Exception as exc:
        logger.error("Failed to create/migrate usage table: %s", exc)


# ---------------------------------------------------------------------------
# Period key helpers — timezone-aware
# Uses USAGE_TIMEZONE (default: Europe/Berlin) so daily/monthly resets
# happen at midnight in the configured timezone, not UTC.
# ---------------------------------------------------------------------------

def _now_local() -> datetime:
    """Current datetime in the configured timezone."""
    return datetime.now(ZoneInfo(USAGE_TIMEZONE))


def _today_key() -> str:
    """Today's date string in configured timezone. e.g. '2026-05-27'"""
    return _now_local().strftime("%Y-%m-%d")


def _month_key() -> str:
    """Current month string in configured timezone. e.g. '2026-05'"""
    return _now_local().strftime("%Y-%m")


# ---------------------------------------------------------------------------
# Read current cost totals (for limit check)
# ---------------------------------------------------------------------------

def _get_cost_sync(period_type: str, period_key: str) -> float:
    """Return cost_usd for a given period. Returns 0.0 if no row exists."""
    with _SessionLocal() as session:
        row = session.execute(
            text("""
                SELECT cost_usd
                FROM chatbot_usage_counters
                WHERE period_type = :pt AND period_key = :pk
            """),
            {"pt": period_type, "pk": period_key},
        ).fetchone()
        return float(row[0]) if row else 0.0


async def get_daily_cost() -> float:
    return await asyncio.to_thread(_get_cost_sync, "daily", _today_key())


async def get_monthly_cost() -> float:
    return await asyncio.to_thread(_get_cost_sync, "monthly", _month_key())


# ---------------------------------------------------------------------------
# Limit check — call BEFORE running the agent (~2-5ms)
# ---------------------------------------------------------------------------

class BudgetLimitExceeded(Exception):
    """Raised when daily or monthly cost limit is reached."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


async def check_limits() -> None:
    """
    Check daily and monthly cost limits.
    Raises BudgetLimitExceeded if either limit is reached.
    Runs both checks concurrently for minimal latency.
    """
    daily_cost, monthly_cost = await asyncio.gather(
        get_daily_cost(),
        get_monthly_cost(),
    )

    logger.debug(
        "Cost usage — daily: $%.4f/$%.2f | monthly: $%.4f/$%.2f",
        daily_cost, DAILY_COST_LIMIT_USD,
        monthly_cost, MONTHLY_COST_LIMIT_USD,
    )

    if daily_cost >= DAILY_COST_LIMIT_USD:
        raise BudgetLimitExceeded(
            f"Daily budget limit reached (${DAILY_COST_LIMIT_USD:.2f}). "
            f"Resets at midnight UTC."
        )

    if monthly_cost >= MONTHLY_COST_LIMIT_USD:
        raise BudgetLimitExceeded(
            f"Monthly budget limit reached (${MONTHLY_COST_LIMIT_USD:.2f}). "
            f"Resets on the 1st of next month."
        )


# ---------------------------------------------------------------------------
# Record usage — fire-and-forget background task
# ---------------------------------------------------------------------------

_UPSERT_SQL = """
INSERT INTO chatbot_usage_counters
    (period_type, period_key, input_tokens, output_tokens, cost_usd, request_count, updated_at)
VALUES
    (:pt, :pk, :inp, :out, :cost, 1, CURRENT_TIMESTAMP)
ON CONFLICT (period_type, period_key) DO UPDATE SET
    input_tokens  = chatbot_usage_counters.input_tokens  + EXCLUDED.input_tokens,
    output_tokens = chatbot_usage_counters.output_tokens + EXCLUDED.output_tokens,
    cost_usd      = chatbot_usage_counters.cost_usd      + EXCLUDED.cost_usd,
    request_count = chatbot_usage_counters.request_count + 1,
    updated_at    = CURRENT_TIMESTAMP;
"""


def _upsert_sync(input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    """Upsert daily and monthly counters in a single transaction."""
    today = _today_key()
    month = _month_key()

    with _SessionLocal() as session:
        for period_type, period_key in [("daily", today), ("monthly", month)]:
            session.execute(
                text(_UPSERT_SQL),
                {
                    "pt":   period_type,
                    "pk":   period_key,
                    "inp":  input_tokens,
                    "out":  output_tokens,
                    "cost": cost_usd,
                },
            )
        session.commit()

    logger.debug(
        "Usage recorded — in=%d out=%d cost=$%.6f",
        input_tokens, output_tokens, cost_usd,
    )


async def record_usage(input_tokens: int, output_tokens: int, cost_usd: float) -> None:
    """
    Async wrapper for the UPSERT. Called as a background task —
    never blocks the HTTP response.
    """
    try:
        await asyncio.to_thread(_upsert_sync, input_tokens, output_tokens, cost_usd)
    except Exception as exc:
        logger.error("Failed to record usage: %s", exc)


# ---------------------------------------------------------------------------
# Usage summary — for /usage endpoint
# ---------------------------------------------------------------------------

def _get_summary_sync() -> list[dict]:
    with _SessionLocal() as session:
        rows = session.execute(
            text("""
                SELECT period_type, period_key, input_tokens, output_tokens,
                       cost_usd, request_count, updated_at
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
                "cost_usd":      float(r[4]),
                "request_count": r[5],
                "updated_at":    str(r[6]),
            }
            for r in rows
        ]


async def get_usage_summary() -> dict:
    rows = await asyncio.to_thread(_get_summary_sync)
    today = _today_key()
    month = _month_key()

    daily   = next((r for r in rows if r["period_type"] == "daily"   and r["period_key"] == today), None)
    monthly = next((r for r in rows if r["period_type"] == "monthly" and r["period_key"] == month), None)

    d_cost = daily["cost_usd"]   if daily   else 0.0
    m_cost = monthly["cost_usd"] if monthly else 0.0

    return {
        "today": {
            "date":           today,
            "cost_usd":       round(d_cost, 6),
            "limit_usd":      DAILY_COST_LIMIT_USD,
            "remaining_usd":  round(max(0.0, DAILY_COST_LIMIT_USD - d_cost), 6),
            "pct_used":       round(d_cost / DAILY_COST_LIMIT_USD * 100, 2),
            "input_tokens":   daily["input_tokens"]   if daily else 0,
            "output_tokens":  daily["output_tokens"]  if daily else 0,
            "request_count":  daily["request_count"]  if daily else 0,
        },
        "this_month": {
            "month":          month,
            "cost_usd":       round(m_cost, 6),
            "limit_usd":      MONTHLY_COST_LIMIT_USD,
            "remaining_usd":  round(max(0.0, MONTHLY_COST_LIMIT_USD - m_cost), 6),
            "pct_used":       round(m_cost / MONTHLY_COST_LIMIT_USD * 100, 2),
            "input_tokens":   monthly["input_tokens"]   if monthly else 0,
            "output_tokens":  monthly["output_tokens"]  if monthly else 0,
            "request_count":  monthly["request_count"]  if monthly else 0,
        },
        "history": rows,
    }
