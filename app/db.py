"""
chatbot/app/db.py

Database connection and query helpers for the agentic chatbot.
Reuses the same PostgreSQL instance as energy_ai.
"""
import asyncio
import logging
import re as _re
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.config import POSTGRES_URL

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine + session factory
# ---------------------------------------------------------------------------
_engine = create_engine(
    POSTGRES_URL,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    echo=False,
)
_SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)

# ---------------------------------------------------------------------------
# Schema exposed to the agent
# ---------------------------------------------------------------------------
DB_SCHEMA = """
Table: consumption_data
Columns:
  - id, location_id (FK→locations), timestamp, interval_minutes
  - energy_type VARCHAR -- 'ELECTRICITY' or 'GAS'
  - meter_id, consumed_kwh NUMERIC, quality VARCHAR -- 'VALID'/'ESTIMATED'
  - created_at

Table: locations
Columns:
  - id, tenant_id, name VARCHAR, code, type, city, country
  - is_active BOOLEAN, created_at

Table: hedge_data  -- hedging positions per location/period
Columns:
  - id, tenant_id, location_id (nullable)
  - date DATE, period VARCHAR -- e.g. 'Jul 2026', 'Q3 2026', 'Cal 2027'
  - energy_type, planned_volume FLOAT (MWh), hedged_volume FLOAT (MWh)
  - hedge_price FLOAT (EUR/MWh), proposed_volume FLOAT (MWh)
  - hedge_target FLOAT (% e.g. 80), planned_hedge_price FLOAT (EUR/MWh)
  - created_at, updated_at

Table: forecasts  -- AI-generated monthly consumption forecasts
Columns:
  - id, location_id, energy_type, resolution
  - week_start TIMESTAMP, week_end TIMESTAMP  -- monthly granularity despite name
  - forecast_kwh FLOAT (P50), forecast_kwh_lower (P5), forecast_kwh_upper (P95)
  - model_mae_kwh, model_mape_pct, model_accuracy_pct, created_at

Table: forecast_overrides  -- manual overrides, TAKE PRIORITY over forecasts
Columns:
  - id, location_id, energy_type
  - month_start DATE, forecast_mwh FLOAT, updated_by, updated_at

Table: cost_overrides  -- admin-set cost overrides per location/month, TAKE PRIORITY over calculated costs
Columns:
  - id, location_id, energy_type
  - month_start DATE             -- first day of the overridden month
  - cost_eur FLOAT               -- manually set total cost for that month (EUR)
  - updated_by UUID, updated_at TIMESTAMP
  NOTE: When cost_override exists for a month, use cost_eur directly.
        Do NOT recalculate from forecast_mwh × market_price for that month.

Table: open_volumes  -- unhedged volume exposure per period
Columns:
  - id, tenant_id, location_id, period VARCHAR
  - energy_type, planned_volume FLOAT (MWh), open_volumes FLOAT (MWh)
  - open_volume_pct FLOAT, market_price FLOAT (EUR/MWh)
  - created_at, updated_at

Table: historical_market_prices  -- country-level historical day-ahead prices
Columns:
  - id, country VARCHAR, iso3_code VARCHAR
  - timestamp, price_eur_mwh FLOAT, energy_type, created_at

Table: calendar_prices  -- forward/futures Cal product prices for hedging
Columns:
  - id, product_type VARCHAR -- e.g. 'cal_2026','cal_2027','cal_2028'
  - energy_type, timestamp DATE, price FLOAT (EUR/MWh)
  - price_low, price_high, volume, open_interest, created_at

QUERY TIPS:
- Join hedge_data+locations: JOIN locations l ON hd.location_id = l.id
- Hedge coverage %: hedged_volume/planned_volume*100
- Gap to target: (hedge_target/100*planned_volume) - hedged_volume
- Forecasts: convert forecast_kwh→MWh by /1000; check forecast_overrides first
- FORECAST PRIORITY PATTERN — always use this SQL to get the correct forecast value:
    SELECT
      l.name AS location_name,
      f.energy_type,
      DATE_TRUNC('month', f.week_start) AS month,
      COALESCE(
        fo.forecast_mwh,                          -- manual override (admin) takes priority
        SUM(f.forecast_kwh) / 1000.0              -- AI forecast fallback (convert kWh→MWh)
      ) AS forecast_mwh,
      CASE WHEN fo.forecast_mwh IS NOT NULL THEN 'manual_override' ELSE 'ai_forecast' END AS source
    FROM forecasts f
    JOIN locations l ON f.location_id = l.id
    LEFT JOIN forecast_overrides fo
      ON fo.location_id = f.location_id
      AND fo.energy_type = f.energy_type
      AND fo.month_start = DATE_TRUNC('month', f.week_start)::DATE
    WHERE l.name ILIKE '%location_name%'
    GROUP BY l.name, f.energy_type, DATE_TRUNC('month', f.week_start), fo.forecast_mwh
    ORDER BY month

- COST PRIORITY PATTERN — always use this SQL to get the correct cost value:
    SELECT
      l.name AS location_name,
      f.energy_type,
      DATE_TRUNC('month', f.week_start) AS month,
      COALESCE(
        co.cost_eur,                              -- admin cost override takes priority
        NULL                                      -- NULL means: calculate from hedge + market_price
      ) AS cost_eur,
      COALESCE(
        fo.forecast_mwh,                          -- manual forecast override
        SUM(f.forecast_kwh) / 1000.0              -- AI forecast fallback
      ) AS forecast_mwh,
      hd.hedged_volume,
      hd.hedge_price,
      hd.period,
      CASE
        WHEN co.cost_eur IS NOT NULL THEN 'cost_override'
        WHEN fo.forecast_mwh IS NOT NULL THEN 'forecast_override'
        ELSE 'ai_forecast'
      END AS source
    FROM forecasts f
    JOIN locations l ON f.location_id = l.id
    LEFT JOIN forecast_overrides fo
      ON fo.location_id = f.location_id
      AND fo.energy_type = f.energy_type
      AND fo.month_start = DATE_TRUNC('month', f.week_start)::DATE
    LEFT JOIN cost_overrides co
      ON co.location_id = f.location_id
      AND co.energy_type = f.energy_type
      AND co.month_start = DATE_TRUNC('month', f.week_start)::DATE
    LEFT JOIN hedge_data hd
      ON hd.location_id = f.location_id
      AND hd.energy_type = f.energy_type
    WHERE l.name ILIKE '%location_name%'
    GROUP BY l.name, f.energy_type, DATE_TRUNC('month', f.week_start),
             fo.forecast_mwh, co.cost_eur, hd.hedged_volume, hd.hedge_price, hd.period
    ORDER BY month
    -- After query: if cost_eur IS NULL, use calculate_energy_costs tool with:
    --   volume_mwh = forecast_mwh
    --   hedged_volume_mwh = hedged_volume / 3 (quarterly) or hedged_volume (monthly)
    --   hedge_price_eur_mwh = hedge_price (or 0 if no hedge)
    --   market_price_eur_mwh = from get_market_price tool
- Forward prices: calendar_prices WHERE product_type LIKE 'cal_%'
- energy_type always uppercase: 'ELECTRICITY' or 'GAS'

- CLIENT / TENANT QUERIES — IMPORTANT:
  There is NO separate 'tenants' table available to query. Clients = tenants, identified
  by the tenant_id column in the locations table. Always use locations to answer
  client/tenant questions.

  "How many clients do we have?"
    SELECT COUNT(DISTINCT tenant_id) AS client_count FROM locations WHERE is_active = true

  "List all clients / show client names":
    -- tenant_id is a UUID, not a name — use it as the client identifier
    SELECT DISTINCT tenant_id, COUNT(*) AS location_count
    FROM locations WHERE is_active = true
    GROUP BY tenant_id ORDER BY location_count DESC

  "How many locations does [client] have?":
    SELECT COUNT(*) AS location_count FROM locations
    WHERE tenant_id = '<uuid>' AND is_active = true

  NOTE: For non-admin users, the location filter (WHERE locations.id IN (...)) is
  automatically injected — so COUNT(DISTINCT tenant_id) will correctly return 1
  (the user's own tenant). This is the correct and expected result for regular users.
"""

KNOWN_COLUMNS: dict[str, set[str]] = {
    "consumption_data": {
        "id", "location_id", "timestamp", "interval_minutes", "energy_type",
        "meter_id", "consumed_kwh", "delivered_kwh", "consumed_kvarh",
        "delivered_kvarh", "quality", "import_id", "created_at",
    },
    "locations": {
        "id", "tenant_id", "name", "code", "type", "address", "city",
        "state", "country", "postal_code", "is_active", "created_at",
        "square_meters", "production_capacity", "electricity_meter_id",
        "gas_meter_id", "metadata", "updated_at", "deleted_at",
        "electricity_malo", "gas_malo",
    },
    "hedge_data": {
        "id", "tenant_id", "location_id", "date", "period", "energy_type",
        "planned_volume", "hedged_volume", "hedge_price", "proposed_volume",
        "hedge_target", "planned_hedge_price", "created_at", "updated_at",
    },
    "forecasts": {
        "id", "location_id", "energy_type", "resolution",
        "week_start", "week_end", "forecast_kwh", "forecast_kwh_lower",
        "forecast_kwh_upper", "slot_count", "model_mae_kwh",
        "model_mape_pct", "model_accuracy_pct", "created_at",
    },
    "forecast_overrides": {
        "id", "location_id", "energy_type", "month_start",
        "forecast_mwh", "updated_by", "updated_at",
    },
    "cost_overrides": {
        "id", "location_id", "energy_type", "month_start",
        "cost_eur", "updated_by", "updated_at",
    },
    "open_volumes": {
        "id", "tenant_id", "location_id", "period", "energy_type",
        "planned_volume", "open_volumes", "open_volume_pct",
        "market_price", "created_at", "updated_at",
    },
    "historical_market_prices": {
        "id", "file_id", "country", "iso3_code", "timestamp",
        "price_eur_mwh", "energy_type", "created_at",
    },
    "calendar_prices": {
        "id", "product_type", "energy_type", "timestamp", "price",
        "price_low", "price_high", "volume", "open_interest",
        "trades", "uploaded_by", "created_at",
    },
}

_UUID_RE = _re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    _re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------

def _run_select_sync(sql: str) -> list[dict]:
    with _SessionLocal() as session:
        session.execute(text("SET statement_timeout = '30s'"))
        result = session.execute(text(sql))
        columns = list(result.keys())
        return [dict(zip(columns, row)) for row in result.fetchall()]


async def run_select(sql: str) -> list[dict]:
    """Async wrapper around synchronous SQLAlchemy query."""
    return await asyncio.to_thread(_run_select_sync, sql)


# ---------------------------------------------------------------------------
# Access control helpers
# ---------------------------------------------------------------------------

def get_user_allowed_locations(user_id: str) -> list[str] | None:
    """
    Returns list of location_ids the user can access.
    Returns None for super-admins (no restriction).
    """
    with _SessionLocal() as session:
        row = session.execute(
            text("SELECT tenant_id FROM users WHERE id = :uid"),
            {"uid": user_id},
        ).fetchone()
        if row is None or row[0] is None:
            return None  # super-admin
        rows = session.execute(
            text("""
                SELECT l.id FROM locations l
                JOIN users u ON l.tenant_id = u.tenant_id
                WHERE u.id = :uid
            """),
            {"uid": user_id},
        ).fetchall()
        return [r[0] for r in rows]


def get_user_display_name(user_id: str) -> str:
    with _SessionLocal() as session:
        row = session.execute(
            text("SELECT name FROM users WHERE id = :uid"),
            {"uid": user_id},
        ).fetchone()
        return row[0] if row and row[0] else "there"


def get_tenant_by_identifier(identifier: str) -> dict | None:
    with _SessionLocal() as session:
        if _UUID_RE.match(identifier.strip()):
            row = session.execute(
                text("SELECT id, name FROM tenants WHERE id = :v"),
                {"v": identifier.strip()},
            ).fetchone()
        else:
            row = session.execute(
                text("SELECT id, name FROM tenants WHERE name ILIKE :v"),
                {"v": identifier.strip()},
            ).fetchone()
        return {"id": row[0], "name": row[1]} if row else None


def get_locations_for_tenant(tenant_id: str) -> list[str]:
    with _SessionLocal() as session:
        rows = session.execute(
            text("SELECT id FROM locations WHERE tenant_id = :tid"),
            {"tenant_id": tenant_id},
        ).fetchall()
        return [r[0] for r in rows]


def get_all_location_names(user_id: str) -> list[str]:
    """Return location names accessible to the user (for context injection)."""
    allowed = get_user_allowed_locations(user_id)
    with _SessionLocal() as session:
        if allowed is None:
            rows = session.execute(
                text("SELECT name FROM locations WHERE is_active = true ORDER BY name")
            ).fetchall()
        elif not allowed:
            return []
        else:
            placeholders = ", ".join(f"'{loc}'" for loc in allowed)
            rows = session.execute(
                text(f"SELECT name FROM locations WHERE id IN ({placeholders}) ORDER BY name")
            ).fetchall()
        return [r[0] for r in rows]
