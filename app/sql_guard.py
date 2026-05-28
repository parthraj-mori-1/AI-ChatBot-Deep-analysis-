"""
chatbot/app/sql_guard.py

AST-level SQL validation using sqlglot.
Ensures queries are pure SELECT on allowed tables only.
"""
import sqlglot
import sqlglot.expressions as exp

from app.db import KNOWN_COLUMNS

ALLOWED_TABLES = set(KNOWN_COLUMNS.keys())

FORBIDDEN_TYPES = (
    exp.Insert, exp.Update, exp.Delete,
    exp.Drop, exp.Create, exp.Alter, exp.Command,
)


class UnsafeQueryError(ValueError):
    pass


class ColumnValidationError(ValueError):
    pass


def validate_and_sanitize(sql: str) -> str:
    """
    Parse, validate, and sanitize a SQL string.
    - Allows only SELECT on consumption_data / locations
    - Validates column names
    - Injects LIMIT 100 on raw row queries
    Returns the sanitized SQL string.
    Raises UnsafeQueryError or ColumnValidationError on violations.
    """
    try:
        statements = sqlglot.parse(sql, dialect="postgres")
    except sqlglot.errors.ParseError as exc:
        raise UnsafeQueryError(f"SQL parse error: {exc}") from exc

    if not statements or len(statements) != 1:
        raise UnsafeQueryError("Expected exactly one SQL statement.")

    stmt = statements[0]

    if not isinstance(stmt, (exp.Select, exp.With)):
        raise UnsafeQueryError(f"Only SELECT allowed. Got: {type(stmt).__name__}")

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_TYPES):
            raise UnsafeQueryError(f"Forbidden operation: {type(node).__name__}")

    referenced = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name}
    disallowed = referenced - ALLOWED_TABLES
    if disallowed:
        raise UnsafeQueryError(
            f"Disallowed tables: {disallowed}. Only {ALLOWED_TABLES} are permitted."
        )

    # Build alias map
    alias_map: dict[str, str] = {}
    for t in stmt.find_all(exp.Table):
        if t.alias and t.name:
            alias_map[t.alias.lower()] = t.name.lower()

    # Collect SELECT-level aliases (valid in ORDER BY / GROUP BY)
    select_aliases: set[str] = {
        e.alias.lower() for e in stmt.find_all(exp.Alias) if e.alias
    }

    for col in stmt.find_all(exp.Column):
        col_name = col.name.lower() if col.name else None
        if not col_name or col_name in select_aliases:
            continue
        table_ref = col.table.lower() if col.table else None
        if table_ref and table_ref in alias_map:
            table_ref = alias_map[table_ref]
        if table_ref:
            allowed = KNOWN_COLUMNS.get(table_ref, set())
            if col_name not in allowed:
                raise ColumnValidationError(
                    f"Column '{col_name}' not in table '{table_ref}'. "
                    f"Available: {sorted(allowed)}"
                )
        elif len(referenced) == 1:
            tname = next(iter(referenced))
            allowed = KNOWN_COLUMNS.get(tname, set())
            if col_name not in allowed:
                raise ColumnValidationError(
                    f"Column '{col_name}' not in table '{tname}'. "
                    f"Available: {sorted(allowed)}"
                )

    # Inject LIMIT for raw row queries
    has_agg = bool(stmt.find(exp.AggFunc))
    has_grp = bool(stmt.find(exp.Group))
    has_lim = bool(stmt.find(exp.Limit))

    if has_agg and not has_grp:
        stmt = stmt.set("order", None) or stmt
        stmt = stmt.set("limit", None) or stmt

    if not has_lim and not has_agg and not has_grp:
        stmt = stmt.limit(100)

    return stmt.sql(dialect="postgres")


def inject_location_filter(sql: str, location_ids: list[str]) -> str:
    """
    Inject a location-based filter for tenant access control.

    Handles all tables that are scoped to locations:
      - locations            → filter on locations.id
      - consumption_data     → filter on consumption_data.location_id
      - hedge_data           → filter on hedge_data.location_id
      - forecasts            → filter on forecasts.location_id
      - forecast_overrides   → filter on forecast_overrides.location_id
      - cost_overrides       → filter on cost_overrides.location_id
      - open_volumes         → filter on open_volumes.location_id

    Priority when multiple tables are present:
      1. If `locations` is in the query → filter on locations.id
         (covers all joins since other tables FK into locations)
      2. Otherwise → filter on the first location-scoped table found

    Tables with no location scope (historical_market_prices, calendar_prices)
    are market/reference data — no filter needed.
    """
    # Tables that carry a location_id column (filter column name)
    LOCATION_SCOPED: dict[str, str] = {
        "consumption_data":   "location_id",
        "hedge_data":         "location_id",
        "forecasts":          "location_id",
        "forecast_overrides": "location_id",
        "cost_overrides":     "location_id",
        "open_volumes":       "location_id",
    }

    statements = sqlglot.parse(sql, dialect="postgres")
    if not statements:
        return sql

    stmt = statements[0]
    top_tables: set[str] = set()
    top_aliases: dict[str, str] = {}

    def _collect(node):
        if isinstance(node, exp.Table) and node.name:
            name = node.name.lower()
            top_tables.add(name)
            if node.alias:
                top_aliases[node.alias.lower()] = name

    from_clause = stmt.args.get("from")
    if from_clause:
        _collect(from_clause.this)
    for join in (stmt.args.get("joins") or []):
        _collect(join.this)

    # Determine which column/table to filter on
    filter_col: str | None = None

    if "locations" in top_tables:
        # Filter on locations.id — covers all joined tables via FK
        alias = next((a for a, t in top_aliases.items() if t == "locations"), None)
        filter_col = f"{alias}.id" if alias else "locations.id"
    else:
        # Find the first location-scoped table present in the query
        for table_name, col_name in LOCATION_SCOPED.items():
            if table_name in top_tables:
                alias = next((a for a, t in top_aliases.items() if t == table_name), None)
                filter_col = f"{alias}.{col_name}" if alias else f"{table_name}.{col_name}"
                break

    # No location-scoped table found — nothing to filter (e.g. market price tables)
    if filter_col is None:
        return sql

    if not location_ids:
        loc_filter = exp.condition("1 = 0")
    else:
        quoted = ", ".join(f"'{lid}'" for lid in location_ids)
        loc_filter = exp.condition(f"{filter_col} IN ({quoted})")

    stmt = stmt.where(loc_filter)
    return stmt.sql(dialect="postgres")
