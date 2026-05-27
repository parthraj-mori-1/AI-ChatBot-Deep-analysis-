"""
chatbot/app/tools.py

All agent tools — each tool is:
  1. A JSON schema (passed to Bedrock via toolConfig)
  2. An async executor function

Tools:
  - query_energy_db        : SQL SELECT against PostgreSQL (all tables)
  - get_market_price       : Live day-ahead EUR/MWh from BAE API
  - search_energy_news     : DuckDuckGo news search (no API key needed)
  - web_search             : DuckDuckGo general web search
  - calculate_energy_costs : Official client cost formulas (Python arithmetic)
  - ask_clarification      : Natural slot-filling — ask user for missing info
"""
import asyncio
import json
import logging
from datetime import date

import httpx

from app.config import MARKET_PRICE_API_URL, DEFAULT_PRICE_PER_KWH
from app.db import run_select, get_user_allowed_locations
from app.sql_guard import (
    validate_and_sanitize,
    inject_location_filter,
    UnsafeQueryError,
    ColumnValidationError,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas — passed to Bedrock toolConfig / Claude tools list
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "toolSpec": {
            "name": "query_energy_db",
            "description": (
                "Execute a SELECT query against the energy database to retrieve "
                "consumption data, hedging positions, forecasts, costs, "
                "or market prices. Use this for ANY question about actual data figures, "
                "trends, comparisons, or location data. "
                "Available tables: consumption_data, locations, hedge_data, forecasts, "
                "forecast_overrides, cost_overrides, open_volumes, historical_market_prices, "
                "calendar_prices."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": (
                                "A valid PostgreSQL SELECT query. "
                                "Always filter quality = 'VALID' for consumption_data queries. "
                                "Use ILIKE for location name matching (e.g. WHERE l.name ILIKE '%munich%'). "
                                "Use DATE_TRUNC and CURRENT_DATE for time filters. "
                                "energy_type values must be uppercase: 'ELECTRICITY' or 'GAS'. "
                                "For hedge analysis: query hedge_data table. "
                                "For forecasts: check forecast_overrides first (manual overrides take priority), then forecasts. "
                                "For forward/futures prices: query calendar_prices (product_type like 'cal_2026'). "
                                "For historical country-level prices: query historical_market_prices. "
                                "For open/unhedged exposure: query open_volumes table."
                            ),
                        }
                    },
                    "required": ["sql"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "get_market_price",
            "description": (
                "Fetch the current day-ahead market price in EUR/MWh for electricity or gas "
                "from the live BAE market price API. "
                "Use this when the user asks about energy prices, tariffs, or cost calculations. "
                "Also use this alongside query_energy_db when calculating total energy costs "
                "or hedging analysis that requires the current market price."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "energy_type": {
                            "type": "string",
                            "enum": ["ELECTRICITY", "GAS"],
                            "description": "The energy type to fetch the price for.",
                        },
                        "target_date": {
                            "type": "string",
                            "description": (
                                "Date in YYYY-MM-DD format. "
                                "Defaults to today if omitted. "
                                "Use for historical price lookups (e.g. 'what was the price yesterday')."
                            ),
                        },
                    },
                    "required": ["energy_type"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "search_energy_news",
            "description": (
                "Search for recent news articles about energy markets, gas/electricity prices, "
                "geopolitical events affecting energy supply, regulatory changes, levies, "
                "or any external factors impacting energy costs. "
                "Use this when the user asks WHY prices changed, about market trends, "
                "geopolitical impacts on energy, regulatory changes, levy increases, "
                "or any question requiring current world knowledge about energy markets. "
                "Examples: 'why is Bulgaria levy increasing', 'impact of war on gas prices', "
                "'TTF natural gas price forecast', 'EU energy regulation changes'."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Search query for energy news. Be specific — include "
                                "country, energy type, and topic for best results. "
                                "Examples: 'Bulgaria renewable energy levy increase 2026', "
                                "'European gas prices geopolitical war impact', "
                                "'TTF natural gas price forecast Q3 2026'."
                            ),
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of news articles to return. Default 5, max 10.",
                            "default": 5,
                        },
                        "time_limit": {
                            "type": "string",
                            "enum": ["d", "w", "m"],
                            "description": (
                                "Time filter for news recency. "
                                "d = last 24 hours, w = last week (default), m = last month."
                            ),
                            "default": "w",
                        },
                    },
                    "required": ["query"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "web_search",
            "description": (
                "Search the web for general information, explanations, or background context. "
                "Use this for questions about energy regulations, market mechanisms, "
                "hedging strategies, technical explanations, country-specific energy policies, "
                "or any topic requiring broader context beyond recent news headlines. "
                "Examples: 'how does TTF gas pricing work', 'EU renewable energy directive explained', "
                "'energy hedging best practices', 'Bulgaria EWRC regulatory framework'."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Web search query. Be specific for best results.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of results to return. Default 5.",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "calculate_energy_costs",
            "description": (
                "Calculate energy costs using the official client formulas. "
                "Use this whenever you need to compute open volumes, hedge costs, market costs, "
                "total costs, or effective price from hedge data or consumption data. "
                "Always use this tool for cost calculations — it applies the exact formulas "
                "and returns pre-formatted German locale numbers. "
                "Inputs typically come from query_energy_db results combined with get_market_price."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "volume_mwh": {
                            "type": "number",
                            "description": "Total planned/consumed volume in MWh (planned_volume from hedge_data).",
                        },
                        "hedged_volume_mwh": {
                            "type": "number",
                            "description": "Volume already hedged in MWh (hedged_volume from hedge_data).",
                        },
                        "hedge_price_eur_mwh": {
                            "type": "number",
                            "description": "Average price of the hedged volume in EUR/MWh (hedge_price from hedge_data).",
                        },
                        "market_price_eur_mwh": {
                            "type": "number",
                            "description": "Current market price for the open (unhedged) volume in EUR/MWh (from get_market_price tool).",
                        },
                        "additional_costs_eur_mwh": {
                            "type": "number",
                            "description": (
                                "Additional costs per MWh in EUR/MWh — e.g. grid fees, EEG levy, taxes, "
                                "network charges. Use 0 if not applicable or unknown."
                            ),
                            "default": 0,
                        },
                        "label": {
                            "type": "string",
                            "description": "Optional label for this calculation, e.g. 'Jul 2026 - Electricity - Munich'.",
                        },
                    },
                    "required": [
                        "volume_mwh",
                        "hedged_volume_mwh",
                        "hedge_price_eur_mwh",
                        "market_price_eur_mwh",
                    ],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "ask_clarification",
            "description": (
                "Ask the user for missing or ambiguous information needed to answer their question. "
                "Use this when: "
                "(1) the user asks about 'my consumption' or 'my cost' without specifying a location, "
                "(2) the user asks for a time period that is unclear or missing, "
                "(3) the question is ambiguous in a way that would lead to an incorrect answer. "
                "Do NOT use this if you can make a reasonable assumption or if the question is clear enough. "
                "Ask ONE clear, specific question — do not ask multiple questions at once."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": (
                                "The clarifying question to ask the user. "
                                "Be specific, helpful, and show the available options. "
                                "Example: 'Which location are you asking about? "
                                "Your available locations are: Munich, Surat, Rajkot.' "
                                "Example: 'Which time period would you like — this month, last month, or a specific date range?'"
                            ),
                        }
                    },
                    "required": ["question"],
                }
            },
        }
    },
]


# ---------------------------------------------------------------------------
# Tool executors
# ---------------------------------------------------------------------------

async def execute_query_energy_db(sql: str, user_id: str) -> dict:
    """Validate, sanitize, apply tenant access control, and execute a SELECT query."""
    try:
        sql = validate_and_sanitize(sql)
    except (UnsafeQueryError, ColumnValidationError) as exc:
        return {"error": str(exc), "results": []}

    allowed = get_user_allowed_locations(user_id)
    if allowed is not None:
        sql = inject_location_filter(sql, allowed)

    try:
        results = await run_select(sql)
        return {"results": results, "row_count": len(results), "sql_executed": sql}
    except Exception as exc:
        logger.error("DB query failed: %s | SQL: %s", exc, sql)
        return {"error": f"Query failed: {exc}", "results": []}


async def execute_get_market_price(
    energy_type: str,
    token: str,
    target_date: str | None = None,
) -> dict:
    """Fetch day-ahead market price from BAE API with default fallback."""
    energy_map = {"ELECTRICITY": "power", "GAS": "gas"}
    energy_param = energy_map.get(energy_type)
    if not energy_param:
        return {"error": f"Unknown energy_type: {energy_type}"}

    query_date = target_date or date.today().isoformat()

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                MARKET_PRICE_API_URL,
                params={"energy": energy_param, "product": "day_ahead", "date": query_date},
                headers={"Authorization": f"Bearer {token}"},
            )
            resp.raise_for_status()
            data = resp.json()

        if not data or not isinstance(data, list):
            raise ValueError("Empty response")

        values = [float(item["value"]) for item in data if "value" in item]
        if not values:
            raise ValueError("No price values in response")

        avg = round(sum(values) / len(values), 4)
        return {
            "energy_type": energy_type,
            "date": query_date,
            "price_eur_per_mwh": avg,
            "price_eur_per_kwh": round(avg / 1000, 6),
            "source": "market_api",
            "data_points": len(values),
        }

    except Exception as exc:
        logger.warning("Market price API failed: %s — using default", exc)
        default_mwh = DEFAULT_PRICE_PER_KWH * 1000
        return {
            "energy_type": energy_type,
            "date": query_date,
            "price_eur_per_mwh": default_mwh,
            "price_eur_per_kwh": DEFAULT_PRICE_PER_KWH,
            "source": "default_fallback",
            "note": "Live price unavailable, using configured default.",
        }


async def execute_search_energy_news(
    query: str,
    max_results: int = 5,
    time_limit: str = "w",
) -> dict:
    """Search DuckDuckGo news for energy-related articles."""
    try:
        from ddgs import DDGS

        def _search():
            return DDGS().news(
                query,              # positional arg — avoids keyword arg version issues
                region="us-en",
                safesearch="moderate",
                timelimit=time_limit,
                max_results=min(max_results, 10),
            ) or []

        raw = await asyncio.to_thread(_search)
        articles = [
            {
                "title":  item.get("title", ""),
                "body":   item.get("body", ""),
                "source": item.get("source", ""),
                "date":   item.get("date", ""),
                "url":    item.get("url", ""),
            }
            for item in raw
        ]
        return {"query": query, "article_count": len(articles), "articles": articles}

    except Exception as exc:
        logger.warning("News search failed for query=%r: %s", query, exc)
        return {"query": query, "article_count": 0, "articles": [], "error": str(exc)}


async def execute_web_search(query: str, max_results: int = 5) -> dict:
    """Search DuckDuckGo web for general information."""
    try:
        from ddgs import DDGS

        def _search():
            return DDGS().text(
                query,              # positional arg — avoids keyword arg version issues
                region="us-en",
                safesearch="moderate",
                timelimit="y",
                max_results=min(max_results, 8),
            ) or []

        raw = await asyncio.to_thread(_search)
        results = [
            {
                "title": item.get("title", ""),
                "body":  item.get("body", ""),
                "url":   item.get("href", ""),
            }
            for item in raw
        ]
        return {"query": query, "result_count": len(results), "results": results}

    except Exception as exc:
        logger.warning("Web search failed for query=%r: %s", query, exc)
        return {"query": query, "result_count": 0, "results": [], "error": str(exc)}


def execute_ask_clarification(question: str) -> dict:
    """Returns the clarification question — the agent loop surfaces this to the user immediately."""
    return {"clarification_needed": True, "question": question}


def execute_calculate_energy_costs(
    volume_mwh: float,
    hedged_volume_mwh: float,
    hedge_price_eur_mwh: float,
    market_price_eur_mwh: float,
    additional_costs_eur_mwh: float = 0.0,
    label: str = "",
) -> dict:
    """
    Apply the official client energy cost formulas. All arithmetic in Python.

    Formulas:
      1. Open Volume     = Volume – Hedged Volume
      2. Hedge Cost      = Hedge Price × Hedged Volume
      3. Market Cost     = Open Volume × Market Price
      4. Total Costs     = Hedge Cost + Market Cost + (Volume × Additional Costs)
      5. Effective Price = Total Costs ÷ Volume
      6. Hedge Coverage  = (Hedged Volume ÷ Volume) × 100
    """
    if volume_mwh <= 0:
        return {"error": "volume_mwh must be greater than 0"}

    hedged_volume_mwh = min(hedged_volume_mwh, volume_mwh)  # clamp

    open_volume_mwh      = volume_mwh - hedged_volume_mwh
    hedge_cost_eur       = hedge_price_eur_mwh * hedged_volume_mwh
    market_cost_eur      = open_volume_mwh * market_price_eur_mwh
    additional_cost_eur  = volume_mwh * additional_costs_eur_mwh
    total_cost_eur       = hedge_cost_eur + market_cost_eur + additional_cost_eur
    effective_price      = total_cost_eur / volume_mwh
    hedge_coverage_pct   = (hedged_volume_mwh / volume_mwh) * 100

    def _de(n: float, dec: int = 2) -> str:
        s = f"{n:,.{dec}f}"
        return s.replace(",", "X").replace(".", ",").replace("X", ".")

    return {
        "label": label or "Energy Cost Calculation",
        "inputs": {
            "volume_mwh":               volume_mwh,
            "hedged_volume_mwh":        hedged_volume_mwh,
            "hedge_price_eur_mwh":      hedge_price_eur_mwh,
            "market_price_eur_mwh":     market_price_eur_mwh,
            "additional_costs_eur_mwh": additional_costs_eur_mwh,
        },
        "results": {
            "open_volume_mwh":          round(open_volume_mwh, 4),
            "hedge_coverage_pct":       round(hedge_coverage_pct, 2),
            "hedge_cost_eur":           round(hedge_cost_eur, 2),
            "market_cost_eur":          round(market_cost_eur, 2),
            "additional_cost_eur":      round(additional_cost_eur, 2),
            "total_cost_eur":           round(total_cost_eur, 2),
            "effective_price_eur_mwh":  round(effective_price, 4),
        },
        "formatted": {
            "open_volume_mwh":         _de(open_volume_mwh, 3) + " MWh",
            "hedge_coverage_pct":      _de(hedge_coverage_pct, 1) + " %",
            "hedge_cost_eur":          _de(hedge_cost_eur) + " EUR",
            "market_cost_eur":         _de(market_cost_eur) + " EUR",
            "additional_cost_eur":     _de(additional_cost_eur) + " EUR",
            "total_cost_eur":          _de(total_cost_eur) + " EUR",
            "effective_price_eur_mwh": _de(effective_price, 4) + " EUR/MWh",
        },
        "formulas_applied": [
            f"Open Volume = {_de(volume_mwh,3)} - {_de(hedged_volume_mwh,3)} = {_de(open_volume_mwh,3)} MWh",
            f"Hedge Cost = {_de(hedge_price_eur_mwh,4)} × {_de(hedged_volume_mwh,3)} = {_de(hedge_cost_eur)} EUR",
            f"Market Cost = {_de(open_volume_mwh,3)} × {_de(market_price_eur_mwh,4)} = {_de(market_cost_eur)} EUR",
            f"Total Costs = {_de(hedge_cost_eur)} + {_de(market_cost_eur)} + {_de(additional_cost_eur)} = {_de(total_cost_eur)} EUR",
            f"Effective Price = {_de(total_cost_eur)} ÷ {_de(volume_mwh,3)} = {_de(effective_price,4)} EUR/MWh",
        ],
    }


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------

async def dispatch_tool(
    tool_name: str,
    tool_input: dict,
    user_id: str,
    auth_token: str,
) -> str:
    """
    Execute the named tool with given inputs.
    Returns a JSON string to feed back into the Bedrock conversation.
    """
    logger.info("Tool: %s | input: %s", tool_name, json.dumps(tool_input)[:200])

    if tool_name == "query_energy_db":
        result = await execute_query_energy_db(sql=tool_input["sql"], user_id=user_id)

    elif tool_name == "get_market_price":
        result = await execute_get_market_price(
            energy_type=tool_input["energy_type"],
            token=auth_token,
            target_date=tool_input.get("target_date"),
        )

    elif tool_name == "search_energy_news":
        result = await execute_search_energy_news(
            query=tool_input["query"],
            max_results=tool_input.get("max_results", 5),
            time_limit=tool_input.get("time_limit", "w"),
        )

    elif tool_name == "web_search":
        result = await execute_web_search(
            query=tool_input["query"],
            max_results=tool_input.get("max_results", 5),
        )

    elif tool_name == "calculate_energy_costs":
        result = execute_calculate_energy_costs(
            volume_mwh=tool_input["volume_mwh"],
            hedged_volume_mwh=tool_input["hedged_volume_mwh"],
            hedge_price_eur_mwh=tool_input["hedge_price_eur_mwh"],
            market_price_eur_mwh=tool_input["market_price_eur_mwh"],
            additional_costs_eur_mwh=tool_input.get("additional_costs_eur_mwh", 0.0),
            label=tool_input.get("label", ""),
        )

    elif tool_name == "ask_clarification":
        result = execute_ask_clarification(question=tool_input["question"])

    else:
        result = {"error": f"Unknown tool: {tool_name}"}

    return json.dumps(result, default=str)
