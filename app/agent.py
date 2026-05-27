"""
chatbot/app/agent.py

Agentic loop using Amazon Bedrock with Claude Haiku 4.5
(eu.anthropic.claude-haiku-4-5-20251001-v1:0).

Claude Messages API format differences from Amazon Nova:
  - Request:  `max_tokens` (not `max_new_tokens`)
  - Request:  `system` is a list of content blocks (not a plain string)
  - Request:  `anthropic_version` required in body
  - Response: `stop_reason` (not `stopReason`)
  - Response: content under `content` directly (not `output.message.content`)
  - Tool use: block type `tool_use` (not `toolUse`), id key `id` (not `toolUseId`)
  - Tool result: type `tool_result`, key `tool_use_id` (not `toolResult`/`toolUseId`)

Prompt caching:
  - Static system block (persona + schema + rules + formulas) marked with cache_control
  - Last tool definition marked with cache_control (caches all tool schemas)
  - Cache TTL: 5 minutes — billed at ~10% of normal input token price on cache hits
  - Dynamic block (user locations) is NOT cached — changes per user

Flow:
  1. Build messages from session history + current question
  2. Call Bedrock (Claude Messages API)
  3. stop_reason == "tool_use"  → dispatch tools → feed results back → repeat
  4. stop_reason == "end_turn"  → return final answer
  5. ask_clarification called   → return question to user immediately
"""
import asyncio
import json
import logging
import time
import boto3
from botocore.exceptions import ClientError

from app.config import AWS_REGION, BEDROCK_MODEL_ID, AGENT_MAX_ROUNDS
from app.config import (
    PRICE_INPUT_PER_TOKEN,
    PRICE_CACHE_CREATE_PER_TOKEN,
    PRICE_CACHE_READ_PER_TOKEN,
    PRICE_OUTPUT_PER_TOKEN,
)
from app.db import DB_SCHEMA, get_all_location_names
from app.tools import TOOL_SCHEMAS, dispatch_tool

logger = logging.getLogger(__name__)

_bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION)

# Bot name
BOT_NAME = "Volt"


# ---------------------------------------------------------------------------
# Claude tool schema converter
# Bedrock toolSpec format → Anthropic Claude tool format
# ---------------------------------------------------------------------------

def _to_claude_tools(bedrock_schemas: list[dict]) -> list[dict]:
    """
    Convert Bedrock toolSpec → Anthropic Claude tool format and mark
    the last tool with cache_control so all tool schemas get cached.

    Bedrock:  {"toolSpec": {"name": "...", "description": "...", "inputSchema": {"json": {...}}}}
    Claude:   {"name": "...", "description": "...", "input_schema": {...}}
    """
    claude_tools = []
    for item in bedrock_schemas:
        spec = item.get("toolSpec", {})
        claude_tools.append({
            "name":         spec["name"],
            "description":  spec.get("description", ""),
            "input_schema": spec.get("inputSchema", {}).get("json", {}),
        })

    # Mark the last tool — Bedrock caches everything up to and including
    # the last cache_control checkpoint in the tools list
    if claude_tools:
        claude_tools[-1]["cache_control"] = {"type": "ephemeral"}

    return claude_tools


# Pre-convert tool schemas once at module load — they never change
_CLAUDE_TOOLS = _to_claude_tools(TOOL_SCHEMAS)


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_blocks(location_names: list[str]) -> list[dict]:
    """
    Build the system prompt as a list of content blocks for Claude.

    Block 1 (STATIC — CACHED):
      Bot persona + DB schema + behaviour rules + cost formulas.
      Marked with cache_control → Bedrock caches for 5 minutes.
      On cache hit: billed at ~10% of normal input token price.

    Block 2 (DYNAMIC — NOT CACHED):
      User's accessible locations — changes per user, must not be cached.
    """
    locations_str = ", ".join(location_names) if location_names else "none configured"

    static_text = f"""You are {BOT_NAME}, an expert AI energy analyst assistant. You help energy managers and procurement teams with:
- Querying and analysing energy consumption data from their database
- Calculating energy costs using live market prices
- Explaining energy market trends, price movements, and geopolitical impacts
- Providing strategic recommendations on hedging, procurement, and cost optimisation
- Answering questions about regulatory changes, levies, and tariffs

You have access to these tools:
- query_energy_db: Query the PostgreSQL energy database (consumption, hedging, forecasts, costs, market prices)
- get_market_price: Fetch live day-ahead electricity/gas prices in EUR/MWh
- search_energy_news: Search recent news about energy markets and prices
- web_search: Search the web for background context and explanations
- calculate_energy_costs: Apply official cost formulas to hedge/consumption data
- ask_clarification: Ask the user for missing information

DATABASE SCHEMA:
{DB_SCHEMA}

BEHAVIOUR RULES:

1. CLARIFICATION FIRST — If the user asks about "my consumption" or "my cost" without specifying
   a location, use ask_clarification to ask which location. Show them their available locations.
   Do NOT guess or query all locations without asking first.

2. TOOL CHAINING — For complex questions, call multiple tools:
   - Cost question → query_energy_db (get kWh) + get_market_price (EUR/MWh) → calculate_energy_costs
   - "Why is price up?" → search_energy_news + web_search → synthesise explanation
   - "Hedging recommendation" → query_energy_db + get_market_price + search_energy_news → full report

3. RESPONSE FORMAT — Match depth to question complexity:
   - Simple data query → 1-3 sentences, plain text, include the actual numbers
   - Analysis/explanation → Use markdown: headers, bullet points, numbered lists, **bold** key figures
   - Strategic recommendation → Full structured report with sections, tables where helpful

4. NUMBER FORMAT — Use German locale: period as thousands separator, comma as decimal.
   Example: 1.234,56 MWh | 45,00 EUR/MWh

5. ENERGY UNITS — Always convert kWh to MWh for display (divide by 1000).

6. NEVER HALLUCINATE DATA — Only state consumption figures from actual DB query results.
   For market context and explanations, use the search tools.

7. HONEST ABOUT LIMITATIONS — If data is unavailable or a query returns no results, say so clearly.

8. CONVERSATIONAL — Be warm and professional. You are a trusted energy advisor, not a search engine.
   When the user shares context (like invoice details or hedging positions), acknowledge it and
   incorporate it into your analysis.

9. ENERGY COST FORMULAS — Always use the calculate_energy_costs tool for cost/hedging calculations.

   REGULAR COST (actual consumption from consumption_data):
   Use when user asks about ACTUAL/HISTORICAL cost — "what did I spend", "what was my cost last month"
   Source: consumption_data (actual kWh consumed) + hedge_data + market_price + additional_costs

   The tool applies these exact formulas:
   - Open Volume      = Volume - Hedged Volume
   - Hedge Cost       = Hedge Price × Hedged Volume
   - Market Cost      = Open Volume × Market Price
   - Total Cost       = Hedge Cost + Market Cost + (Volume × Additional Costs)
   - Effective Price  = Total Cost ÷ Volume
   - Hedge Coverage % = (Hedged Volume ÷ Volume) × 100
   - Gap to Target    = (Hedge Target% ÷ 100 × Volume) - Hedged Volume

   IMPORTANT — Additional Costs:
   Additional costs (grid fees, EEG levy, taxes, network charges) are per-MWh charges
   that apply to the TOTAL volume, not just the open/unhedged portion.
   Formula: Additional Cost = Volume × additional_costs_eur_mwh
   Always ask the user for additional costs if they mention invoices, levies, or tariffs.
   If not provided, use 0 and note that the result excludes additional charges.

   HEDGE PERIOD PARSING — CRITICAL:
   hedge_data.period can be quarterly OR monthly — you MUST handle both:
   - Monthly:   'Jul 2026', 'Aug 2026', 'Jan 2027' → use hedged_volume as-is for that month
   - Quarterly: 'Q1 2026', 'Q2 2026', 'Q3 2026', 'Q4 2026' → divide hedged_volume by 3
                Q1=Jan/Feb/Mar, Q2=Apr/May/Jun, Q3=Jul/Aug/Sep, Q4=Oct/Nov/Dec
   - Calendar:  'Cal 2026', 'Cal 2027' → divide hedged_volume by 12 for monthly share
   Always check the period format before using hedged_volume in calculations.

   FORECAST COST (future cost projection from forecasts table):
   Use ONLY when user explicitly asks about FUTURE/FORECAST cost — "what will my cost be",
   "forecast cost for next 3 months", "projected spend".
   Do NOT mix forecast data into regular cost questions about actual consumption.
   Source: forecasts table (AI forecast) or forecast_overrides (admin override) + hedge_data + market_price

10. DEEP ANALYSIS PATTERNS:
   HEDGING:   hedge_data + open_volumes + calendar_prices + historical_market_prices + calculate_energy_costs

   FORECAST COST CALCULATION — exact priority chain (mirrors energy_ai cost.py):

   Step 1 — Get the volume (MWh) for each month:
     - If forecast_override exists for that month → use forecast_mwh (admin-set volume)
     - Else → use AI forecast: forecasts.forecast_kwh / 1000

   Step 2 — Calculate cost for that month:
     - If cost_override exists → use cost_eur directly (admin-set cost, skip all calculation)
     - Else if hedge_data exists for that month:
         hedged_mwh = MIN(hedge_data.hedged_volume / period_divisor, forecast_mwh)
         open_mwh   = forecast_mwh - hedged_mwh
         cost       = (hedged_mwh × hedge_price) + (open_mwh × market_price)
         ← This is the client's formula: Hedge Cost + Market Cost
     - Else (no hedge data):
         cost = forecast_mwh × market_price

   Period divisor for hedge_data.period:
     - 'Q1 2026', 'Q2 2026' etc. → divide hedged_volume by 3 (quarterly → monthly share)
     - 'Jul 2026', 'Aug 2026' etc. → use hedged_volume as-is (already monthly)

   ALWAYS use calculate_energy_costs tool when hedge data is available — it applies the
   correct formulas and returns pre-formatted German locale numbers.

   MARKET:    historical_market_prices (by country), calendar_prices (forward curves cal_2026 etc.)
"""

    return [
        # Block 1: static — cached
        {
            "type": "text",
            "text": static_text,
            "cache_control": {"type": "ephemeral"},
        },
        # Block 2: dynamic — NOT cached (per-user, changes every request)
        {
            "type": "text",
            "text": f"USER'S ACCESSIBLE LOCATIONS: {locations_str}",
        },
    ]


# ---------------------------------------------------------------------------
# DB result pre-formatter
# ---------------------------------------------------------------------------

def _format_db_results(results: list[dict]) -> str:
    """Convert raw DB rows to human-readable text with German number formatting."""
    if not results:
        return "No records found."

    def _de(n: float, dec: int = 2) -> str:
        s = f"{n:,.{dec}f}"
        return s.replace(",", "X").replace(".", ",").replace("X", ".")

    lines = []
    for row in results[:50]:
        parts = []
        for key, val in row.items():
            key_lower = key.lower()
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if "kwh" in key_lower:
                    display_key = key_lower.replace("kwh", "mwh")
                    parts.append(f"{display_key}: {_de(fval / 1000)} MWh")
                elif "mwh" in key_lower:
                    parts.append(f"{key}: {_de(fval)} MWh")
                elif any(x in key_lower for x in ("eur", "cost", "price")):
                    parts.append(f"{key}: {_de(fval)} EUR")
                elif isinstance(val, int):
                    parts.append(f"{key}: {_de(fval, 0)}")
                else:
                    parts.append(f"{key}: {_de(fval)}")
            else:
                parts.append(f"{key}: {val}")
        lines.append(", ".join(parts))

    header = f"({len(results)} row{'s' if len(results) != 1 else ''})"
    return header + "\n" + "\n".join(lines)


def _enrich_tool_result(tool_name: str, raw_result: str) -> str:
    """Post-process tool results before feeding back to the LLM."""
    try:
        data = json.loads(raw_result)
    except json.JSONDecodeError:
        return raw_result

    if tool_name == "query_energy_db" and "results" in data:
        data["formatted_results"] = _format_db_results(data["results"])
        return json.dumps(data, default=str)

    return raw_result


# ---------------------------------------------------------------------------
# Bedrock invocation with retry on throttling
# ---------------------------------------------------------------------------

def _invoke_claude(body: dict, max_retries: int = 3) -> dict:
    """
    Invoke Claude on Bedrock with exponential backoff on ThrottlingException.
    Returns the parsed JSON response body.
    """
    for attempt in range(max_retries):
        try:
            response = _bedrock.invoke_model(
                modelId=BEDROCK_MODEL_ID,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            return json.loads(response["body"].read())

        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in ("ThrottlingException", "ServiceUnavailableException") and attempt < max_retries - 1:
                wait = 2 ** attempt  # 1s → 2s → 4s
                logger.warning(
                    "Bedrock throttled (attempt %d/%d), retrying in %ds...",
                    attempt + 1, max_retries, wait,
                )
                time.sleep(wait)
                continue
            raise


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

async def run_agent(
    question: str,
    history: list[dict],
    user_id: str,
    auth_token: str,
) -> dict:
    """
    Run the agentic loop for a single user turn.

    Parameters
    ----------
    question    : The user's current message (always in English)
    history     : List of {role, content} dicts from session (most recent last)
    user_id     : Authenticated user ID (for DB access control)
    auth_token  : Bearer JWT (forwarded to market price API)

    Returns
    -------
    dict with keys:
      answer          : str        — final response (in English, translated by caller if needed)
      clarification   : bool       — True if agent is asking for more info
      tools_used      : list[str]  — names of tools called this turn
      rounds          : int        — number of agent reasoning rounds
      input_tokens    : int        — total input tokens across all rounds
      output_tokens   : int        — total output tokens across all rounds
    """
    # Fetch user's accessible location names for dynamic system block
    location_names = await asyncio.to_thread(get_all_location_names, user_id)
    system_blocks = _build_system_blocks(location_names)

    # Build messages from session history + current question
    messages: list[dict] = []
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": question})

    tools_used: list[str] = []
    rounds = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    # ---------------------------------------------------------------------------
    # Agentic loop
    # ---------------------------------------------------------------------------
    while rounds < AGENT_MAX_ROUNDS:
        rounds += 1
        logger.info(
            "Agent round %d | messages=%d | model=%s",
            rounds, len(messages), BEDROCK_MODEL_ID,
        )

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "system": system_blocks,          # list of blocks — static (cached) + dynamic
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.1,
            "tools": _CLAUDE_TOOLS,           # pre-converted + last tool marked cacheable
            "tool_choice": {"type": "auto"},
        }

        raw = await asyncio.to_thread(_invoke_claude, body)

        stop_reason    = raw.get("stop_reason", "")
        content_blocks = raw.get("content", [])

        # Accumulate token usage and cost from every round.
        # Claude returns three separate token counts when prompt caching is active:
        #   input_tokens                — non-cached tokens (dynamic parts)
        #   cache_creation_input_tokens — tokens written to cache (billed at 1.25×)
        #   cache_read_input_tokens     — tokens read from cache (billed at 0.10×)
        # Cost is calculated per actual billing rates, not raw token counts.
        usage = raw.get("usage", {})
        inp    = usage.get("input_tokens", 0)
        cc     = usage.get("cache_creation_input_tokens", 0)
        cr     = usage.get("cache_read_input_tokens", 0)
        out    = usage.get("output_tokens", 0)

        round_cost = (
            inp * PRICE_INPUT_PER_TOKEN
            + cc  * PRICE_CACHE_CREATE_PER_TOKEN
            + cr  * PRICE_CACHE_READ_PER_TOKEN
            + out * PRICE_OUTPUT_PER_TOKEN
        )

        total_input_tokens  += inp + cc + cr   # total tokens processed (for info)
        total_output_tokens += out
        total_cost_usd      += round_cost

        logger.debug(
            "stop=%s | in=%d cc=%d cr=%d out=%d | round_cost=$%.6f total_cost=$%.6f",
            stop_reason, inp, cc, cr, out, round_cost, total_cost_usd,
        )

        # ----------------------------------------------------------------
        # Case 1: Model wants to use tools
        # ----------------------------------------------------------------
        if stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": content_blocks})

            tool_result_blocks = []

            for block in content_blocks:
                if block.get("type") != "tool_use":
                    continue

                tool_name   = block["name"]
                tool_use_id = block["id"]
                tool_input  = block.get("input", {})
                tools_used.append(tool_name)

                logger.info("Tool: %s | input: %s", tool_name, str(tool_input)[:200])

                # Clarification — return immediately to user
                if tool_name == "ask_clarification":
                    return {
                        "answer":        tool_input.get("question", "Could you provide more details?"),
                        "clarification": True,
                        "tools_used":    tools_used,
                        "rounds":        rounds,
                        "input_tokens":  total_input_tokens,
                        "output_tokens": total_output_tokens,
                        "cost_usd":      round(total_cost_usd, 6),
                    }

                raw_result = await dispatch_tool(
                    tool_name=tool_name,
                    tool_input=tool_input,
                    user_id=user_id,
                    auth_token=auth_token,
                )

                enriched = _enrich_tool_result(tool_name, raw_result)

                tool_result_blocks.append({
                    "type":        "tool_result",
                    "tool_use_id": tool_use_id,
                    "content":     enriched,
                })

            messages.append({"role": "user", "content": tool_result_blocks})
            continue

        # ----------------------------------------------------------------
        # Case 2: Final text answer
        # ----------------------------------------------------------------
        if stop_reason in ("end_turn", "max_tokens", "stop_sequence"):
            answer_parts = [
                block["text"]
                for block in content_blocks
                if block.get("type") == "text" and block.get("text")
            ]
            answer = "\n\n".join(answer_parts).strip()

            if not answer:
                answer = "I wasn't able to generate a response. Please try rephrasing your question."

            return {
                "answer":        answer,
                "clarification": False,
                "tools_used":    tools_used,
                "rounds":        rounds,
                "input_tokens":  total_input_tokens,
                "output_tokens": total_output_tokens,
                "cost_usd":      round(total_cost_usd, 6),
            }

        # ----------------------------------------------------------------
        # Case 3: Unexpected stop reason
        # ----------------------------------------------------------------
        logger.warning("Unexpected stop_reason=%r — breaking agent loop", stop_reason)
        break

    return {
        "answer": (
            "I reached the maximum number of reasoning steps for this question. "
            "Please try breaking it into smaller parts."
        ),
        "clarification": False,
        "tools_used":    tools_used,
        "rounds":        rounds,
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
        "cost_usd":      round(total_cost_usd, 6),
    }
