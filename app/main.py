"""
chatbot/app/main.py

FastAPI application — agentic energy chatbot.

Features:
  - Multilingual: ?language=en (default) | ?language=de
  - Cost-based usage tracking ($4/day, $100/month hard limits)
  - Background UPSERT — never blocks the HTTP response
"""
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import (
    API_HOST, API_PORT, CORS_ORIGINS,
    DAILY_COST_LIMIT_USD, MONTHLY_COST_LIMIT_USD, USAGE_TIMEZONE,
)
from app.auth import verify_token
from app.agent import run_agent
from app.session import load_history, append_turn, delete_session, ping as redis_ping
from app.translate import translate_to_english, translate_to_language, normalize_language
from app.usage import (
    ensure_table,
    check_limits,
    record_usage,
    get_usage_summary,
    BudgetLimitExceeded,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_bearer = HTTPBearer()


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_ok = redis_ping()
    logger.info("Redis: %s", "OK" if redis_ok else "UNAVAILABLE (sessions disabled)")
    ensure_table()
    logger.info(
        "Cost limits: $%.2f/day | $%.2f/month | timezone: %s",
        DAILY_COST_LIMIT_USD, MONTHLY_COST_LIMIT_USD, USAGE_TIMEZONE,
    )
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Energy AI Chatbot — Volt",
    description=(
        "Agentic energy analyst chatbot powered by Amazon Bedrock + DuckDuckGo.\n\n"
        "**Language support:** `?language=en` (default) | `?language=de`\n\n"
        f"**Budget limits:** ${DAILY_COST_LIMIT_USD:.2f}/day · "
        f"${MONTHLY_COST_LIMIT_USD:.2f}/month (global, resets in {USAGE_TIMEZONE})"
    ),
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        description="Session ID for continuity. Auto-generated if omitted.",
    )


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float = Field(description="Estimated cost in USD for this request.")


class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    language: str = Field(default="en", description="'en' or 'de'")
    clarification: bool = Field(default=False)
    tools_used: list[str] = Field(default_factory=list)
    rounds: int = Field(default=1)
    token_usage: TokenUsage


class HealthResponse(BaseModel):
    status: str
    redis: str
    version: str
    supported_languages: list[str]
    daily_cost_limit_usd: float
    monthly_cost_limit_usd: float
    usage_timezone: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        redis="connected" if redis_ping() else "unavailable",
        version="2.2.0",
        supported_languages=["en", "de"],
        daily_cost_limit_usd=DAILY_COST_LIMIT_USD,
        monthly_cost_limit_usd=MONTHLY_COST_LIMIT_USD,
        usage_timezone=USAGE_TIMEZONE,
    )


@app.get("/usage", tags=["System"])
async def usage(token_payload: dict = Depends(verify_token)):
    """
    Current cost usage summary — daily and monthly.
    Shows cost in USD, limits, remaining budget, and % used.
    Period resets are based on USAGE_TIMEZONE (default: Europe/Berlin).
    """
    return await get_usage_summary()


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    req: ChatRequest,
    background_tasks: BackgroundTasks,
    language: str = Query(
        default="en",
        description="Response language: 'en' (English, default) or 'de' (German).",
    ),
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    token_payload: dict = Depends(verify_token),
):
    """
    Send a message to the energy AI analyst Volt.

    - `?language=en` — English (default, no translation overhead)
    - `?language=de` — German (translated via AWS Translate)

    Budget limits enforced globally (not per user):
    - Daily:   $4.00  (resets at midnight Europe/Berlin)
    - Monthly: $100.00 (resets on the 1st of each month)
    """
    user_id: str = token_payload.get("sub", "")
    original_question = req.question.strip()
    lang = normalize_language(language)

    if not original_question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # ------------------------------------------------------------------
    # Step 1: Check budget limits BEFORE running the agent (~2-5ms)
    # ------------------------------------------------------------------
    try:
        await check_limits()
    except BudgetLimitExceeded as exc:
        logger.warning("Budget limit exceeded: %s", exc.message)
        raise HTTPException(status_code=429, detail=exc.message)

    session_id = req.session_id or str(uuid.uuid4())

    logger.info(
        "Chat | user=%s session=%s lang=%s question=%s",
        user_id, session_id, lang, original_question[:80],
    )

    # ------------------------------------------------------------------
    # Step 2: Translate question to English if needed
    # ------------------------------------------------------------------
    if lang != "en":
        agent_question = await translate_to_english(original_question, source_lang=lang)
        logger.info("Translated question (%s→en): %s", lang, agent_question[:80])
    else:
        agent_question = original_question

    # ------------------------------------------------------------------
    # Step 3: Run agent (always in English)
    # ------------------------------------------------------------------
    history = load_history(session_id)

    try:
        result = await run_agent(
            question=agent_question,
            history=history,
            user_id=user_id,
            auth_token=credentials.credentials,
        )
    except Exception as exc:
        logger.exception("Agent error | user=%s question=%r", user_id, original_question)
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

    english_answer = result["answer"]
    clarification  = result["clarification"]
    tools_used     = result["tools_used"]
    rounds         = result["rounds"]
    input_tokens   = result.get("input_tokens", 0)
    output_tokens  = result.get("output_tokens", 0)
    cost_usd       = result.get("cost_usd", 0.0)

    # ------------------------------------------------------------------
    # Step 4: Translate answer back to requested language if needed
    # ------------------------------------------------------------------
    if lang != "en":
        final_answer = await translate_to_language(english_answer, target_lang=lang)
        logger.info(
            "Translated answer (en→%s): %d → %d chars",
            lang, len(english_answer), len(final_answer),
        )
    else:
        final_answer = english_answer

    # ------------------------------------------------------------------
    # Step 5: Persist session history (English for agent context)
    # ------------------------------------------------------------------
    append_turn(session_id, "user", agent_question)
    append_turn(session_id, "assistant", english_answer)

    # ------------------------------------------------------------------
    # Step 6: Record cost as background task (fire-and-forget)
    # Response is returned to user BEFORE this runs
    # ------------------------------------------------------------------
    background_tasks.add_task(record_usage, input_tokens, output_tokens, cost_usd)

    logger.info(
        "Chat done | user=%s lang=%s rounds=%d in=%d out=%d cost=$%.6f tools=%s",
        user_id, lang, rounds, input_tokens, output_tokens, cost_usd, tools_used,
    )

    return ChatResponse(
        session_id=session_id,
        question=original_question,
        answer=final_answer,
        language=lang,
        clarification=clarification,
        tools_used=tools_used,
        rounds=rounds,
        token_usage=TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_usd=cost_usd,
        ),
    )


@app.delete("/chat/session/{session_id}", tags=["Chat"])
async def clear_session(
    session_id: str,
    token_payload: dict = Depends(verify_token),
):
    """Clear a conversation session."""
    delete_session(session_id)
    return {"message": f"Session {session_id} cleared."}


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=API_HOST, port=API_PORT, reload=True)
