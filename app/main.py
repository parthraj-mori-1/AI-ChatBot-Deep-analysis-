"""
chatbot/app/main.py

FastAPI application — agentic energy chatbot.

Features:
  - Multilingual: ?language=en (default) | ?language=de
  - Token usage tracking with daily/monthly limits
  - Background UPSERT — never blocks the HTTP response
"""
import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.config import API_HOST, API_PORT, CORS_ORIGINS, DAILY_TOKEN_LIMIT, MONTHLY_TOKEN_LIMIT
from app.auth import verify_token
from app.agent import run_agent
from app.session import load_history, append_turn, delete_session, ping as redis_ping
from app.translate import translate_to_english, translate_to_language, normalize_language
from app.usage import (
    ensure_table,
    check_limits,
    record_usage,
    get_usage_summary,
    TokenLimitExceeded,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_bearer = HTTPBearer()


# ---------------------------------------------------------------------------
# Lifespan — startup tasks
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    redis_ok = redis_ping()
    logger.info("Redis: %s", "OK" if redis_ok else "UNAVAILABLE (sessions disabled)")
    ensure_table()   # create chatbot_usage_counters if not exists
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Energy AI Chatbot",
    description=(
        "Agentic energy analyst chatbot powered by Amazon Bedrock + DuckDuckGo.\n\n"
        "**Language support:** `?language=en` (default) | `?language=de`\n\n"
        "**Token limits:** 1M tokens/day · 28M tokens/month (global)"
    ),
    version="2.1.0",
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
    daily_token_limit: int
    monthly_token_limit: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        redis="connected" if redis_ping() else "unavailable",
        version="2.1.0",
        supported_languages=["en", "de"],
        daily_token_limit=DAILY_TOKEN_LIMIT,
        monthly_token_limit=MONTHLY_TOKEN_LIMIT,
    )


@app.get("/usage", tags=["System"])
async def usage(token_payload: dict = Depends(verify_token)):
    """
    Current token usage summary — daily and monthly counters.
    Shows totals, limits, remaining tokens, and % used.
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
    Send a message to the energy AI analyst.

    - `?language=en` — English (default, no translation overhead)
    - `?language=de` — German (translated via AWS Translate)

    Token limits are enforced globally (not per user):
    - Daily: 1,000,000 tokens
    - Monthly: 28,000,000 tokens
    """
    user_id: str = token_payload.get("sub", "")
    original_question = req.question.strip()
    lang = normalize_language(language)

    if not original_question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # ------------------------------------------------------------------
    # Step 1: Check token limits BEFORE running the agent (~2-5ms)
    # ------------------------------------------------------------------
    try:
        await check_limits()
    except TokenLimitExceeded as exc:
        logger.warning("Token limit exceeded: %s", exc.message)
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

    english_answer  = result["answer"]
    clarification   = result["clarification"]
    tools_used      = result["tools_used"]
    rounds          = result["rounds"]
    input_tokens    = result.get("input_tokens", 0)
    output_tokens   = result.get("output_tokens", 0)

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
    # Step 6: Record token usage as background task (fire-and-forget)
    # Response is returned to user BEFORE this runs
    # ------------------------------------------------------------------
    background_tasks.add_task(record_usage, input_tokens, output_tokens)

    logger.info(
        "Chat done | user=%s lang=%s rounds=%d tokens=%d+%d=%d tools=%s",
        user_id, lang, rounds,
        input_tokens, output_tokens, input_tokens + output_tokens,
        tools_used,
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
