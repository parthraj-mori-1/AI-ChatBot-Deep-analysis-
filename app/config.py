"""
chatbot/app/config.py

All configuration loaded from environment / .env file.

load_dotenv() uses an explicit path so the .env is found correctly
regardless of which directory uvicorn is launched from.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve .env relative to this file: chatbot/app/config.py → chatbot/.env
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)  # override=False: real env vars win

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
POSTGRES_URL: str = os.environ.get(
    "POSTGRES_URL",
    "postgresql://user:password@localhost:5432/energy_ai",
)

# ---------------------------------------------------------------------------
# AWS Bedrock
# ---------------------------------------------------------------------------
AWS_REGION: str = os.environ.get("AWS_REGION", "eu-central-1")

# Claude Haiku 4.5 — EU cross-region inference profile (routes across EU regions
# for higher throughput). Falls back to in-region ID via env override if needed.
# Docs: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-4-5.html
BEDROCK_MODEL_ID: str = os.environ.get(
    "BEDROCK_MODEL_ID",
    "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
)

# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
JWT_SECRET: str = os.environ.get("JWT_SECRET", "")

# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------
REDIS_HOST: str = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT: int = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_DB: int = int(os.environ.get("REDIS_DB", "1"))
REDIS_PASSWORD: str | None = os.environ.get("REDIS_PASSWORD") or None
REDIS_SESSION_TTL: int = int(os.environ.get("REDIS_SESSION_TTL", "7200"))

# ---------------------------------------------------------------------------
# Market price API
# ---------------------------------------------------------------------------
MARKET_PRICE_API_URL: str = os.environ.get(
    "MARKET_PRICE_API_URL",
    "https://dev.bae.phiquadrat.de/api/market-prices",
)
DEFAULT_PRICE_PER_KWH: float = float(os.environ.get("DEFAULT_PRICE_PER_KWH", "0.30"))

# ---------------------------------------------------------------------------
# API server
# ---------------------------------------------------------------------------
API_HOST: str = os.environ.get("API_HOST", "0.0.0.0")
API_PORT: int = int(os.environ.get("API_PORT", "6006"))
CORS_ORIGINS: list[str] = os.environ.get("CORS_ORIGINS", "*").split(",")

# ---------------------------------------------------------------------------
# Agent settings
# ---------------------------------------------------------------------------
# Maximum tool-call rounds per request (prevents infinite loops)
AGENT_MAX_ROUNDS: int = int(os.environ.get("AGENT_MAX_ROUNDS", "6"))

# Max session turns kept in Redis
SESSION_MAX_TURNS: int = int(os.environ.get("SESSION_MAX_TURNS", "20"))

# ---------------------------------------------------------------------------
# Cost-based usage limits (global — not per user)
# Claude Haiku 4.5 pricing on Bedrock (eu-central-1):
#   Input tokens:              $1.00 / 1M
#   Cache creation tokens:     $1.25 / 1M  (costs MORE to write cache)
#   Cache read tokens:         $0.10 / 1M  (10% — the saving)
#   Output tokens:             $5.00 / 1M
# ---------------------------------------------------------------------------
DAILY_COST_LIMIT_USD: float = float(os.environ.get("DAILY_COST_LIMIT_USD", "4.00"))
MONTHLY_COST_LIMIT_USD: float = float(os.environ.get("MONTHLY_COST_LIMIT_USD", "100.00"))

# Pricing constants (USD per token)
PRICE_INPUT_PER_TOKEN: float = 1.00 / 1_000_000
PRICE_CACHE_CREATE_PER_TOKEN: float = 1.25 / 1_000_000
PRICE_CACHE_READ_PER_TOKEN: float = 0.10 / 1_000_000
PRICE_OUTPUT_PER_TOKEN: float = 5.00 / 1_000_000

# ---------------------------------------------------------------------------
# Timezone for usage period keys (daily/monthly reset)
# Use 'Europe/Berlin' for German time (CET/CEST), 'UTC' for server time
# ---------------------------------------------------------------------------
USAGE_TIMEZONE: str = os.environ.get("USAGE_TIMEZONE", "Europe/Berlin")
