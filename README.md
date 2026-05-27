# Energy AI Chatbot — Agentic Architecture

A modern, GPT-style energy analyst chatbot built on **Amazon Bedrock (Nova Lite)** with native tool-calling.

## Architecture

```
User question
     ↓
  Bedrock Agent Loop (Nova Lite)
     ↓ decides which tools to call
  ┌─────────────────────────────────────────────────────┐
  │  query_energy_db     — SQL against PostgreSQL        │
  │  get_market_price    — Live day-ahead EUR/MWh        │
  │  search_energy_news  — DuckDuckGo news (no API key)  │
  │  get_forecast        — Consumption forecast data     │
  │  ask_clarification   — Natural slot-filling          │
  └─────────────────────────────────────────────────────┘
     ↓
  LLM synthesizes all results → rich analyst-grade answer
  (markdown, tables, bullet points for complex questions)
```

## Key improvements over v1

| Feature | v1 (simple) | v2 (agentic) |
|---|---|---|
| Missing location/period | Guesses or fails | Asks naturally: "For which location?" |
| "Why is Bulgaria levy up?" | Refuses (out of scope) | Searches live news + explains |
| Hedging analysis | 1-3 sentence limit | Full structured analyst report |
| Multi-source answers | Single SQL only | DB + market price + news combined |
| Response format | Plain text only | Markdown for complex, plain for simple |

## Setup

```bash
cd chatbot
pip install -r requirements.txt
cp .env.example .env   # fill in values
uvicorn app.main:app --reload --port 6006
```

## Environment variables

See `.env.example` — shares most config with `energy_ai`.

## API

```
POST /chat
Authorization: Bearer <jwt>

{
  "question": "Why is my Bulgaria energy levy increasing?",
  "session_id": "optional-uuid"
}
```
