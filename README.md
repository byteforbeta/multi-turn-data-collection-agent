# 📧 Email Agent — Multi Turn Data Collection Agent with LangGraph

> An intelligent multi-turn conversational email agent that automates structured data collection from customers, with built-in state tracking, response classification, and human escalation.

> Designed as a production-ready agentic workflow system with pluggable storage, configurable escalation policies, and extensible LLM backends.

**⚠️ Status: In Development** — Core agent logic and API are functional. AWS Bedrock is currently the only supported LLM provider; OpenAI/Anthropic support is planned.

---

## What It Does

Most business workflows require collecting specific information from customers over email — insurance details, loan documents, registration forms. This agent automates that loop:

1. You send the agent a customer email + a list of fields you need to collect
2. The agent classifies the response (did they answer? partially? ask questions back?)
3. It extracts whatever data was provided, persists it across turns, and replies asking for what's still missing
4. When all required fields are collected, it closes the conversation with `success`
5. If the customer asks for a human, mentions urgency, or the confidence score drops below threshold — it escalates with a full summary for human review

---

## Architecture

```
Incoming Email
      │
      ▼
┌─────────────┐
│  parse_email │  ← Understands intent, pulls conversation history
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│ classify_response │  ← affirmative / clarification / rejection /
└────────┬─────────┘    partial / mixed / unclear / human_request
         │
    ┌────┴──────────────────────┐
    │                           │
    ▼                           ▼
┌────────────┐         ┌──────────────────┐
│ extract_data│         │   draft_reply    │  ← For clarification requests
└─────┬──────┘         └────────┬─────────┘
      │                         │
      └────────────┬────────────┘
                   │
           ┌───────┴────────┐
           │                │
           ▼                ▼
    ┌─────────────┐  ┌──────────────────┐
    │   success   │  │ human_escalation  │
    └─────────────┘  └──────────────────┘
```

**Escalation triggers:** low confidence score · max turns exceeded · semantic keyword matching (e.g. "urgent medical") · explicit human request

**Storage backends:** ChromaDB (default, zero-config) · PostgreSQL (production scale)  
**Caching:** Optional Redis layer for conversation state and LLM response caching

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Framework | LangGraph |
| API | FastAPI + SlowAPI rate limiting |
| LLM | AWS Bedrock (Claude 3 Haiku) |
| Primary Storage | ChromaDB |
| Enterprise Storage | PostgreSQL (asyncpg) |
| Cache | Redis (optional) |
| Input Security | Prompt injection detection, input sanitization |

---

## Quickstart (Local — ChromaDB, no AWS needed for setup)

```bash
git clone https://github.com/byteforbeta/email-agent
cd email-agent
pip install -r requirements.txt
```

Copy the example env file:
```bash
cp .env.example .env
```

Run the API:
```bash
python main.py
# → http://localhost:8000
```

> **Note:** You need AWS credentials with Bedrock access to make actual LLM calls. Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION=us-east-1` in your `.env`. Bedrock model access must be enabled for `anthropic.claude-3-haiku-20240307-v1:0` in your AWS console.

---

## Example Usage

### Healthcare — Patient Registration

**Turn 1:** Patient provides partial information

```bash
curl -X POST http://localhost:8000/process-email \
  -H "Content-Type: application/json" \
  -d '{
    "email_content": "Hi, I have my policy number: BC-445566-2024 and effective date: Jan 1 2026. Still waiting on my group number.",
    "system_prompt": "Please provide your policy number, group number, and coverage effective date.",
    "agent_name": "HealthFirst Insurance",
    "required_attributes": [
      {"name": "policy_number", "description": "Insurance policy number", "required": true},
      {"name": "group_number", "description": "Insurance group number", "required": true},
      {"name": "effective_date", "description": "Coverage effective date", "required": true}
    ],
    "escalation_rules": {
      "min_confidence_threshold": 0.7,
      "max_turns": 8,
      "keyword_definitions": {
        "urgent_medical": "Customer mentions urgent medical needs or emergency situations"
      }
    }
  }'
```

**Response:**
```json
{
  "next_step": "failure",
  "reply": "Thank you for the information. To complete the request, we still need: group_number (Insurance group number).\n\nCould you please provide this detail?",
  "extracted_data": {
    "policy_number": "BC-445566-2024",
    "effective_date": "January 1, 2026",
    "group_number": null
  },
  "conversation_id": "healthfirst_insurance_4f3a91fb",
  "turn_number": 1
}
```

**Turn 2:** Patient provides the missing field using the `conversation_id` from Turn 1

```bash
curl -X POST http://localhost:8000/process-email \
  -H "Content-Type: application/json" \
  -d '{
    "email_content": "Just got my group number: GRP-998877. That completes everything.",
    "conversation_id": "healthfirst_insurance_4f3a91fb",
    "agent_name": "HealthFirst Insurance",
    "required_attributes": [...]
  }'
```

**Response:**
```json
{
  "next_step": "success",
  "extracted_data": {
    "policy_number": "BC-445566-2024",
    "effective_date": "January 1, 2026",
    "group_number": "GRP-998877"
  },
  "conversation_id": "healthfirst_insurance_4f3a91fb",
  "turn_number": 2
}
```

---

## Response Types

| `next_step` | Meaning |
|---|---|
| `success` | All required attributes collected, conversation closed |
| `failure` | Missing data, agent has replied asking for more |
| `human` | Escalated — summary generated for human agent review |

---

## Configuration

Key settings in `.env`:

```env
# LLM
BEDROCK_MODEL_ID=anthropic.claude-3-haiku-20240307-v1:0
BEDROCK_REGION=us-east-1
LLM_TEMPERATURE=0.1

# Storage backend: "chromadb" or "postgresql"
STORAGE_BACKEND=chromadb
CHROMA_PERSIST_DIRECTORY=./chroma_db

# PostgreSQL (only if STORAGE_BACKEND=postgresql)
POSTGRES_HOST=localhost
POSTGRES_DB=email_agent
POSTGRES_USER=postgres
POSTGRES_PASSWORD=yourpassword

# Redis cache (optional)
ENABLE_REDIS_CACHE=false
REDIS_HOST=localhost

# Security
API_KEY=your-secret-key         # Optional — leave blank to disable auth
MAX_EMAIL_LENGTH=10000
MAX_CONVERSATION_TURNS=50
```

---

## Supported Scenarios

The `demo.ipynb` notebook walks through all six scenarios end-to-end:

| # | Scenario | Description |
|---|---|---|
| 1 | Simple collection | Customer provides all data in one email → immediate `success` |
| 2 | Multi-turn | Partial data across 2+ emails, state persisted between turns |
| 3 | Escalation | Urgent keyword detected → human escalation with full summary |
| 4 | Mixed response | Customer answers questions AND asks new ones → handles both |
| 5 | Clarification | Customer asks questions first, agent answers, then collects data |
| 6 | Correction | Customer corrects info from a previous email, agent updates state |

---

## Project Structure

```
├── email_agent.py        # LangGraph agent — graph definition, nodes, routing
├── main.py               # FastAPI app — endpoints, middleware, error handling
├── config.py             # Pydantic settings with validation
├── conversation_store.py # ChromaDB conversation persistence
├── postgres_store.py     # PostgreSQL store (enterprise scale)
├── storage_factory.py    # Backend selector (ChromaDB vs PostgreSQL)
├── redis_cache.py        # Optional Redis caching layer
├── security.py           # Input sanitization, prompt injection detection
├── auth.py               # API key authentication
├── exceptions.py         # Custom exception hierarchy
└── demo.ipynb            # End-to-end demo (Healthcare + Finance agents)
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/process-email` | Process a customer email through the agent |
| `GET` | `/health` | Health check (DB + LLM connectivity) |
| `GET` | `/metrics` | Conversation count and operational status |

---

## Roadmap

- [ ] Support for OpenAI and Anthropic models (remove AWS Bedrock dependency)
- [ ] Streaming responses via SSE
- [ ] Webhook support for async email processing
- [ ] LangSmith tracing integration
- [ ] Docker Compose setup with Postgres + Redis

---

*Built with LangGraph · FastAPI · ChromaDB · AWS Bedrock*
