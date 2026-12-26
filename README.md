## Screenshots & End-to-End Walkthrough

### 1. Sign-In & Initial Dashboard
| Sign-In & Live Gateway Status | Initial User Dashboard |
| :---: | :---: |
| ![Login](docs/screenshots/login.png) | ![User Dashboard](docs/screenshots/user-dashboard.png) |

### 2. Create Concept Test & Configure Questions
| Create Concept Test (Step 1) | Create Concept Test (Step 2) |
| :---: | :---: |
| ![Create Concept Test 1](docs/screenshots/create%20concept%20test%201.png) | ![Create Concept Test 2](docs/screenshots/create%20concept%20test%202.png) |

<p align="center">
  <img src="docs/screenshots/add%20questions.png" alt="Add Evaluation Questions" width="75%" />
  <br />
  <em>Adding structured evaluation questions for the synthetic cohort</em>
</p>

### 3. Concept Results & Side-by-Side Comparison
| Concept 1 Result | Concept 2 Results |
| :---: | :---: |
| ![Concept 1 Result](docs/screenshots/Concept%201%20Result.png) | ![Concept 2 Results](docs/screenshots/Concept%202%20Results.png) |

| Concept Comparison (View 1) | Concept Comparison (View 2) |
| :---: | :---: |
| ![Concept Comparison 1](docs/screenshots/Result%20-%20Concept%20Comparision%201.png) | ![Concept Comparison 2](docs/screenshots/Result%20-%20Concept%20Comparision%202.png) |

### 4. Persona-Wise Responses & Live Follow-Up Chat
| Persona-Wise Responses | Live Chat With a Persona |
| :---: | :---: |
| ![Persona Wise Responses](docs/screenshots/Persona%20wise%20responces.png) | ![Live Chat to Persona](docs/screenshots/live%20chat%20to%20persona.png) |

### 5. Review, Approve & Updated Dashboard
| Review & Approve | Updated Dashboard |
| :---: | :---: |
| ![Add Review and Approve](docs/screenshots/add%20review%20and%20approve.png) | ![Updated Dashboard](docs/screenshots/Updated%20Dashboard.png) |


## Tech Stack & Libraries

| Layer | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **MCP & API Server** | `FastMCP` (Python, Streamable HTTP) | Exposes `/mcp` protocol endpoint, `/health` diagnostics, and hosts the interactive Studio UI |
| **AI Gateway** | Custom pure-Python (`local_gateway.py`) | OpenAI/LiteLLM-compatible local proxy handling PII redaction, exact-match caching, fallback routing, and JSONL audit logging |
| **LLM Inference** | **Groq API** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) | Fast, low-latency generation for concept evaluations, SSR scoring, and live multi-turn persona chat |
| **State & Storage** | **DuckDB** (`studio.duckdb`) | Embedded analytical database storing demo users, concept tests, cohort runs, and review approvals |
| **Scoring & Validation** | `src/ssr_scorer.py`, `src/validation_engine.py` | Structured Synthetic Response (SSR) 1–5 rating and output validation |
| **Frontend UI** | HTML5 / CSS3 / Vanilla JS | Lightweight browser studio (`frontend/genz_audience_studio.html`) with live gateway & cost status badges |

---

## Approach & Key Engineering Decisions

1. **Decoupled Gateway Pattern (`local_gateway.py` on port `4000`)**
   Instead of calling Groq directly from application code, every prompt passes through a local OpenAI-compatible gateway. This gives a single control plane for:
   - **Pre-call guardrails:** Blocking sensitive patterns (e.g., SSNs) and redacting PII (e.g., emails) *before* data leaves the machine.
   - **Exact-match caching:** Repeated prompts return in **~0.5 ms** at **$0.00** cost (verified via cache counters in the UI header).
   - **Automatic model fallback:** Seamlessly routes to a secondary model (`openai/gpt-oss-20b`) on `404`/`429` or provider errors.
   - **Cost & latency observability:** Every call logs tokens, cache hit status, latency, and estimated USD cost to `data/runs/gateway_audit.jsonl`.

2. **Context-Locked Multi-Turn Persona Chat**
   Each synthetic persona maintains its evaluation context (e.g., *Red Color Shoe*) so follow-up questions like *"if we reduce price to INR 2500, how likely are you to buy?"* stay grounded in that persona's profile and prior SSR rating rather than resetting to zero.

3. **Free-Tier Rate-Limit Resilience**
   Configured `MAX_CONCURRENCY=1` and request pacing inside `src/persona_runner.py` to avoid Groq `429` rate-limit errors during multi-persona cohort runs.

4. **Embedded Storage Over Heavy Infrastructure**
   Used **DuckDB** locally so the entire studio runs with zero external database setup—just two terminal commands (`local_gateway.py` and `mcp_server.py`).

---

## Architecture

```text
┌──────────────────────────────────────────────┐
│  GenZ Audience Studio UI                     │  HTML/CSS/JS
│  [http://127.0.0.1:8000/](http://127.0.0.1:8000/)                      │  • Cohort filtering & concept upload
└──────────────────────┬───────────────────────┘  • Live cost & cache badges
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  FastMCP Server (mcp_server.py :8000)        │
│  • /mcp    (Streamable HTTP MCP endpoint)    │
│  • /health (Gateway & DB diagnostics)        │
│  • src/persona_runner.py (pacing & batches)  │
│  • src/ssr_scorer.py & validation_engine.py  │
└──────────┬───────────────────────┬───────────┘
           │                       │
           ▼                       ▼
┌──────────────────────┐ ┌─────────────────────────────────────────┐
│  DuckDB              │ │  Local AI Gateway (local_gateway.py)    │
│  data/runs/          │ │  [http://127.0.0.1:4000](http://127.0.0.1:4000)                  │
│  studio.duckdb       │ │  • Pre-call PII block / redaction       │
│  (users, tests,      │ │  • Exact-match local cache (~0.5 ms)    │
│   runs, approvals)   │ │  • Automatic fallback chain             │
└──────────────────────┘ │  • JSONL cost/latency audit log         │
                         └────────────────────┬────────────────────┘
                                              │
                                              ▼
                                 ┌─────────────────────────┐
                                 │        Groq API         │
                                 │  openai/gpt-oss-120b    │
                                 │  openai/gpt-oss-20b     │
                                 └─────────────────────────┘

