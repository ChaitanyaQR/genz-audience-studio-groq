# Synthetic Audience Engine (Groq API + FastMCP + LiteLLM)

A from-scratch **US Gen Z Concept-Testing Platform** running **zero OpenAI, zero Azure, zero AWS, zero FastAPI, and zero React build steps**:

- **Data:** `data/personas/dummy_merkury_genz_200.csv` (**200 rows × 152 visible Merkury-style columns**, all Gen Z ages 18–27, 4 balanced segments × 50 rows, zero PII)
- **Frontend:** Single self-contained HTML/CSS/JS studio (`frontend/genz_audience_studio.html`)
- **Backend & MCP Server:** **FastMCP `4.2.11`** (`mcp_server.py`, port `8000`) serving `/mcp` tools, `/` HTML UI, and `/api/...` same-origin bridge routes
- **AI Gateway:** **LiteLLM Proxy `1.115.1`** (`litellm_config.yaml`, port `4000`) adding fallback, pre-call guardrails (block SSNs & API keys, redact emails), exact local caching, cost tracking & JSONL observability
- **LLM Provider:** **Groq API** (via `GROQ_API_KEY` only):
  - Vision concept evaluations: `qwen/qwen3.8-27b` (`$0.80 / $4.00` per 1M tokens, **2,048 img tokens/image**)
  - Text follow-up chat: `openai/gpt-oss-120b` (`$0.33 / $0.17 cached / $0.71` per 1M tokens)
  - Fast fallback: `openai/gpt-oss-20b` (`$0.17 / $0.09 cached / $0.36` per 1M tokens)
- **SSR Scoring:** Zero-API local `all-MiniLM-L6-v2` (if `sentence-transformers` is installed) or automatic lexical fallback (`SSR_BACKEND=auto`)

---

## Groq Free Tier Rate Limits (Effective Dec 14, 2026)

Groq's **Free Plan** allows **10 RPM / 100 RPD / 8K TPM / 200K TPD** per model (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`).
- On the **Free Plan**, filter to **~20–30 personas per run** (e.g., `30 personas × 3 concepts = 90 vision calls`), or toggle **Demo Simulation Mode** for unlimited local testing of all 200 rows.
- To run **all 200 personas × 3 concepts = 600 calls** live against Groq, upgrade to the **Developer Plan** (`1K RPM / 250K TPM`).

---

## Quick Start (Windows PowerShell — Python 3.12 Recommended)

```powershell
# 1. Create Python 3.12 env & install dependencies
conda create -n synth_audience python=3.12 -y
conda activate synth_audience
pip install -r requirements.txt

# Optional: enable true vector SSR embeddings locally (zero OpenAI key needed!)
# pip install sentence-transformers==6.3.0

# 2. Set your Groq API key (from https://console.groq.com/keys)
Copy-Item .env.example .env
# Edit .env -> paste GROQ_API_KEY=gsk_...

# 3. Verify all 200 rows x 152 columns + FastMCP offline (no API key needed)
python test_pipeline_offline.py
python test_step1_mcp.py
```

**Start Live Stack (2 Terminals):**
```powershell
# Terminal 1 — LiteLLM AI Gateway (Port 4000)
conda activate synth_audience
Get-Content .env | Where-Object { $_ -and $_ -notmatch '^\s*#' } | ForEach-Object {
    $k, $v = $_ -split '=', 2
    Set-Item -Path "env:$($k.Trim())" -Value $v.Trim()
}
litellm --config litellm_config.yaml --host 127.0.0.1 --port 4000

# Terminal 2 — FastMCP Server + Studio UI (Port 8000)
conda activate synth_audience
python mcp_server.py
```

Open **`http://127.0.0.1:8000/`** (demo users: `maya@studio.demo` / `demo123` and `rohan@studio.demo` / `demo123`).

*(Optional Terminal 3: `python step1_gateway_test.py` tests cold call, local cache, SSN block, email redaction, fallback to `gpt-oss-20b`, and JSONL cost logging.)*

---

## Notes on the Dummy CSV (`dummy_merkury_genz_200.csv`)

- **152 visible columns** matching Excel screenshots `#1–#108` and `#112–#154` (incl. duplicate `#143` TARGET & WALGREENS).
- **Rows `#109–#111`** were not visible between screenshots and are intentionally omitted rather than invented.
- Clipped Excel headers (`#60`, `#71`, `#76–#77`) use safe distinct names (`PURCHASED_PUBLISH_HOME_DECORATING_FURN`, `PROPENSITY_TO_BUY_MERCHANDISE_SPECIALTY_FOOD`, `INTEREST_IN_HOUSEHOLD_HAS_PURCHASED_PRODUCTS_1`, `_2`).
- `EDUCATION_LEVEL` (`A–F`), `PRIMARY_SPOKEN_LANGUAGE` (`A1–A5`), `GENDER` (`B`), and `AVERAGE_NET_WORTH` (`A–I` dummy 1-char bucket) use placeholder codes where the Excel value legend was clipped—update `_GENDER_MAP` / lookup maps in `src/persona_loader.py` once you check your unclipped sheet.
