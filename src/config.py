"""Centralized configuration loader for the Synthetic Audience Engine (Groq Edition)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR = PROJECT_ROOT / "data"
CONCEPTS_DIR = DATA_DIR / "concepts"
RUNS_DIR = DATA_DIR / "runs"
DEFAULT_PERSONAS_CSV = DATA_DIR / "personas" / "dummy_merkury_genz_200.csv"
DEFAULT_BENCHMARK_CSV = DATA_DIR / "benchmarks" / "sample_human_benchmark.csv"
DB_PATH = RUNS_DIR / "studio.duckdb"
AUDIT_LOG_PATH = RUNS_DIR / "gateway_audit.jsonl"
FRONTEND_HTML_PATH = PROJECT_ROOT / "frontend" / "genz_audience_studio.html"


@dataclass(frozen=True)
class Settings:
    gateway_base_url: str
    gateway_api_key: str
    vision_model: str = "persona-vision"
    chat_model: str = "persona-chat"
    ssr_backend: str = "auto"
    cohort_size: int = 200
    max_concurrency: int = 2
    request_timeout_seconds: float = 45.0
    personas_csv_path: Path = DEFAULT_PERSONAS_CSV
    benchmark_csv_path: Path = DEFAULT_BENCHMARK_CSV


def get_settings(require_key: bool = True) -> Settings:
    base_url = os.getenv("LITELLM_BASE_URL", "http://127.0.0.1:4000/v1").strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"LITELLM_BASE_URL must start with http:// or https://. Got: {base_url}")

    api_key = os.getenv("LITELLM_MASTER_KEY", "").strip()
    if require_key and not api_key:
        raise ValueError(
            "Missing LITELLM_MASTER_KEY in .env. Copy .env.example to .env and set your local key."
        )

    raw_personas = os.getenv("PERSONAS_CSV_PATH", "").strip()
    raw_bench = os.getenv("BENCHMARK_CSV_PATH", "").strip()
    ssr_backend = os.getenv("SSR_BACKEND", "auto").strip().lower()
    if ssr_backend not in {"auto", "local", "lexical"}:
        ssr_backend = "auto"

    return Settings(
        gateway_base_url=base_url,
        gateway_api_key=api_key,
        vision_model=os.getenv("GATEWAY_VISION_MODEL", "persona-vision").strip(),
        chat_model=os.getenv("GATEWAY_CHAT_MODEL", "persona-chat").strip(),
        ssr_backend=ssr_backend,
        cohort_size=max(1, min(int(os.getenv("COHORT_SIZE", "200")), 500)),
        max_concurrency=max(1, min(int(os.getenv("MAX_CONCURRENCY", "2")), 20)),
        request_timeout_seconds=max(5.0, float(os.getenv("REQUEST_TIMEOUT_SECONDS", "45"))),
        personas_csv_path=Path(raw_personas) if raw_personas else DEFAULT_PERSONAS_CSV,
        benchmark_csv_path=Path(raw_bench) if raw_bench else DEFAULT_BENCHMARK_CSV,
    )
