"""Zero-Rust pure-Python AI Gateway (drop-in replacement for LiteLLM on port 4000).

Implements all 5 gateway features with zero compiled Rust extensions:
  1) Pre-call guardrails (block SSNs & sk-/gsk_ API keys; redact emails)
  2) Exact-match in-memory TTL cache (returns x-litellm-cache-key header)
  3) Automatic fallback routing chain (e.g., persona-fallback-test -> openai/gpt-oss-20b)
  4) Groq cost tracking (USD per call)
  5) JSONL observability log (data/runs/gateway_audit.jsonl)

Run:
  python local_gateway.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
AUDIT_LOG = ROOT / "data" / "runs" / "gateway_audit.jsonl"
AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
_LOG_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()

MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
CACHE_TTL_SECONDS = 600
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

# Model alias -> ordered fallback chain (matches litellm_config.yaml)
MODEL_CHAINS: dict[str, list[str]] = {
    "persona-vision": ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
    "persona-chat": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
    "persona-chat-fallback": ["openai/gpt-oss-20b"],
    "persona-fallback-test": ["nonexistent-model-test", "openai/gpt-oss-20b"],
}

_TEXT_ONLY_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}

# Groq rates (USD per 1M tokens) matching src/gateway_client.py
_RATES: dict[str, tuple[float, float, float]] = {
    "qwen/qwen3.8-27b": (0.80 / 1e6, 0.80 / 1e6, 4.00 / 1e6),
    "openai/gpt-oss-120b": (0.33 / 1e6, 0.17 / 1e6, 0.71 / 1e6),
    "openai/gpt-oss-20b": (0.17 / 1e6, 0.09 / 1e6, 0.36 / 1e6),
}

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_KEY_RE_1 = re.compile(r"\b(?:sk|gsk)_[A-Za-z0-9_-]{16,128}\b")
_KEY_RE_2 = re.compile(r"\bsk-[A-Za-z0-9_-]{16,128}\b")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,24}")


def _write_audit(record: dict[str, Any]) -> None:
    try:
        with _LOG_LOCK:
            with AUDIT_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
    except Exception as exc:
        print(f"[local_gateway] audit log error: {exc}")


def _estimate_cost(model: str, in_tok: int, cached_tok: int, out_tok: int) -> float:
    p_in, p_cache, p_out = _RATES.get(model, (0.33 / 1e6, 0.17 / 1e6, 0.71 / 1e6))
    uncached = max(0, in_tok - cached_tok)
    return round(uncached * p_in + cached_tok * p_cache + out_tok * p_out, 6)


def _apply_guardrails(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    cleaned_msgs: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            if _SSN_RE.search(content):
                return [], "Blocked: SSN pattern detected in prompt."
            if _KEY_RE_1.search(content) or _KEY_RE_2.search(content):
                return [], "Blocked: API key pattern detected in prompt."
            cleaned_msgs.append({**msg, "content": _EMAIL_RE.sub("[EMAIL REDACTED]", content)})
        elif isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text", ""))
                    if _SSN_RE.search(txt):
                        return [], "Blocked: SSN pattern detected in prompt."
                    if _KEY_RE_1.search(txt) or _KEY_RE_2.search(txt):
                        return [], "Blocked: API key pattern detected in prompt."
                    new_parts.append({**part, "text": _EMAIL_RE.sub("[EMAIL REDACTED]", txt)})
                else:
                    new_parts.append(part)
            cleaned_msgs.append({**msg, "content": new_parts})
        else:
            cleaned_msgs.append(msg)
    return cleaned_msgs, None


def _strip_images_for_text_model(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    text_parts.append("[Concept image omitted during text-only model fallback.]")
            out.append({**msg, "content": "\n".join(text_parts)})
        else:
            out.append(msg)
    return out


def _cache_key(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _get_cached(key: str) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if not entry:
            return None
        expires_at, data = entry
        if time.time() > expires_at:
            _CACHE.pop(key, None)
            return None
        return data


def _set_cached(key: str, data: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (time.time() + CACHE_TTL_SECONDS, data)


async def health_liveliness(request: Request) -> JSONResponse:
    return JSONResponse({"status": "alive", "gateway": "local_gateway_py"})


async def chat_completions(request: Request) -> JSONResponse:
    if MASTER_KEY:
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {MASTER_KEY}":
            return JSONResponse(
                {"error": {"message": "Invalid gateway API key.", "type": "auth_error"}},
                status_code=401,
            )

    if not GROQ_API_KEY or "REPLACE_WITH" in GROQ_API_KEY:
        return JSONResponse(
            {"error": {"message": "Set a valid GROQ_API_KEY in .env first.", "type": "config_error"}},
            status_code=500,
        )

    body = await request.json()
    requested_group = str(body.get("model", "persona-chat"))
    metadata = body.get("metadata") or {}
    run_id = metadata.get("run_id")

    raw_messages = body.get("messages") or []
    messages, block_reason = _apply_guardrails(raw_messages)
    if block_reason:
        _write_audit({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "failure",
            "call_type": "acompletion",
            "requested_model_group": requested_group,
            "served_model": None,
            "error": block_reason,
            "latency_ms": 0.0,
            "run_id": run_id,
        })
        return JSONResponse(
            {"error": {"message": block_reason, "type": "guardrail_violation"}},
            status_code=400,
        )

    base_payload: dict[str, Any] = {"messages": messages}
    for field in ("temperature", "max_tokens", "top_p", "response_format", "reasoning_effort", "stop"):
        if field in body and body[field] is not None:
            base_payload[field] = body[field]

    key = _cache_key({"model_group": requested_group, **base_payload})
    cached_resp = _get_cached(key)
    if cached_resp is not None:
        _write_audit({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "success",
            "call_type": "acompletion",
            "requested_model_group": requested_group,
            "served_model": cached_resp.get("model"),
            "cache_hit": True,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "response_cost_usd": 0.0,
            "latency_ms": 0.5,
            "run_id": run_id,
        })
        return JSONResponse(cached_resp, headers={"x-litellm-cache-key": key})

    chain = MODEL_CHAINS.get(requested_group, [requested_group])
    last_error = "No models configured."
    last_status = 502

    async with httpx.AsyncClient(timeout=45.0) as client:
        for target_model in chain:
            payload = {**base_payload, "model": target_model}
            if target_model in _TEXT_ONLY_MODELS:
                payload["messages"] = _strip_images_for_text_model(messages)

            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    GROQ_API_URL,
                    headers={
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except Exception as exc:
                lat_ms = round((time.perf_counter() - t0) * 1000, 1)
                last_error = str(exc)[:300]
                _write_audit({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "failure",
                    "call_type": "acompletion",
                    "requested_model_group": requested_group,
                    "served_model": target_model,
                    "error": last_error,
                    "latency_ms": lat_ms,
                    "run_id": run_id,
                })
                continue

            lat_ms = round((time.perf_counter() - t0) * 1000, 1)
            if resp.status_code >= 400:
                last_status = resp.status_code
                last_error = resp.text[:300]
                _write_audit({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": "failure",
                    "call_type": "acompletion",
                    "requested_model_group": requested_group,
                    "served_model": target_model,
                    "error": f"HTTP {resp.status_code}: {last_error}",
                    "latency_ms": lat_ms,
                    "run_id": run_id,
                })
                continue

            data = resp.json()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
            cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            cost_usd = _estimate_cost(target_model, in_tok, cached_tok, out_tok)

            _set_cached(key, data)
            _write_audit({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "success",
                "call_type": "acompletion",
                "requested_model_group": requested_group,
                "served_model": target_model,
                "cache_hit": False,
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "output_tokens": out_tok,
                "response_cost_usd": cost_usd,
                "latency_ms": lat_ms,
                "run_id": run_id,
            })
            return JSONResponse(data, headers={"x-local-gateway": "python"})

    return JSONResponse(
        {
            "error": {
                "message": f"All fallback targets failed. Last error: {last_error}",
                "type": "gateway_error",
            }
        },
        status_code=last_status,
    )


app = Starlette(
    routes=[
        Route("/health/liveliness", health_liveliness, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
    ]
)

if __name__ == "__main__":
    print("Pure-Python local gateway running on http://127.0.0.1:4000 (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=4000)
