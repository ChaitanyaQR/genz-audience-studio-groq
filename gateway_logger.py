"""Local JSONL cost tracking & observability callback for LiteLLM Proxy."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

LOG_PATH = Path(__file__).resolve().parent / "data" / "runs" / "gateway_audit.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
_LOCK = threading.Lock()


def _write_event(record: dict[str, Any]) -> None:
    try:
        with _LOCK:
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
    except Exception as exc:  # Logging must never break user requests
        print(f"[gateway_logger] failed to write event: {exc}")


class LocalAuditLogger(CustomLogger):
    """Appends one structured JSON line per gateway call (cost, cache, latency, failover)."""

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            usage = getattr(response_obj, "usage", None)
            latency_ms = None
            if start_time and end_time:
                latency_ms = round((end_time - start_time).total_seconds() * 1000, 1)

            in_tok = int(
                getattr(usage, "prompt_tokens", None)
                or getattr(usage, "input_tokens", None)
                or 0
            )
            out_tok = int(
                getattr(usage, "completion_tokens", None)
                or getattr(usage, "output_tokens", None)
                or 0
            )
            in_details = getattr(usage, "input_tokens_details", None) or getattr(
                usage, "prompt_tokens_details", None
            )
            cached_tok = int(getattr(in_details, "cached_tokens", 0) or 0)

            litellm_params = kwargs.get("litellm_params") or {}
            metadata = litellm_params.get("metadata") or {}

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "success",
                "call_type": kwargs.get("call_type"),
                "requested_model_group": metadata.get("model_group"),
                "served_model": kwargs.get("model"),
                "cache_hit": bool(kwargs.get("cache_hit", False)),
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "output_tokens": out_tok,
                "response_cost_usd": round(float(kwargs.get("response_cost") or 0.0), 6),
                "latency_ms": latency_ms,
                "run_id": metadata.get("run_id"),
            }
            _write_event(record)
        except Exception as exc:
            print(f"[gateway_logger] success callback error: {exc}")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        try:
            latency_ms = None
            if start_time and end_time:
                latency_ms = round((end_time - start_time).total_seconds() * 1000, 1)

            litellm_params = kwargs.get("litellm_params") or {}
            metadata = litellm_params.get("metadata") or {}

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "failure",
                "call_type": kwargs.get("call_type"),
                "requested_model_group": metadata.get("model_group"),
                "served_model": kwargs.get("model"),
                "error": str(kwargs.get("exception", ""))[:300],
                "latency_ms": latency_ms,
                "run_id": metadata.get("run_id"),
            }
            _write_event(record)
        except Exception as exc:
            print(f"[gateway_logger] failure callback error: {exc}")


# LiteLLM config.yaml requires a module-level INSTANCE, not the class name
proxy_handler_instance = LocalAuditLogger()
