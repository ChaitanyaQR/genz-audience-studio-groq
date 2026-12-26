"""Shared OpenAI-compatible SDK clients routed through LiteLLM AI Gateway -> Groq."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI, OpenAI

from src.config import Settings, get_settings

# Groq published rates verified December 2026 (USD per 1M tokens)
# Used ONLY as a local fallback estimator when the gateway omits response_cost.
_GROQ_RATES: dict[str, tuple[float, float, float]] = {
    # alias / model substring -> (input, cached_input, output)
    "persona-vision": (0.80 / 1e6, 0.80 / 1e6, 4.00 / 1e6),        # qwen/qwen3.8-27b (no cache discount)
    "qwen3.8": (0.80 / 1e6, 0.80 / 1e6, 4.00 / 1e6),
    "persona-chat-fallback": (0.17 / 1e6, 0.09 / 1e6, 0.36 / 1e6), # openai/gpt-oss-20b
    "gpt-oss-20b": (0.17 / 1e6, 0.09 / 1e6, 0.36 / 1e6),
    "persona-chat": (0.33 / 1e6, 0.17 / 1e6, 0.71 / 1e6),          # openai/gpt-oss-120b
    "gpt-oss-120b": (0.33 / 1e6, 0.17 / 1e6, 0.71 / 1e6),
}


def get_sync_client(settings: Settings | None = None) -> OpenAI:
    s = settings or get_settings(require_key=True)
    return OpenAI(
        base_url=s.gateway_base_url,
        api_key=s.gateway_api_key,
        timeout=s.request_timeout_seconds,
        max_retries=1,
    )


def get_async_client(settings: Settings | None = None) -> AsyncOpenAI:
    s = settings or get_settings(require_key=True)
    return AsyncOpenAI(
        base_url=s.gateway_base_url,
        api_key=s.gateway_api_key,
        timeout=s.request_timeout_seconds,
        max_retries=1,
    )


def encode_image_data_uri(image_path: str | Path) -> str:
    """Convert a local concept image file into a Base64 data URI (<=20MB for Groq vision)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Concept image not found: {path}")
    raw = path.read_bytes()
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError(f"Concept image exceeds Groq 20MB limit: {path.name}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        suffix = path.suffix.lower()
        mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".svg": "image/svg+xml",
            ".gif": "image/gif",
        }.get(suffix, "image/png")
    encoded = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def extract_usage_tokens(response: Any) -> tuple[int, int, int]:
    """Return (input_tokens, cached_tokens, output_tokens) from Chat Completions usage."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0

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
    details = getattr(usage, "prompt_tokens_details", None) or getattr(
        usage, "input_tokens_details", None
    )
    cached_tok = int(getattr(details, "cached_tokens", 0) or 0)
    return in_tok, cached_tok, out_tok


def estimate_chat_cost_usd(
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    model_name: str = "persona-chat",
) -> float:
    low = model_name.lower()
    rates = _GROQ_RATES.get("persona-chat")
    for key, val in _GROQ_RATES.items():
        if key in low:
            rates = val
            break
    p_in, p_cache, p_out = rates  # type: ignore[misc]
    uncached = max(0, input_tokens - cached_tokens)
    return round(uncached * p_in + cached_tokens * p_cache + output_tokens * p_out, 6)
