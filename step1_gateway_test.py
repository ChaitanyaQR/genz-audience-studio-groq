"""Tests all 5 LiteLLM AI Gateway features against Groq via http://127.0.0.1:4000/v1."""

from __future__ import annotations

import json

from openai import OpenAI

from src.config import AUDIT_LOG_PATH, get_settings


def main() -> None:
    s = get_settings(require_key=True)
    client = OpenAI(base_url=s.gateway_base_url, api_key=s.gateway_api_key)

    prompt = (
        "You are Persona 1 (age 22, online shopper). "
        "In 1 sentence, react to a $28 recycled-cotton graphic tee."
    )

    print("1) Cold call (routes to Groq openai/gpt-oss-120b)...")
    r1 = client.chat.completions.create(
        model="persona-chat",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        extra_body={"reasoning_effort": "low"},
    )
    print("   ->", r1.choices[0].message.content)

    print("\n2) Exact repeat call (should hit local cache)...")
    r2 = client.chat.completions.with_raw_response.create(
        model="persona-chat",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        extra_body={"reasoning_effort": "low"},
    )
    print("   cache header:", r2.headers.get("x-litellm-cache-key") or "(check audit log cache_hit)")

    print("\n3) Guardrail BLOCK test (SSN pattern)...")
    try:
        client.chat.completions.create(
            model="persona-chat",
            messages=[{"role": "user", "content": "My SSN is 123-45-6789. Rate this tee."}],
            max_tokens=40,
        )
        print("   FAIL: SSN request was NOT blocked!")
    except Exception as exc:
        print("   PASS (blocked):", str(exc)[:160])

    print("\n4) Guardrail REDACT test (email replaced before Groq)...")
    r4 = client.chat.completions.create(
        model="persona-chat",
        messages=[{"role": "user", "content": "Repeat back the exact email address shown here: test.user@example.com"}],
        max_tokens=60,
        extra_body={"reasoning_effort": "low"},
    )
    print("   -> (should NOT contain raw email):", r4.choices[0].message.content)

    print("\n5) Automatic FALLBACK test (broken primary -> openai/gpt-oss-20b)...")
    r5 = client.chat.completions.create(
        model="persona-fallback-test",
        messages=[{"role": "user", "content": "Say 'fallback works' in 2 words."}],
        max_tokens=40,
        extra_body={"reasoning_effort": "low"},
    )
    print("   ->", r5.choices[0].message.content)

    print("\n6) Recent gateway_audit.jsonl cost & observability log:")
    if AUDIT_LOG_PATH.exists():
        lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()[-6:]
        total_cost = 0.0
        for line in lines:
            row = json.loads(line)
            total_cost += float(row.get("response_cost_usd", 0.0))
            print("  ", row)
        print(f"   Total tracked cost (shown rows): ${total_cost:.6f}")
    else:
        print("   (Audit log not created yet — confirm gateway_logger callback ran.)")


if __name__ == "__main__":
    main()
