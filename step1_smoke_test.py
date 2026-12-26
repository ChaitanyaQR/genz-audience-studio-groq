"""Optional debug script: tests Groq API directly (BYPASSES LiteLLM gateway)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


def main() -> None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or "REPLACE_WITH" in api_key:
        raise SystemExit("Set your GROQ_API_KEY in .env first (from https://console.groq.com/keys).")

    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)

    profile = {
        "persona_label": "Persona 1",
        "individual_attributes": {"age": 22, "gender": "Female", "online_buyer_passion_0_9": 8},
        "household_context": {"home_ownership_status": "Renter (Household)", "wealth_ranking_index_0_19": 9},
    }

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0.7,
        max_tokens=160,
        extra_body={"reasoning_effort": "low"},
        messages=[
            {"role": "system", "content": "Simulate Persona 1 (US Gen Z). Reply in 2 sentences."},
            {"role": "user", "content": f"PROFILE: {json.dumps(profile)}\nQ: Would you buy a $28 recycled-cotton tee?"},
        ],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print("=== Persona 1 (Groq openai/gpt-oss-120b) ===")
    print(resp.choices[0].message.content)
    print(f"Latency: {elapsed_ms:.0f} ms")


if __name__ == "__main__":
    main()
