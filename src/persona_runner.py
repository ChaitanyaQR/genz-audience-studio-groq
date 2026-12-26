"""Isolated async persona evaluator & follow-up chat via LiteLLM Gateway -> Groq API.

Groq-specific engineering decisions (December 2026):
1. Uses `chat.completions.create` (Groq's beta Responses API lacks `store` / `prompt_cache_key`).
2. Concept evaluation (image + text) uses `persona-vision` (`groq/qwen/qwen3.8-27b`, 2,048 img tok/image,
   no `detail` low/high parameter, always `role="system"` — Qwen3.8 rejects `developer` role).
3. Multi-turn follow-up chat uses `persona-chat` (`groq/openai/gpt-oss-120b`, supports prompt caching
   when the static [Persona Profile + Concept + Original Answers] prefix stays FIRST).
4. Built-in exponential backoff + `Retry-After` handling for Groq free-tier 429 limits.
5. Free-text responses generated FIRST — local SSR handles numeric scoring separately ($0 API cost).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any

from src.config import Settings, get_settings
from src.gateway_client import (
    encode_image_data_uri,
    estimate_chat_cost_usd,
    extract_usage_tokens,
    get_async_client,
)
from src.schemas import ConceptInput, PersonaProfile, PersonaQuestionAnswer, QuestionInput
from src.ssr_scorer import (
    SSRScorer,
    offline_lexical_rating,
    offline_lexical_sentiment,
)


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL)
    if match:
        return match.group(1)
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return txt[start : end + 1]
    return txt


def _parse_answers_json(raw_text: str, questions: list[QuestionInput]) -> dict[str, str]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            answers = parsed.get("answers", parsed)
            if isinstance(answers, dict):
                return {
                    q.question_id: str(answers.get(q.question_id, raw_text)).strip()
                    for q in questions
                }
    except Exception:
        pass
    return {q.question_id: raw_text.strip() for q in questions}


def _build_demo_reaction(persona: PersonaProfile, concept: ConceptInput, q: QuestionInput) -> str:
    ind = persona.individual_attributes
    hh = persona.household_context
    qual = int(ind.get("product_quality_score_1_7", 4))
    soc = int(ind.get("social_awareness_score_1_7", 4))
    onl = int(ind.get("online_buyer_passion_0_9", 5))
    wealth = int(hh.get("wealth_ranking_index_0_19", 10))
    tiers = ", ".join(hh.get("top_retailer_tiers", [])[:2]) or "general retail"
    desc = f"{concept.name} {concept.description}".lower()

    reasons: list[str] = []
    if any(w in desc for w in ("eco", "recycl", "organic", "sustain", "clean")):
        if soc >= 5:
            reasons.append("The sustainability angle genuinely fits what I care about and feels authentic.")
        else:
            reasons.append("Eco claims feel nice, though I care more about everyday price and durability.")

    if any(w in desc for w in ("luxury", "premium", "artisan", "collector", "$95", "$99", "$120", "limited edition")):
        if wealth >= 13 and qual >= 5:
            reasons.append("I appreciate the quality positioning and my household shops higher-tier stores.")
        else:
            reasons.append("It sounds overpriced for my budget—I usually skip luxury drops and compare value retailers.")

    if any(w in desc for w in ("bundle", "value", "deal", "under $", "affordable", "$15", "$20", "$24", "$2.49")):
        if wealth <= 12:
            reasons.append("The price-to-value framing feels fair, practical, and worth trying.")
        else:
            reasons.append("Affordable is convenient, though I am skeptical whether cheaper pricing hurts quality.")

    if any(w in desc for w in ("app", "online", "drop", "digital", "smart", "subscribe")):
        if onl >= 7:
            reasons.append("Ordering online feels easy and matches how I normally discover brands.")
        else:
            reasons.append("I am hesitant about online-only offers—I prefer inspecting products in person.")

    if not reasons:
        if qual >= 6:
            reasons.append(f"'{concept.name}' looks clean and solid, and I would check reviews and build quality first.")
        elif onl <= 3:
            reasons.append(f"I am skeptical about '{concept.name}' unless I can inspect it at {tiers}.")
        else:
            reasons.append(f"'{concept.name}' feels decent, though I would compare alternatives before deciding.")

    opener = (
        f"As a {ind.get('age')}-year-old in the {persona.segment_tag.replace('_', ' ')} segment "
        f"(household shopping profile: {tiers}): "
    )
    if q.question_type == "rating_scale":
        return opener + " ".join(reasons)
    return opener + " ".join(reasons) + " Overall, I would want clear proof of value before switching."


async def _call_with_429_backoff(coro_factory, max_attempts: int = 4):
    """Retry HTTP 429 rate-limit responses gently using exponential backoff."""
    delay = 3.0
    for attempt in range(1, max_attempts + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            msg = str(exc).lower()
            is_429 = "429" in msg or "rate_limit" in msg or "rate limit" in msg or "too many requests" in msg
            if not is_429 or attempt == max_attempts:
                raise
            # Try reading Retry-After header from SDK exception if attached
            resp_obj = getattr(exc, "response", None)
            retry_after = None
            if resp_obj is not None and hasattr(resp_obj, "headers"):
                ra = resp_obj.headers.get("retry-after")
                try:
                    retry_after = float(ra) if ra else None
                except Exception:
                    retry_after = None
            sleep_s = min(30.0, max(1.0, retry_after if retry_after is not None else delay))
            await asyncio.sleep(sleep_s)
            delay = min(30.0, delay * 2.0)


async def _call_gateway_concept_eval(
    client: Any,
    settings: Settings,
    run_id: str,
    concept: ConceptInput,
    questions: list[QuestionInput],
    persona: PersonaProfile,
    image_data_uri: str,
) -> tuple[str, int, int, int, float, str]:
    """Call LiteLLM -> Groq Qwen3.8 27B (vision + JSON object mode)."""
    q_lines = "\n".join(
        f"- {q.question_id} ({q.question_type}): {q.text}"
        for q in questions
    )
    shared_instructions = (
        "You are simulating ONE anonymous US Gen Z consumer grounded strictly in the JSON profile "
        "in the final user message. Respect the grain boundary: 'individual_attributes' describe "
        "you personally; 'household_context' describes your household (do not assume you personally "
        "own the house or hold household wealth); 'neighborhood_context' describes your Zip+4 area.\n"
        "Respond ONLY as a valid JSON object matching this shape:\n"
        '{"answers": {"<question_id>": "<2-4 sentences natural first-person reaction — NO numeric rating>"}}\n'
        "Express genuine appeal, hesitation, price/value sensitivity, or irrelevance in natural prose. "
        "Do NOT invent personal names or unstated demographics."
    )
    concept_block = (
        f"CONCEPT ID: {concept.concept_id}\n"
        f"CONCEPT NAME: {concept.name}\n"
        f"DESCRIPTION: {concept.description}\n\n"
        f"QUESTIONS TO ANSWER:\n{q_lines}"
    )

    t0 = time.perf_counter()

    async def _do_call():
        return await client.chat.completions.create(
            model=settings.vision_model,
            temperature=0.7,
            max_tokens=min(1200, 320 * max(1, len(questions))),
            response_format={"type": "json_object"},
            extra_body={
                "reasoning_effort": "low",
                "metadata": {"run_id": run_id, "concept_id": concept.concept_id},
            },
            messages=[
                # Always use "system" (Qwen3.8 on Groq rejects "developer" role with HTTP 400)
                {"role": "system", "content": shared_instructions},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": concept_block},
                        {"type": "image_url", "image_url": {"url": image_data_uri}},
                    ],
                },
                {
                    "role": "user",
                    "content": (
                        f"YOUR PERSONA PROFILE ({persona.display_label}):\n"
                        f"{json.dumps(persona.to_prompt_payload())}"
                    ),
                },
            ],
        )

    resp = await _call_with_429_backoff(_do_call)
    latency_ms = (time.perf_counter() - t0) * 1000
    in_tok, cached_tok, out_tok = extract_usage_tokens(resp)
    content = resp.choices[0].message.content or "{}"
    return content, in_tok, cached_tok, out_tok, latency_ms, settings.vision_model


async def run_concept_test_batch(
    test_id: str,
    concepts: list[ConceptInput],
    questions: list[QuestionInput],
    personas: list[PersonaProfile],
    demo_mode: bool = False,
    settings: Settings | None = None,
) -> tuple[str, list[PersonaQuestionAnswer], dict[str, Any]]:
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    all_answers: list[PersonaQuestionAnswer] = []
    total_in = total_cached = total_out = 0
    total_chat_cost = total_emb_cost = 0.0
    total_latency_ms = 0.0

    if demo_mode:
        for concept in concepts:
            for p in personas:
                for q in questions:
                    txt = _build_demo_reaction(p, concept, q)
                    rating = pmf = None
                    sent = sent_scores = None
                    if q.question_type == "rating_scale":
                        rating, pmf = offline_lexical_rating(txt, q.scale_min or 1, q.scale_max or 5)
                    else:
                        sent, sent_scores = offline_lexical_sentiment(txt)
                    all_answers.append(
                        PersonaQuestionAnswer(
                            run_id=run_id,
                            test_id=test_id,
                            persona_id=p.persona_id,
                            concept_id=concept.concept_id,
                            question_id=q.question_id,
                            response_text=txt,
                            ssr_expected_rating=rating,
                            ssr_pmf=pmf,
                            sentiment=sent,
                            sentiment_scores=sent_scores,
                            model_deployment="demo-simulation",
                        )
                    )
        meta = {
            "run_id": run_id,
            "mode": "demo_simulation",
            "ssr_backend": "lexical",
            "total_calls": len(concepts) * len(personas),
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "chat_cost_usd": 0.0,
            "embedding_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "avg_latency_ms": 0.0,
        }
        return run_id, all_answers, meta

    s = settings or get_settings(require_key=True)
    client = get_async_client(s)
    sem = asyncio.Semaphore(s.max_concurrency)
    scorer = SSRScorer(backend=s.ssr_backend)

    # async def _eval_one(concept: ConceptInput, persona: PersonaProfile, img_uri: str):
    #     async with sem:
    #         raw, i_tok, c_tok, o_tok, lat_ms, used_model = await _call_gateway_concept_eval(
    #             client, s, run_id, concept, questions, persona, img_uri
    #         )
    #         parsed = _parse_answers_json(raw, questions)
    #         return concept, persona, parsed, i_tok, c_tok, o_tok, lat_ms, used_model

    async def _eval_one(concept: ConceptInput, persona: PersonaProfile, img_uri: str):
        async with sem:
            await asyncio.sleep(6.5)  # stay under Groq free-tier 10 RPM
            raw, i_tok, c_tok, o_tok, lat_ms, used_model = await _call_gateway_concept_eval(
                client, s, run_id, concept, questions, persona, img_uri
            )
            parsed = _parse_answers_json(raw, questions)
            return concept, persona, parsed, i_tok, c_tok, o_tok, lat_ms, used_model

    for concept in concepts:
        img_uri = encode_image_data_uri(concept.image_path)
        tasks = [_eval_one(concept, p, img_uri) for p in personas]
        results = await asyncio.gather(*tasks)

        per_q_texts: dict[str, list[tuple[int, str, float, int, int, int, str]]] = {
            q.question_id: [] for q in questions
        }
        for _concept, persona, parsed, i_tok, c_tok, o_tok, lat_ms, used_model in results:
            total_in += i_tok
            total_cached += c_tok
            total_out += o_tok
            total_latency_ms += lat_ms
            call_cost = estimate_chat_cost_usd(i_tok, c_tok, o_tok, model_name=used_model)
            total_chat_cost += call_cost
            per_q_share = call_cost / max(1, len(questions))
            for q in questions:
                per_q_texts[q.question_id].append(
                    (persona.persona_id, parsed[q.question_id], per_q_share, i_tok, c_tok, o_tok, used_model)
                )

        for q in questions:
            rows = per_q_texts[q.question_id]
            texts = [r[1] for r in rows]
            if q.question_type == "rating_scale":
                scored, emb_cost = scorer.score_rating_batch(
                    texts, scale_min=q.scale_min or 1, scale_max=q.scale_max or 5
                )
                total_emb_cost += emb_cost
                for row_data, (rating, pmf) in zip(rows, scored):
                    pid, txt, cost_share, i_tok, c_tok, o_tok, used_model = row_data
                    all_answers.append(
                        PersonaQuestionAnswer(
                            run_id=run_id,
                            test_id=test_id,
                            persona_id=pid,
                            concept_id=concept.concept_id,
                            question_id=q.question_id,
                            response_text=txt,
                            ssr_expected_rating=rating,
                            ssr_pmf=pmf,
                            model_deployment=used_model,
                            input_tokens=i_tok,
                            cached_tokens=c_tok,
                            output_tokens=o_tok,
                            cost_usd=round(cost_share, 6),
                        )
                    )
            else:
                scored_s, emb_cost = scorer.score_sentiment_batch(texts)
                total_emb_cost += emb_cost
                for row_data, (sent_label, sent_scores) in zip(rows, scored_s):
                    pid, txt, cost_share, i_tok, c_tok, o_tok, used_model = row_data
                    all_answers.append(
                        PersonaQuestionAnswer(
                            run_id=run_id,
                            test_id=test_id,
                            persona_id=pid,
                            concept_id=concept.concept_id,
                            question_id=q.question_id,
                            response_text=txt,
                            sentiment=sent_label,
                            sentiment_scores=sent_scores,
                            model_deployment=used_model,
                            input_tokens=i_tok,
                            cached_tokens=c_tok,
                            output_tokens=o_tok,
                            cost_usd=round(cost_share, 6),
                        )
                    )

    total_calls = max(1, len(concepts) * len(personas))
    meta = {
        "run_id": run_id,
        "mode": "live_gateway_groq",
        "ssr_backend": scorer.backend,
        "total_calls": len(concepts) * len(personas),
        "input_tokens": total_in,
        "cached_tokens": total_cached,
        "output_tokens": total_out,
        "chat_cost_usd": round(total_chat_cost, 6),
        "embedding_cost_usd": round(total_emb_cost, 6),
        "total_cost_usd": round(total_chat_cost + total_emb_cost, 6),
        "avg_latency_ms": round(total_latency_ms / total_calls, 1),
    }
    return run_id, all_answers, meta


async def chat_with_persona(
    persona: PersonaProfile,
    concept_name: str,
    concept_description: str,
    original_answers: list[dict[str, Any]],
    history: list[dict[str, str]],
    user_message: str,
    demo_mode: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Grounded multi-turn chat on Groq `openai/gpt-oss-120b` (supports prompt caching!).

    Prefix ordering keeps [Persona Profile + Concept + Original Answers] FIRST
    so repeated turns hit Groq's 50% cached-input discount automatically.
    """
    if demo_mode:
        ind = persona.individual_attributes
        hh = persona.household_context
        tiers = ", ".join(hh.get("top_retailer_tiers", [])[:2]) or "everyday retail"
        msg = user_message.lower()
        if any(k in msg for k in ("price", "cost", "expensive", "pay", "fair", "budget")):
            reply = (
                f"Being {ind.get('age')} with a household wealth index of "
                f"{hh.get('wealth_ranking_index_0_19')}/19, I compare '{concept_name}' against what I "
                f"normally see at {tiers}. Clear value or a smaller starter pack would make me far more likely to try it."
            )
        elif any(k in msg for k in ("change", "improve", "fix", "better", "would make")):
            reply = (
                f"Show real proof of durability and drop the hype—my quality motivation is "
                f"{ind.get('product_quality_score_1_7')}/7 and social awareness is "
                f"{ind.get('social_awareness_score_1_7')}/7. Transparent specs and peer reviews go further for me."
            )
        elif any(k in msg for k in ("online", "store", "buy", "where", "amazon")):
            reply = (
                f"My online buying passion is {ind.get('online_buyer_passion_0_9')}/9. "
                + (
                    "I am comfortable ordering online if shipping and returns are easy."
                    if int(ind.get("online_buyer_passion_0_9", 5)) >= 6
                    else f"I usually prefer seeing it physically at {tiers} before buying."
                )
            )
        else:
            reply = (
                f"Thinking strictly as {persona.display_label} ({persona.segment_tag.replace('_', ' ')}), "
                f"my take on '{concept_name}' stays tied to quality ({ind.get('product_quality_score_1_7')}/7), "
                f"household shopping habits ({tiers}), and whether it actually feels worth switching."
            )
        return {
            "reply": reply,
            "model": "demo-simulation",
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "is_synthetic": True,
        }

    s = settings or get_settings(require_key=True)
    client = get_async_client(s)
    orig_summary = json.dumps(
        [
            {
                "question": a.get("question_text"),
                "my_answer": a.get("response_text"),
                "ssr_rating": a.get("ssr_expected_rating"),
            }
            for a in original_answers
        ]
    )
    system_prompt = (
        f"You are continuing a research interview as {persona.display_label}, an anonymous US Gen Z consumer. "
        "Stay strictly consistent with your profile and prior reactions below. Remember that "
        "'household_context' is your household environment, not necessarily personally owned assets. "
        "Answer in 2-4 concise, natural first-person sentences. Do not invent a human name.\n\n"
        f"PERSONA PROFILE:\n{json.dumps(persona.to_prompt_payload())}\n\n"
        f"CONCEPT: {concept_name} — {concept_description}\n"
        f"YOUR PRIOR REACTIONS:\n{orig_summary}"
    )
    msgs = [{"role": "system", "content": system_prompt}]
    for h in history[-8:]:
        role = h.get("role", "user")
        if role in ("user", "assistant"):
            msgs.append({"role": role, "content": h.get("content", "")})
    msgs.append({"role": "user", "content": user_message})

    async def _do_chat():
        return await client.chat.completions.create(
            model=s.chat_model,
            temperature=0.65,
            max_tokens=300,
            extra_body={"reasoning_effort": "low"},
            messages=msgs,
        )

    resp = await _call_with_429_backoff(_do_chat)
    in_tok, cached_tok, out_tok = extract_usage_tokens(resp)
    return {
        "reply": (resp.choices[0].message.content or "").strip(),
        "model": s.chat_model,
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "output_tokens": out_tok,
        "cost_usd": estimate_chat_cost_usd(in_tok, cached_tok, out_tok, model_name=s.chat_model),
        "is_synthetic": True,
    }
