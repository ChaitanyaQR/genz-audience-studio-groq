"""Thread-safe embedded DuckDB storage for users, tests, responses, chats & reviews."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from src.config import DB_PATH
from src.persona_loader import load_personas
from src.schemas import PersonaQuestionAnswer
from src.ssr_scorer import extract_top_themes, offline_lexical_rating, offline_lexical_sentiment
from src.validation_engine import load_human_benchmark, validate_question_against_benchmark

_LOCK = threading.RLock()
_CONN: duckdb.DuckDBPyConnection | None = None


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt_val}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt, digest_hex = stored.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        candidate = _hash_password(password, salt=salt).split("$", 2)[2]
        return hmac.compare_digest(candidate, digest_hex)
    except Exception:
        return False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    global _CONN
    with _LOCK:
        target = db_path or DB_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        if _CONN is None:
            _CONN = duckdb.connect(str(target))
            _init_schema(_CONN)
            _seed_defaults(_CONN)
        return _CONN


def _init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            email VARCHAR PRIMARY KEY,
            full_name VARCHAR,
            role VARCHAR,
            password_hash VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS concept_tests (
            test_id VARCHAR PRIMARY KEY,
            owner_email VARCHAR,
            name VARCHAR,
            status VARCHAR,
            result VARCHAR,
            source_mode VARCHAR,
            filters_json VARCHAR,
            persona_ids_json VARCHAR,
            run_meta_json VARCHAR,
            reviewer_email VARCHAR,
            reviewer_comment VARCHAR,
            reviewed_at VARCHAR,
            created_at VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS concepts (
            test_id VARCHAR,
            concept_id VARCHAR,
            position_idx INTEGER,
            name VARCHAR,
            description VARCHAR,
            image_ref VARCHAR,
            image_detail VARCHAR,
            PRIMARY KEY (test_id, concept_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            test_id VARCHAR,
            question_id VARCHAR,
            position_idx INTEGER,
            text VARCHAR,
            question_type VARCHAR,
            scale_min INTEGER,
            scale_max INTEGER,
            PRIMARY KEY (test_id, question_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS responses (
            test_id VARCHAR,
            concept_id VARCHAR,
            persona_id INTEGER,
            question_id VARCHAR,
            response_text VARCHAR,
            ssr_expected_rating DOUBLE,
            ssr_pmf_json VARCHAR,
            sentiment VARCHAR,
            sentiment_scores_json VARCHAR,
            is_synthetic BOOLEAN,
            review_status VARCHAR,
            model_deployment VARCHAR,
            input_tokens INTEGER,
            cached_tokens INTEGER,
            output_tokens INTEGER,
            cost_usd DOUBLE,
            created_at VARCHAR,
            PRIMARY KEY (test_id, concept_id, persona_id, question_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            msg_id VARCHAR PRIMARY KEY,
            test_id VARCHAR,
            concept_id VARCHAR,
            persona_id INTEGER,
            role VARCHAR,
            content VARCHAR,
            model VARCHAR,
            created_at VARCHAR
        )
    """)


def _make_sample_svg_data_uri(title: str, subtitle: str, bg1: str, bg2: str) -> str:
    import urllib.parse
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="360" viewBox="0 0 600 360">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg1}"/><stop offset="100%" stop-color="{bg2}"/></linearGradient></defs>'
        f'<rect width="600" height="360" rx="18" fill="url(#g)"/>'
        f'<rect x="38" y="42" width="524" height="276" rx="14" fill="rgba(255,255,255,0.14)" stroke="rgba(255,255,255,0.35)"/>'
        f'<text x="64" y="106" font-family="Arial,sans-serif" font-size="16" fill="#E0F2FE" font-weight="bold">CONCEPT PREVIEW (SAMPLE)</text>'
        f'<text x="64" y="168" font-family="Arial,sans-serif" font-size="36" fill="#FFFFFF" font-weight="bold">{title}</text>'
        f'<text x="64" y="218" font-family="Arial,sans-serif" font-size="19" fill="#F1F5F9">{subtitle}</text>'
        f'<rect x="64" y="256" width="160" height="34" rx="17" fill="#FFFFFF"/>'
        f'<text x="144" y="279" text-anchor="middle" font-family="Arial,sans-serif" font-size="14" fill="{bg1}" font-weight="bold">GEN Z TEST</text>'
        f'</svg>'
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def _seed_defaults(conn: duckdb.DuckDBPyConnection) -> None:
    user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        conn.executemany(
            "INSERT INTO users (email, full_name, role, password_hash) VALUES (?, ?, ?, ?)",
            [
                ("chaitanya@studio.demo", "Chaitanya Lotankar", "Lead Researcher", _hash_password("demo123")),
                ("niyati@studio.demo", "Niyati Mahadik", "Brand Strategist", _hash_password("demo123"))
            ],
        )

    test_count = conn.execute("SELECT COUNT(*) FROM concept_tests").fetchone()[0]
    if test_count > 0:
        return

    try:
        personas = load_personas(limit=20)  # Fast seeded preview; modal loads full 200
    except Exception:
        return

    # Seed Test 1 (Maya — Open / Pending Review — matches sample_human_benchmark.csv!)
    _seed_one_test(
        conn=conn,
        test_id="test_eco_tee_q4",
        owner_email="chaitanya@studio.demo",
        name="Gen Z Eco Apparel Drop — Q4 Concept Screen",
        status="Open",
        result="Pending",
        personas=personas,
        concepts=[
            ("c1", "Recycled Cotton Graphic Tee ($28)", "100% recycled cotton, online-only limited drop, minimalist earth print.", _make_sample_svg_data_uri("Eco Graphic Tee", "$28 · Recycled Cotton · Online Drop", "#1E3A5F", "#2E75B6")),
            ("c2", "Value 2-Pack Essential Tee ($24)", "Everyday stretch-cotton basics bundle pitched for durability and budget value.", _make_sample_svg_data_uri("Value 2-Pack Tee", "$24 · Everyday Essentials Bundle", "#14532D", "#0F766E")),
            ("c3", "Artisan Heavyweight Hoodie ($95)", "Small-batch luxury heavyweight hoodie positioned as collector streetwear.", _make_sample_svg_data_uri("Artisan Hoodie", "$95 · Small-Batch Collector Edition", "#4C1D95", "#6D28D9")),
        ],
        questions=[
            ("q1", "How likely are you to consider buying this concept?", "rating_scale", 1, 5),
            ("q2", "What feels most appealing or off-putting about this concept?", "open_text", None, None),
        ],
        reviewer_email=None,
        reviewer_comment=None,
    )

    # Seed Test 2 (Rohan — Closed / Accept)
    _seed_one_test(
        conn=conn,
        test_id="test_coffee_rtd",
        owner_email="niyati@studio.demo",
        name="Cold Brew RTD Packaging Refresh",
        status="Closed",
        result="Accept",
        personas=[p for p in personas if int(p.individual_attributes.get("age", 22)) <= 24][:12],
        concepts=[
            ("c1", "Organic Low-Sugar Can ($3.99)", "Clean-label organic cold brew with recyclable matte can and bold macro callouts.", _make_sample_svg_data_uri("Organic Cold Brew", "$3.99 · Low Sugar · Matte Can", "#0F766E", "#0284C7")),
            ("c2", "Energy Coffee Value Pack ($2.49)", "Affordable 4-pack caffeinated blend pitched for campus and late-night study.", _make_sample_svg_data_uri("Study Fuel 4-Pack", "$2.49/can · Value Energy Blend", "#7C2D12", "#D97706")),
        ],
        questions=[
            ("q1", "How appealing is this product concept overall?", "rating_scale", 1, 5),
            ("q2", "Would you pick this over your usual drink? Why or why not?", "open_text", None, None),
        ],
        reviewer_email="niyati@studio.demo",
        reviewer_comment="Accepted for directional screening; organic low-sugar led among digital-first segments. Run quick campus taste check next.",
    )


def _seed_one_test(
    conn: duckdb.DuckDBPyConnection,
    test_id: str,
    owner_email: str,
    name: str,
    status: str,
    result: str,
    personas: list[Any],
    concepts: list[tuple[str, str, str, str]],
    questions: list[tuple[str, str, str, int | None, int | None]],
    reviewer_email: str | None,
    reviewer_comment: str | None,
) -> None:
    from src.persona_runner import _build_demo_reaction
    from src.schemas import ConceptInput, QuestionInput

    now = _now_iso()
    conn.execute(
        """
        INSERT INTO concept_tests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            test_id,
            owner_email,
            name,
            status,
            result,
            "seed_demo",
            json.dumps({}),
            json.dumps([p.persona_id for p in personas]),
            json.dumps({
                "run_id": f"seed_{test_id}",
                "mode": "seed_demo",
                "total_calls": len(concepts) * len(personas),
                "input_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "total_cost_usd": 0.0,
            }),
            reviewer_email,
            reviewer_comment,
            now if reviewer_email else None,
            now,
        ],
    )
    for idx, (cid, cname, cdesc, cimg) in enumerate(concepts, start=1):
        conn.execute(
            "INSERT INTO concepts VALUES (?, ?, ?, ?, ?, ?, ?)",
            [test_id, cid, idx, cname, cdesc, cimg, "low"],
        )
    for idx, (qid, qtext, qtype, smin, smax) in enumerate(questions, start=1):
        conn.execute(
            "INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?)",
            [test_id, qid, idx, qtext, qtype, smin, smax],
        )

    review_status = "accepted" if result == "Accept" else ("rejected" if result == "Reject" else "pending_researcher_review")
    for cid, cname, cdesc, cimg in concepts:
        c_obj = ConceptInput(concept_id=cid, name=cname, description=cdesc, image_path="sample.svg")
        for p in personas:
            for qid, qtext, qtype, smin, smax in questions:
                q_obj = QuestionInput(question_id=qid, text=qtext, question_type=qtype, scale_min=smin, scale_max=smax)  # type: ignore[arg-type]
                txt = _build_demo_reaction(p, c_obj, q_obj)
                rating = pmf_json = sent = sent_json = None
                if qtype == "rating_scale":
                    r_val, pmf = offline_lexical_rating(txt, smin or 1, smax or 5)
                    rating = r_val
                    pmf_json = json.dumps(pmf)
                else:
                    s_lbl, s_scores = offline_lexical_sentiment(txt)
                    sent = s_lbl
                    sent_json = json.dumps(s_scores)
                conn.execute(
                    "INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        test_id, cid, p.persona_id, qid, txt, rating, pmf_json,
                        sent, sent_json, True, review_status, "seed-demo",
                        0, 0, 0, 0.0, now,
                    ],
                )


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    with _LOCK:
        conn = get_conn()
        row = conn.execute(
            "SELECT email, full_name, role, password_hash FROM users WHERE lower(email) = lower(?)",
            [email.strip()],
        ).fetchone()
        if not row:
            return None
        if not _verify_password(password, row[3]):
            return None
        return {"email": row[0], "full_name": row[1], "role": row[2]}


def list_tests(owner_email: str | None = None) -> list[dict[str, Any]]:
    with _LOCK:
        conn = get_conn()
        if owner_email:
            rows = conn.execute(
                """
                SELECT test_id, owner_email, name, status, result, source_mode,
                       persona_ids_json, run_meta_json, reviewer_comment, created_at
                FROM concept_tests
                WHERE lower(owner_email) = lower(?)
                ORDER BY created_at DESC
                """,
                [owner_email.strip()],
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT test_id, owner_email, name, status, result, source_mode,
                       persona_ids_json, run_meta_json, reviewer_comment, created_at
                FROM concept_tests
                ORDER BY created_at DESC
                """
            ).fetchall()

        results = []
        for r in rows:
            tid = r[0]
            c_cnt = conn.execute("SELECT COUNT(*) FROM concepts WHERE test_id = ?", [tid]).fetchone()[0]
            q_cnt = conn.execute("SELECT COUNT(*) FROM questions WHERE test_id = ?", [tid]).fetchone()[0]
            pids = json.loads(r[6] or "[]")
            meta = json.loads(r[7] or "{}")
            results.append({
                "test_id": tid,
                "owner_email": r[1],
                "name": r[2],
                "status": r[3],
                "result": r[4],
                "source_mode": r[5],
                "concept_count": c_cnt,
                "question_count": q_cnt,
                "persona_count": len(pids),
                "total_cost_usd": meta.get("total_cost_usd", 0.0),
                "reviewer_comment": r[8] or "",
                "created_at": r[9],
            })
        return results


def save_concept_test(
    test_id: str,
    owner_email: str,
    name: str,
    source_mode: str,
    filters: dict[str, Any],
    persona_ids: list[int],
    concepts: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    answers: list[PersonaQuestionAnswer],
    run_meta: dict[str, Any],
) -> None:
    with _LOCK:
        conn = get_conn()
        now = _now_iso()
        conn.execute(
            "INSERT INTO concept_tests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                test_id, owner_email, name, "Open", "Pending", source_mode,
                json.dumps(filters), json.dumps(persona_ids), json.dumps(run_meta),
                None, None, None, now,
            ],
        )
        for idx, c in enumerate(concepts, start=1):
            conn.execute(
                "INSERT INTO concepts VALUES (?, ?, ?, ?, ?, ?, ?)",
                [test_id, c["concept_id"], idx, c["name"], c["description"], c["image_ref"], c.get("image_detail", "low")],
            )
        for idx, q in enumerate(questions, start=1):
            conn.execute(
                "INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?)",
                [test_id, q["question_id"], idx, q["text"], q["question_type"], q.get("scale_min"), q.get("scale_max")],
            )
        for a in answers:
            conn.execute(
                "INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    test_id, a.concept_id, a.persona_id, a.question_id,
                    a.response_text, a.ssr_expected_rating,
                    json.dumps(a.ssr_pmf) if a.ssr_pmf else None,
                    a.sentiment,
                    json.dumps(a.sentiment_scores) if a.sentiment_scores else None,
                    True, a.review_status, a.model_deployment,
                    a.input_tokens, a.cached_tokens, a.output_tokens, a.cost_usd,
                    a.created_at.isoformat(),
                ],
            )


def submit_review(test_id: str, decision: str, comment: str, reviewer_email: str) -> dict[str, Any]:
    norm = "Accept" if decision.strip().lower() == "accept" else "Reject"
    r_status = "accepted" if norm == "Accept" else "rejected"
    now = _now_iso()
    with _LOCK:
        conn = get_conn()
        exists = conn.execute("SELECT 1 FROM concept_tests WHERE test_id = ?", [test_id]).fetchone()
        if not exists:
            raise KeyError(f"Concept test not found: {test_id}")
        conn.execute(
            """
            UPDATE concept_tests
            SET status = 'Closed', result = ?, reviewer_email = ?, reviewer_comment = ?, reviewed_at = ?
            WHERE test_id = ?
            """,
            [norm, reviewer_email, comment.strip(), now, test_id],
        )
        conn.execute(
            "UPDATE responses SET review_status = ? WHERE test_id = ?",
            [r_status, test_id],
        )
    return {"test_id": test_id, "status": "Closed", "result": norm, "reviewer_email": reviewer_email, "reviewed_at": now}


def get_test_full_results(test_id: str, benchmark_csv: Path | None = None) -> dict[str, Any] | None:
    with _LOCK:
        conn = get_conn()
        t_row = conn.execute(
            """
            SELECT test_id, owner_email, name, status, result, source_mode, filters_json,
                   persona_ids_json, run_meta_json, reviewer_email, reviewer_comment, reviewed_at, created_at
            FROM concept_tests WHERE test_id = ?
            """,
            [test_id],
        ).fetchone()
        if not t_row:
            return None

        c_rows = conn.execute(
            "SELECT concept_id, name, description, image_ref, image_detail FROM concepts WHERE test_id = ? ORDER BY position_idx",
            [test_id],
        ).fetchall()
        q_rows = conn.execute(
            "SELECT question_id, text, question_type, scale_min, scale_max FROM questions WHERE test_id = ? ORDER BY position_idx",
            [test_id],
        ).fetchall()
        r_rows = conn.execute(
            """
            SELECT concept_id, persona_id, question_id, response_text, ssr_expected_rating,
                   ssr_pmf_json, sentiment, sentiment_scores_json, model_deployment,
                   input_tokens, cached_tokens, output_tokens, cost_usd, review_status
            FROM responses WHERE test_id = ?
            """,
            [test_id],
        ).fetchall()

    concepts = [
        {"concept_id": r[0], "name": r[1], "description": r[2], "image_ref": r[3], "image_detail": r[4]}
        for r in c_rows
    ]
    questions = [
        {"question_id": r[0], "text": r[1], "question_type": r[2], "scale_min": r[3], "scale_max": r[4]}
        for r in q_rows
    ]
    q_lookup = {q["question_id"]: q for q in questions}

    # Index responses
    persona_ids = json.loads(t_row[7] or "[]")
    all_resp = []
    for r in r_rows:
        all_resp.append({
            "concept_id": r[0],
            "persona_id": r[1],
            "display_label": f"Persona {r[1]}",
            "question_id": r[2],
            "question_text": q_lookup.get(r[2], {}).get("text", r[2]),
            "question_type": q_lookup.get(r[2], {}).get("question_type", "open_text"),
            "response_text": r[3],
            "ssr_expected_rating": r[4],
            "ssr_pmf": json.loads(r[5]) if r[5] else None,
            "sentiment": r[6],
            "sentiment_scores": json.loads(r[7]) if r[7] else None,
            "model_deployment": r[8],
            "input_tokens": r[9],
            "cached_tokens": r[10],
            "output_tokens": r[11],
            "cost_usd": r[12],
            "review_status": r[13],
            "is_synthetic": True,
        })

    # Build Concept Tab summaries
    concept_tabs = []
    for c in concepts:
        cid = c["concept_id"]
        c_resps = [x for x in all_resp if x["concept_id"] == cid]
        q_summaries = []
        overall_ratings = []
        sent_totals = {"positive": 0, "neutral": 0, "negative": 0}
        for q in questions:
            qid = q["question_id"]
            q_resps = [x for x in c_resps if x["question_id"] == qid]
            if q["question_type"] == "rating_scale":
                vals = [float(x["ssr_expected_rating"]) for x in q_resps if x["ssr_expected_rating"] is not None]
                avg_r = round(sum(vals) / len(vals), 2) if vals else 0.0
                if vals:
                    overall_ratings.append(avg_r)
                hist = {str(b): 0 for b in range(1, 6)}
                pmf_lists = [x["ssr_pmf"] for x in q_resps if x["ssr_pmf"] and len(x["ssr_pmf"]) == 5]
                for v in vals:
                    bucket = str(max(1, min(5, int(round(v)))))
                    hist[bucket] += 1
                avg_pmf = None
                if pmf_lists:
                    avg_pmf = [round(sum(p[i] for p in pmf_lists) / len(pmf_lists), 4) for i in range(5)]
                q_summaries.append({
                    "question_id": qid,
                    "text": q["text"],
                    "question_type": "rating_scale",
                    "avg_rating": avg_r,
                    "rating_histogram": hist,
                    "avg_pmf": avg_pmf,
                    "sample_quotes": [
                        {"display_label": x["display_label"], "persona_id": x["persona_id"], "text": x["response_text"], "rating": x["ssr_expected_rating"]}
                        for x in sorted(q_resps, key=lambda d: d["persona_id"])[:3]
                    ],
                })
            else:
                s_cnt = {"positive": 0, "neutral": 0, "negative": 0}
                for x in q_resps:
                    lbl = x.get("sentiment") or "neutral"
                    s_cnt[lbl] = s_cnt.get(lbl, 0) + 1
                    sent_totals[lbl] = sent_totals.get(lbl, 0) + 1
                texts = [x["response_text"] for x in q_resps]
                q_summaries.append({
                    "question_id": qid,
                    "text": q["text"],
                    "question_type": "open_text",
                    "sentiment_counts": s_cnt,
                    "themes": extract_top_themes(texts, top_k=6),
                    "sample_quotes": [
                        {"display_label": x["display_label"], "persona_id": x["persona_id"], "text": x["response_text"], "sentiment": x["sentiment"]}
                        for x in sorted(q_resps, key=lambda d: d["persona_id"])[:4]
                    ],
                })
        concept_tabs.append({
            **c,
            "avg_overall_rating": round(sum(overall_ratings) / len(overall_ratings), 2) if overall_ratings else None,
            "sentiment_totals": sent_totals,
            "response_count": len(c_resps),
            "questions": q_summaries,
        })

    # Build Overall Tab comparison + human benchmark drift check
    bench_df = load_human_benchmark(benchmark_csv)
    overall_questions = []
    for q in questions:
        qid = q["question_id"]
        entries = []
        for ct in concept_tabs:
            qs = next((x for x in ct["questions"] if x["question_id"] == qid), None)
            if not qs:
                continue
            if q["question_type"] == "rating_scale":
                entries.append({
                    "concept_id": ct["concept_id"],
                    "concept_name": ct["name"],
                    "avg_rating": qs["avg_rating"],
                    "rating_histogram": qs["rating_histogram"],
                    "avg_pmf": qs["avg_pmf"],
                })
            else:
                sc = qs["sentiment_counts"]
                tot = max(1, sum(sc.values()))
                entries.append({
                    "concept_id": ct["concept_id"],
                    "concept_name": ct["name"],
                    "positive_pct": round(sc["positive"] / tot * 100, 1),
                    "neutral_pct": round(sc["neutral"] / tot * 100, 1),
                    "negative_pct": round(sc["negative"] / tot * 100, 1),
                })

        if q["question_type"] == "rating_scale":
            winner = max(entries, key=lambda e: e["avg_rating"]) if entries else None
            validation = validate_question_against_benchmark(
                question_id=qid,
                concept_summaries=entries,
                sample_size=len(persona_ids),
                benchmark_df=bench_df,
                scale_min=q["scale_min"] or 1,
                scale_max=q["scale_max"] or 5,
            )
            overall_questions.append({
                "question_id": qid,
                "text": q["text"],
                "question_type": "rating_scale",
                "winner_concept_id": winner["concept_id"] if winner else None,
                "winner_concept_name": winner["concept_name"] if winner else None,
                "winner_score": winner["avg_rating"] if winner else None,
                "comparisons": entries,
                "validation": validation,
            })
        else:
            winner = max(entries, key=lambda e: e["positive_pct"]) if entries else None
            overall_questions.append({
                "question_id": qid,
                "text": q["text"],
                "question_type": "open_text",
                "winner_concept_id": winner["concept_id"] if winner else None,
                "winner_concept_name": winner["concept_name"] if winner else None,
                "winner_score": winner["positive_pct"] if winner else None,
                "comparisons": entries,
            })

    return {
        "test_id": t_row[0],
        "owner_email": t_row[1],
        "name": t_row[2],
        "status": t_row[3],
        "result": t_row[4],
        "source_mode": t_row[5],
        "is_synthetic": True,
        "filters": json.loads(t_row[6] or "{}"),
        "persona_ids": persona_ids,
        "run_meta": json.loads(t_row[8] or "{}"),
        "reviewer_email": t_row[9],
        "reviewer_comment": t_row[10] or "",
        "reviewed_at": t_row[11],
        "created_at": t_row[12],
        "overall": overall_questions,
        "concepts": concept_tabs,
        "questions": questions,
        "responses": all_resp,
    }


def get_chat_thread(test_id: str, concept_id: str, persona_id: int) -> list[dict[str, Any]]:
    with _LOCK:
        conn = get_conn()
        rows = conn.execute(
            """
            SELECT msg_id, role, content, model, created_at
            FROM chat_messages
            WHERE test_id = ? AND concept_id = ? AND persona_id = ?
            ORDER BY created_at ASC, msg_id ASC
            """,
            [test_id, concept_id, persona_id],
        ).fetchall()
        return [
            {"msg_id": r[0], "role": r[1], "content": r[2], "model": r[3], "created_at": r[4]}
            for r in rows
        ]


def append_chat_message(
    test_id: str,
    concept_id: str,
    persona_id: int,
    role: str,
    content: str,
    model: str = "user",
) -> dict[str, Any]:
    msg_id = f"m_{uuid.uuid4().hex[:10]}"
    now = _now_iso()
    with _LOCK:
        conn = get_conn()
        conn.execute(
            "INSERT INTO chat_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [msg_id, test_id, concept_id, persona_id, role, content, model, now],
        )
    return {"msg_id": msg_id, "role": role, "content": content, "model": model, "created_at": now}
