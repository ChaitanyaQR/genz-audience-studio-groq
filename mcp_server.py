"""Single FastMCP 4.2.11 server for the Synthetic Audience Engine (NO FastAPI).

Serves:
  - /mcp            Streamable HTTP MCP endpoint for agents & MCP Inspector
  - /               Standalone HTML UI (frontend/genz_audience_studio.html)
  - /api/...        Same-origin JSON bridge routes for the HTML UI
  - /health         Engine + LiteLLM gateway status + audit summary

SECURITY NOTE:
  FastMCP `@mcp.custom_route` routes are NOT protected by FastMCP auth middleware.
  Keep bound to 127.0.0.1 for local dev. Add route-level auth or a reverse proxy
  before any shared/cloud deployment.
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse

from src.config import (
    AUDIT_LOG_PATH,
    CONCEPTS_DIR,
    FRONTEND_HTML_PATH,
    get_settings,
)
from src.persona_loader import (
    filter_personas,
    get_filter_options,
    load_personas,
    summarize_persona_card,
)
from src.persona_runner import chat_with_persona, run_concept_test_batch
from src.schemas import ConceptInput, QuestionInput
from src.storage import (
    append_chat_message,
    authenticate_user,
    get_chat_thread,
    get_conn,
    get_test_full_results,
    list_tests,
    save_concept_test,
    submit_review,
)

mcp = FastMCP(
    name="Synthetic Audience Engine",
    instructions=(
        "Tools for filtering anonymous US Gen Z personas (Persona 1-200), "
        "running concept tests via LiteLLM Gateway -> Groq API, scoring "
        "responses with Semantic Similarity Rating (SSR), validating against "
        "human benchmarks, chatting with individual personas, and submitting "
        "researcher Accept/Reject sign-off."
    ),
)

# Ensure DB schema & seed users/tests exist immediately
CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Internal helpers shared between MCP tools & same-origin HTML bridge routes
# ---------------------------------------------------------------------------
def _audit_summary() -> dict[str, Any]:
    if not AUDIT_LOG_PATH.exists():
        return {
            "total_calls": 0,
            "success_calls": 0,
            "failure_calls": 0,
            "cache_hits": 0,
            "total_cost_usd": 0.0,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "avg_latency_ms": 0.0,
        }
    total = ok = fail = cache_hits = in_t = c_t = out_t = 0
    cost = lat_sum = 0.0
    lat_n = 0
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        total += 1
        if row.get("status") == "success":
            ok += 1
            if row.get("cache_hit"):
                cache_hits += 1
            in_t += int(row.get("input_tokens") or 0)
            c_t += int(row.get("cached_tokens") or 0)
            out_t += int(row.get("output_tokens") or 0)
            cost += float(row.get("response_cost_usd") or 0.0)
        else:
            fail += 1
        if row.get("latency_ms") is not None:
            lat_sum += float(row["latency_ms"])
            lat_n += 1
    return {
        "total_calls": total,
        "success_calls": ok,
        "failure_calls": fail,
        "cache_hits": cache_hits,
        "total_cost_usd": round(cost, 6),
        "input_tokens": in_t,
        "cached_tokens": c_t,
        "output_tokens": out_t,
        "avg_latency_ms": round(lat_sum / lat_n, 1) if lat_n else 0.0,
    }


def _check_gateway_reachable(base_url: str) -> bool:
    host_root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    try:
        req = urllib.request.Request(f"{host_root}/health/liveliness", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return 200 <= resp.status < 500
    except Exception:
        return False


def _engine_status() -> dict[str, Any]:
    s = get_settings(require_key=False)
    gw_ok = _check_gateway_reachable(s.gateway_base_url)
    personas_ok = s.personas_csv_path.exists()
    return {
        "status": "ok",
        "server": "fastmcp",
        "gateway_base_url": s.gateway_base_url,
        "gateway_configured": bool(s.gateway_api_key),
        "gateway_reachable": gw_ok,
        "vision_model": s.vision_model,
        "chat_model": s.chat_model,
        "ssr_backend": s.ssr_backend,
        "cohort_size": s.cohort_size,
        "personas_csv_found": personas_ok,
        "html_found": FRONTEND_HTML_PATH.exists(),
        "audit": _audit_summary(),
    }


def _save_data_uri_image(data_uri: str, prefix: str = "concept") -> str:
    """Save Base64/SVG data URI safely into data/concepts/ and return /api/concepts/image/<file>."""
    if not data_uri.startswith("data:image/"):
        raise ValueError("Mandatory concept image must be a valid image upload (PNG/JPG/WEBP/SVG).")
    header, _, payload = data_uri.partition(",")
    mime = header.split(";")[0].replace("data:", "").strip().lower()
    ext_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/svg+xml": ".svg",
        "image/gif": ".gif",
    }
    ext = ext_map.get(mime, ".png")
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}{ext}"
    out_path = CONCEPTS_DIR / filename

    if ";base64" in header:
        raw_bytes = base64.b64decode(payload)
        out_path.write_bytes(raw_bytes)
    else:
        import urllib.parse
        out_path.write_text(urllib.parse.unquote(payload), encoding="utf-8")
    return filename


def _parse_question_bytes(filename: str, content: bytes) -> list[dict[str, Any]]:
    """Extract rating_scale & open_text question drafts from PDF, DOCX, or TXT."""
    ext = Path(filename).suffix.lower()
    raw_text = ""
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        raw_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(content))
        raw_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext in {".txt", ".md", ".csv"}:
        raw_text = content.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported question file type '{ext}'. Upload .pdf, .docx, or .txt.")

    lines = [re.sub(r"^\s*(?:Q\d+[:.)]?|\d+[:.)]|[-*•])\s*", "", ln).strip() for ln in raw_text.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 10]
    rating_cues = ("rate", "rating", "scale", "1-5", "1 to 5", "how likely", "how appealing", "score", "likely are you")

    parsed: list[dict[str, Any]] = []
    for idx, ln in enumerate(lines[:10], start=1):
        low = ln.lower()
        is_rating = any(cue in low for cue in rating_cues)
        parsed.append({
            "question_id": f"q{idx}",
            "text": ln[:240],
            "question_type": "rating_scale" if is_rating else "open_text",
            "scale_min": 1 if is_rating else None,
            "scale_max": 5 if is_rating else None,
        })
    return parsed


# ---------------------------------------------------------------------------
# MCP Tools (exposed at http://127.0.0.1:8000/mcp)
# ---------------------------------------------------------------------------
@mcp.tool
def check_engine_status() -> dict[str, Any]:
    """Return FastMCP server status, LiteLLM gateway reachability, and spend summary."""
    return _engine_status()


@mcp.tool
def get_persona_filter_options() -> dict[str, Any]:
    """Return dynamic filter facets (age, gender, marital status, segment, wealth tier) from CSV."""
    s = get_settings(require_key=False)
    personas = load_personas(s.personas_csv_path, limit=s.cohort_size)
    return get_filter_options(personas)


@mcp.tool
def list_personas(
    gender: str | None = None,
    marital_status: str | None = None,
    segment_tag: str | None = None,
    min_age: int | None = None,
    max_age: int | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """List anonymous grounded personas (Persona 1..N) with optional demographic/segment filters."""
    s = get_settings(require_key=False)
    all_p = load_personas(s.personas_csv_path, limit=s.cohort_size)
    filtered = filter_personas(
        all_p,
        {
            "gender": gender,
            "marital_status": marital_status,
            "segment_tag": segment_tag,
            "min_age": min_age,
            "max_age": max_age,
        },
    )
    return [summarize_persona_card(p) for p in filtered[: max(1, min(limit, 200))]]


@mcp.tool
def list_concept_tests(owner_email: str | None = None) -> list[dict[str, Any]]:
    """List concept tests stored in DuckDB, optionally filtered by owner email."""
    return list_tests(owner_email=owner_email)


@mcp.tool
def get_test_results(test_id: str) -> dict[str, Any]:
    """Return full tabbed results, SSR distributions, sentiment & human-benchmark drift."""
    s = get_settings(require_key=False)
    res = get_test_full_results(test_id, benchmark_csv=s.benchmark_csv_path)
    if not res:
        raise ValueError(f"Concept test not found: {test_id}")
    return res


@mcp.tool
def get_gateway_cost_summary() -> dict[str, Any]:
    """Summarize total gateway calls, cache hits, tokens, latency, and spend from JSONL audit."""
    return _audit_summary()


@mcp.tool
def submit_researcher_review(
    test_id: str,
    decision: str,
    comment: str,
    reviewer_email: str,
) -> dict[str, Any]:
    """Record Accept or Reject researcher decision with comment (closes the test)."""
    return submit_review(test_id, decision, comment, reviewer_email)


@mcp.tool
async def chat_with_persona_tool(
    test_id: str,
    concept_id: str,
    persona_id: int,
    message: str,
    demo_mode: bool = False,
) -> dict[str, Any]:
    """Ask a follow-up question to one anonymous persona grounded in their test reactions."""
    s = get_settings(require_key=False)
    test = get_test_full_results(test_id, benchmark_csv=s.benchmark_csv_path)
    if not test:
        raise ValueError(f"Concept test not found: {test_id}")
    concept = next((c for c in test["concepts"] if c["concept_id"] == concept_id), None)
    if not concept:
        raise ValueError(f"Concept not found: {concept_id}")
    all_p = load_personas(s.personas_csv_path, limit=s.cohort_size)
    persona = next((p for p in all_p if p.persona_id == persona_id), None)
    if not persona:
        raise ValueError(f"Persona {persona_id} not found")

    orig = [r for r in test["responses"] if r["concept_id"] == concept_id and r["persona_id"] == persona_id]
    history = get_chat_thread(test_id, concept_id, persona_id)
    append_chat_message(test_id, concept_id, persona_id, "user", message, "user")

    use_demo = demo_mode or test["source_mode"] in {"seed_demo", "demo_simulation"}
    out = await chat_with_persona(
        persona=persona,
        concept_name=concept["name"],
        concept_description=concept["description"],
        original_answers=orig,
        history=history,
        user_message=message,
        demo_mode=use_demo,
        settings=None if use_demo else get_settings(require_key=True),
    )
    append_chat_message(test_id, concept_id, persona_id, "assistant", out["reply"], out["model"])
    return out


# ---------------------------------------------------------------------------
# Same-origin browser routes for frontend/genz_audience_studio.html
# (Local dev only — custom routes bypass FastMCP auth middleware)
# ---------------------------------------------------------------------------
@mcp.custom_route("/", methods=["GET"])
async def serve_ui(request: Request):
    if not FRONTEND_HTML_PATH.exists():
        return JSONResponse({"error": f"UI file missing: {FRONTEND_HTML_PATH}"}, status_code=404)
    return FileResponse(FRONTEND_HTML_PATH)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    return JSONResponse(_engine_status())


@mcp.custom_route("/api/audit/summary", methods=["GET"])
async def api_audit_summary(request: Request) -> JSONResponse:
    return JSONResponse(_audit_summary())


@mcp.custom_route("/api/auth/login", methods=["POST"])
async def api_login(request: Request) -> JSONResponse:
    body = await request.json()
    user = authenticate_user(str(body.get("email", "")), str(body.get("password", "")))
    if not user:
        return JSONResponse({"error": "Invalid email or password."}, status_code=401)
    return JSONResponse({"user": user})


@mcp.custom_route("/api/personas/filters", methods=["GET"])
async def api_persona_filters(request: Request) -> JSONResponse:
    s = get_settings(require_key=False)
    personas = load_personas(s.personas_csv_path, limit=s.cohort_size)
    return JSONResponse(get_filter_options(personas))


@mcp.custom_route("/api/personas", methods=["GET"])
async def api_list_personas(request: Request) -> JSONResponse:
    s = get_settings(require_key=False)
    personas = load_personas(s.personas_csv_path, limit=s.cohort_size)
    qp = request.query_params
    filtered = filter_personas(
        personas,
        {
            "min_age": qp.get("min_age"),
            "max_age": qp.get("max_age"),
            "gender": qp.get("gender"),
            "marital_status": qp.get("marital_status"),
            "education_level": qp.get("education_level"),
            "segment_tag": qp.get("segment_tag"),
            "home_ownership_status": qp.get("home_ownership_status"),
            "wealth_tier": qp.get("wealth_tier"),
        },
    )
    return JSONResponse({"personas": [summarize_persona_card(p) for p in filtered]})


@mcp.custom_route("/api/concepts/image/{filename}", methods=["GET"])
async def api_serve_concept_image(request: Request):
    filename = request.path_params["filename"]
    # Strict path-traversal protection
    safe_name = Path(filename).name
    target = (CONCEPTS_DIR / safe_name).resolve()
    if target.parent != CONCEPTS_DIR.resolve() or not target.exists():
        return JSONResponse({"error": "Image not found"}, status_code=404)
    return FileResponse(target)


@mcp.custom_route("/api/questions/parse", methods=["POST"])
async def api_parse_questions(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "No file uploaded."}, status_code=400)
    content = await upload.read()
    try:
        parsed = _parse_question_bytes(upload.filename or "questions.txt", content)
        return JSONResponse({"questions": parsed, "count": len(parsed)})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@mcp.custom_route("/api/tests", methods=["GET"])
async def api_list_tests(request: Request) -> JSONResponse:
    owner = request.query_params.get("owner")
    return JSONResponse({"tests": list_tests(owner_email=owner)})


@mcp.custom_route("/api/tests/run", methods=["POST"])
async def api_run_test(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        test_name = str(body.get("name", "")).strip()
        owner_email = str(body.get("owner_email", "")).strip()
        raw_concepts = body.get("concepts") or []
        raw_questions = body.get("questions") or []
        filters = body.get("filters") or {}
        demo_mode = bool(body.get("demo_mode", False))

        if not test_name:
            return JSONResponse({"error": "Test name is required."}, status_code=400)
        if not owner_email:
            return JSONResponse({"error": "owner_email is required."}, status_code=400)
        if not (1 <= len(raw_concepts) <= 3):
            return JSONResponse({"error": "Provide between 1 and 3 concepts."}, status_code=400)
        if not raw_questions:
            return JSONResponse({"error": "Add at least 1 question (rating scale or open text)."}, status_code=400)

        s = get_settings(require_key=not demo_mode)
        all_personas = load_personas(s.personas_csv_path, limit=s.cohort_size)
        selected_personas = filter_personas(all_personas, filters)
        if not selected_personas:
            return JSONResponse({"error": "Zero personas matched your filters."}, status_code=400)

        concept_objs: list[ConceptInput] = []
        concept_records: list[dict[str, Any]] = []
        for idx, rc in enumerate(raw_concepts, start=1):
            cname = str(rc.get("name", "")).strip()
            cdesc = str(rc.get("description", "")).strip()
            img_data = str(rc.get("image_data_uri", "")).strip()
            detail = str(rc.get("image_detail", "low")).strip().lower()
            if detail not in {"low", "high"}:
                detail = "low"
            if not cname:
                return JSONResponse({"error": f"Concept {idx} name is required."}, status_code=400)
            if not img_data.startswith("data:image/"):
                return JSONResponse({"error": f"Concept {idx} requires a mandatory image upload."}, status_code=400)
            cid = f"c{idx}"
            saved_fname = _save_data_uri_image(img_data, prefix=cid)
            disk_path = str(CONCEPTS_DIR / saved_fname)
            concept_objs.append(
                ConceptInput(
                    concept_id=cid,
                    name=cname,
                    description=cdesc or cname,
                    image_path=disk_path,
                    image_detail=detail,  # type: ignore[arg-type]
                )
            )
            concept_records.append({
                "concept_id": cid,
                "name": cname,
                "description": cdesc or cname,
                "image_ref": f"/api/concepts/image/{saved_fname}",
                "image_detail": detail,
            })

        question_objs: list[QuestionInput] = []
        question_records: list[dict[str, Any]] = []
        for idx, rq in enumerate(raw_questions, start=1):
            qid = f"q{idx}"
            q_obj = QuestionInput(
                question_id=qid,
                text=str(rq.get("text", "")).strip(),
                question_type=str(rq.get("question_type", "open_text")),  # type: ignore[arg-type]
                scale_min=rq.get("scale_min"),
                scale_max=rq.get("scale_max"),
            )
            question_objs.append(q_obj)
            question_records.append(q_obj.model_dump())

        test_id = f"test_{uuid.uuid4().hex[:8]}"
        _run_id, answers, run_meta = await run_concept_test_batch(
            test_id=test_id,
            concepts=concept_objs,
            questions=question_objs,
            personas=selected_personas,
            demo_mode=demo_mode,
            settings=None if demo_mode else s,
        )
        source_mode = "demo_simulation" if demo_mode else "live_gateway_groq"
        save_concept_test(
            test_id=test_id,
            owner_email=owner_email,
            name=test_name,
            source_mode=source_mode,
            filters=filters,
            persona_ids=[p.persona_id for p in selected_personas],
            concepts=concept_records,
            questions=question_records,
            answers=answers,
            run_meta=run_meta,
        )
        full = get_test_full_results(test_id, benchmark_csv=s.benchmark_csv_path)
        return JSONResponse({"test": full})
    except Exception as exc:
        return JSONResponse({"error": f"Run failed: {exc}"}, status_code=500)


@mcp.custom_route("/api/tests/{test_id}", methods=["GET"])
async def api_get_test(request: Request) -> JSONResponse:
    s = get_settings(require_key=False)
    test_id = request.path_params["test_id"]
    full = get_test_full_results(test_id, benchmark_csv=s.benchmark_csv_path)
    if not full:
        return JSONResponse({"error": "Test not found"}, status_code=404)
    return JSONResponse({"test": full})


@mcp.custom_route("/api/tests/{test_id}/review", methods=["POST"])
async def api_submit_review(request: Request) -> JSONResponse:
    test_id = request.path_params["test_id"]
    body = await request.json()
    try:
        res = submit_review(
            test_id=test_id,
            decision=str(body.get("decision", "")),
            comment=str(body.get("comment", "")),
            reviewer_email=str(body.get("reviewer_email", "")),
        )
        return JSONResponse(res)
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@mcp.custom_route("/api/tests/{test_id}/chat", methods=["GET", "POST"])
async def api_chat(request: Request) -> JSONResponse:
    test_id = request.path_params["test_id"]
    if request.method == "GET":
        cid = request.query_params.get("concept_id", "")
        pid = int(request.query_params.get("persona_id", "0"))
        return JSONResponse({"messages": get_chat_thread(test_id, cid, pid)})

    body = await request.json()
    cid = str(body.get("concept_id", "")).strip()
    pid = int(body.get("persona_id", 0))
    message = str(body.get("message", "")).strip()
    if not cid or pid < 1 or not message:
        return JSONResponse({"error": "concept_id, persona_id, and message are required."}, status_code=400)

    s = get_settings(require_key=False)
    test = get_test_full_results(test_id, benchmark_csv=s.benchmark_csv_path)
    if not test:
        return JSONResponse({"error": "Test not found"}, status_code=404)
    concept = next((c for c in test["concepts"] if c["concept_id"] == cid), None)
    if not concept:
        return JSONResponse({"error": "Concept not found"}, status_code=404)
    all_p = load_personas(s.personas_csv_path, limit=s.cohort_size)
    persona = next((p for p in all_p if p.persona_id == pid), None)
    if not persona:
        return JSONResponse({"error": f"Persona {pid} not found"}, status_code=404)

    orig = [r for r in test["responses"] if r["concept_id"] == cid and r["persona_id"] == pid]
    history = get_chat_thread(test_id, cid, pid)
    user_msg = append_chat_message(test_id, cid, pid, "user", message, "user")

    use_demo = bool(body.get("demo_mode", False)) or not _check_gateway_reachable(s.gateway_base_url)


    try:
        out = await chat_with_persona(
            persona=persona,
            concept_name=concept["name"],
            concept_description=concept["description"],
            original_answers=orig,
            history=history,
            user_message=message,
            demo_mode=use_demo,
            settings=None if use_demo else get_settings(require_key=True),
        )
        assistant_msg = append_chat_message(test_id, cid, pid, "assistant", out["reply"], out["model"])
        return JSONResponse({"user_message": user_msg, "assistant_message": assistant_msg, "meta": out})
    except Exception as exc:
        return JSONResponse({"error": f"Chat failed: {exc}"}, status_code=500)


# Initialize DuckDB on import
get_conn()


if __name__ == "__main__":
    # Streamable HTTP MCP at http://127.0.0.1:8000/mcp
    # Standalone HTML UI at http://127.0.0.1:8000/
    mcp.run(transport="http", host="127.0.0.1", port=8000, path="/mcp")
