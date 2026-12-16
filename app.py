import atexit
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

# ---------- Prometheus ----------
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram
from live_data import (
    get_mandi_price_snapshot,
    get_weather_forecast,
    live_config_status,
)
from language_policy import detect_answer_language, is_hinglish_language, normalise_answer_language
from ocr_utils import check_ocr_dependencies
from query_utils import canonical_for_routing
from rag_chain import RAGChain
from workflow_graph import WorkflowGraphRuntime, canonical_conversation_id, create_workflow_runtime
from workflow_models import (
    AnswerKind,
    GraphState,
    IntentName,
    QueryGraphRequest,
    TaskTransition,
    WorkflowSlots,
    WorkflowStatus,
)
from workflow_registry import build_routing_decision, get_intent_spec


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("krishinyay.app")

# ---------- Custom Prometheus Metrics ----------
# ---------- Custom Prometheus Metrics ----------

REQUEST_COUNTER = Counter(
    "krishinyay_requests_total",
    "Total requests received by the query endpoint",
)

QUERY_COUNTER = Counter(
    "krishinyay_queries_total",
    "Total farmer queries processed",
)

RAG_COUNTER = Counter(
    "krishinyay_rag_queries_total",
    "Queries routed to the RAG workflow",
)

LIVE_COUNTER = Counter(
    "krishinyay_live_queries_total",
    "Queries routed to live APIs",
)

GEMINI_COUNTER = Counter(
    "krishinyay_gemini_calls_total",
    "Generation calls made using Gemini",
)

QUERY_LATENCY = Histogram(
    "krishinyay_query_latency_seconds",
    "Time spent processing farmer queries",
)
QUERY_RATE_LIMIT_MAX_REQUESTS = 15
QUERY_RATE_LIMIT_WINDOW_SECONDS = 6 * 60 * 60
SESSION_COOKIE_NAME = "krishinyay_session"
GENERIC_QUERY_ERROR = "The assistant could not process the request right now. Please try again later."
GENERIC_GENERATION_ERROR = "Answer generation is temporarily unavailable; showing a source-grounded fallback."
RATE_LIMIT_DETAIL = "Rate limit reached. Please try again after the 6-hour window resets."
SECRET_ENV_NAMES = [
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "DATA_GOV_IN_API_KEY",
    "AGMARKNET_API_KEY",
    "LIVE_INGEST_TOKEN",
]
_RATE_LIMITS: dict[str, dict[str, Any]] = {}
_RATE_LIMIT_LOCK = threading.Lock()

app = FastAPI(
    title="KrishiNyay AI",
    description="Source-grounded RAG assistant for Indian agriculture schemes.",
    version="0.4.0",
)
# ---------- Enable Prometheus Metrics ----------
Instrumentator().instrument(app).expose(app)

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled request failure: %s", sanitize_exception_message(exc))
    return JSONResponse(status_code=500, content={"detail": GENERIC_QUERY_ERROR})


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def demo_public_enabled() -> bool:
    return env_flag("DEMO_PUBLIC")


def configured_path_label(name: str, default: str) -> str:
    return os.environ.get(name, default).strip() or default


def sanitize_exception_message(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    message = re.sub(
        r"([?&]?(?:api-key|api_key|key|token|access_token)=)[^&\s]+",
        r"\1[redacted]",
        message,
        flags=re.IGNORECASE,
    )
    for secret_name in SECRET_ENV_NAMES:
        secret_value = os.environ.get(secret_name, "").strip()
        if secret_value:
            message = message.replace(secret_value, "[redacted]")
    if len(message) > 220:
        message = message[:217].rstrip() + "..."
    return message


def _client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        return forwarded_for.split(",", 1)[0].strip()[:128]
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip[:128]
    if request.client and request.client.host:
        return request.client.host[:128]
    return ""


def _hash_identifier(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _session_id(request: Request, response: Response) -> str:
    existing = request.cookies.get(SESSION_COOKIE_NAME, "")
    if re.fullmatch(r"[a-f0-9]{32}", existing):
        return existing

    created = secrets.token_hex(16)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        created,
        max_age=QUERY_RATE_LIMIT_WINDOW_SECONDS,
        httponly=True,
        secure=demo_public_enabled(),
        samesite="lax",
    )
    return created


def _active_bucket(identifier: str, now: float) -> dict[str, Any]:
    bucket = _RATE_LIMITS.get(identifier)
    if not bucket or now >= float(bucket["reset_at"]):
        bucket = {"count": 0, "reset_at": now + QUERY_RATE_LIMIT_WINDOW_SECONDS}
        _RATE_LIMITS[identifier] = bucket
    return bucket


def enforce_query_rate_limit(request: Request, response: Response) -> str:
    session_id = _session_id(request, response)
    identifiers = [f"session:{session_id}"]
    ip = _client_ip(request)
    if ip:
        identifiers.append(f"ip:{_hash_identifier(ip)}")

    now = time.time()
    with _RATE_LIMIT_LOCK:
        expired = [
            key for key, bucket in _RATE_LIMITS.items()
            if now >= float(bucket["reset_at"])
        ]
        for key in expired:
            del _RATE_LIMITS[key]

        blocked_reset_at = 0.0
        buckets = []
        for identifier in identifiers:
            bucket = _active_bucket(identifier, now)
            buckets.append(bucket)
            if int(bucket["count"]) >= QUERY_RATE_LIMIT_MAX_REQUESTS:
                blocked_reset_at = max(blocked_reset_at, float(bucket["reset_at"]))

        if blocked_reset_at:
            retry_after = max(1, int(blocked_reset_at - now))
            raise HTTPException(
                status_code=429,
                detail=RATE_LIMIT_DETAIL,
                headers={"Retry-After": str(retry_after)},
            )

        for bucket in buckets:
            bucket["count"] = int(bucket["count"]) + 1
    return session_id


def reset_query_rate_limits() -> None:
    with _RATE_LIMIT_LOCK:
        _RATE_LIMITS.clear()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    conversation_id: Optional[str] = Field(default=None, min_length=1, max_length=200)
    workflow_context: Optional[dict[str, Any]] = Field(
        default=None,
        deprecated=True,
        description="Deprecated and ignored; workflow state is owned by the server checkpoint.",
    )
    category: Optional[str] = Field(default=None, min_length=1, max_length=80)
    state: Optional[str] = Field(default=None, min_length=1, max_length=80)
    location: Optional[str] = Field(default=None, min_length=1, max_length=120)
    commodity: Optional[str] = Field(default=None, min_length=1, max_length=80)
    district: Optional[str] = Field(default=None, min_length=1, max_length=100)
    market: Optional[str] = Field(default=None, min_length=1, max_length=120)
    scheme: Optional[str] = Field(default=None, min_length=1, max_length=120)
    crop: Optional[str] = Field(default=None, min_length=1, max_length=80)
    season: Optional[str] = Field(default=None, min_length=1, max_length=40)
    n_results: int = Field(default=4, ge=1, le=8)

    @field_validator(
        "conversation_id",
        "category",
        "state",
        "location",
        "commodity",
        "district",
        "market",
        "scheme",
        "crop",
        "season",
        mode="before",
    )
    @classmethod
    def validate_optional_text(cls, value: Any) -> Any:
        if value is None or not isinstance(value, str):
            return value
        cleaned = re.sub(r"\s+", " ", value).strip()
        if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
            raise ValueError("field contains control characters")
        return cleaned


class IngestRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=140)
    text: str = Field(..., min_length=40)
    url: str = ""
    category: str = "scheme"
    state: str = "central"
    doc_type: str = "User Document"


class IngestResponse(BaseModel):
    status: str
    doc_id: str
    chunks_added: int


PHASE_STATUS = [
    {
        "phase": "Phase 0",
        "title": "Repo hygiene and MiniLM baseline",
        "status": "completed",
        "summary": "Clean baseline with MiniLM-first retrieval, slim requirements, and ignored generated artifacts.",
    },
    {
        "phase": "Phase 1",
        "title": "Manual official PDF ingestion",
        "status": "completed",
        "summary": "Manifest-based ingestion for curated government PDFs with validation and rebuild workflow.",
    },
    {
        "phase": "Phase 2",
        "title": "Retrieval and routing stability",
        "status": "completed",
        "summary": "Query normalization, dynamic routing for live data, richer health metadata, and smoke validation.",
    },
    {
        "phase": "Phase 3",
        "title": "FastAPI and frontend demo polish",
        "status": "completed",
        "summary": "Demo-ready UI states, route transparency, optional motion assets, and deployment guidance.",
    },
    {
        "phase": "Phase 4",
        "title": "Farmer-facing evaluation set",
        "status": "completed",
        "summary": "100 realistic farmer questions with route, source-type, topic, and language validation.",
    },
    {
        "phase": "Phase 5",
        "title": "Retrieval quality upgrades",
        "status": "completed",
        "summary": "Hybrid MiniLM plus lexical retrieval, score fusion, and richer top-k validation metrics.",
    },
    {
        "phase": "Phase 6",
        "title": "OCR for scanned PDFs",
        "status": "completed",
        "summary": "Tesseract OCR path for scanned pages in manual official PDF ingestion, with image-PDF validation.",
    },
    {
        "phase": "Phase 7",
        "title": "Live mandi and weather APIs",
        "status": "completed",
        "summary": "Dynamic router fetches weather forecasts and optionally Agmarknet mandi prices, with safe portal fallback.",
    },
    {
        "phase": "Phase 8",
        "title": "Guarded workflow graph",
        "status": "completed",
        "summary": "Turn-level language policy, intent/slot planning, allowlisted tool routing, evidence verification, and LLM synthesis.",
    },
    {
        "phase": "Phase 9",
        "title": "Quality hardening",
        "status": "baseline complete",
        "summary": "Expanded 250-case eval coverage plus stricter source, state, scheme, legal, and dynamic-route guardrails.",
    },
    {
        "phase": "Phase 10",
        "title": "Answer and workflow reliability",
        "status": "baseline complete",
        "summary": "Answer-quality validation checks language, evidence metadata, source grounding, and follow-up behavior.",
    },
    {
        "phase": "Phase 11",
        "title": "Field UX polish",
        "status": "baseline complete",
        "summary": "Frontend exposes guarded workflow trace, field-message preview, and mobile-first chat refinements.",
    },
    {
        "phase": "Phase 12",
        "title": "Production readiness",
        "status": "baseline complete",
        "summary": "Structured query logs, readiness metadata, setup checks, and one-command regression suite.",
    },
]

REMAINING_WORK = [
    "Install Indic Tesseract language packs before strict Hindi/Marathi/Punjabi OCR validation.",
    "Add real scanned official Indic PDFs to the OCR fixture set when available.",
    "Evaluate reranking only if expanded retrieval misses show a measurable need.",
    "Add voice or WhatsApp channels only after text workflow quality remains stable.",
]

RECENT_CAPABILITIES = [
    {
        "phase": "Phase 4",
        "title": "Farmer eval set",
        "metric": "250 questions",
        "summary": "Hindi, Hinglish, English, and regional-romanized farmer questions validate routes, topics, language coverage, and source types.",
    },
    {
        "phase": "Phase 5",
        "title": "Hybrid retrieval",
        "metric": "93% top-1 / 99% top-3",
        "summary": "MiniLM remains primary while lexical boosts improve source selection without measured hybrid regressions.",
    },
    {
        "phase": "Phase 6",
        "title": "OCR ingestion",
        "metric": "Tesseract path",
        "summary": "Scanned official PDF pages can be rendered and OCR'd before entering the trusted manual ingestion pipeline.",
    },
    {
        "phase": "Generation",
        "title": "Local Ollama answers",
        "metric": "llama3.1:8b",
        "summary": "Retrieved chunks can now be synthesized locally, with explicit fallback metadata if local generation fails.",
    },
    {
        "phase": "Phase 7",
        "title": "Live data routing",
        "metric": "Weather live / mandi key-gated",
        "summary": "Weather uses live forecasts; mandi prices use Agmarknet when configured and otherwise return safe official-portal fallback.",
    },
    {
        "phase": "Roadmap Phase 1",
        "title": "Evidence-first LangGraph",
        "metric": "50/50 held-out · 28/28 graph",
        "summary": "Typed routing, server-owned SQLite state, evidence-before-generation, deterministic live answers, citations, claim checks, and node traces are enforced in code.",
    },
    {
        "phase": "Roadmap Phase 2",
        "title": "Farmer-first frontend",
        "metric": "Hinglish-first · mobile-first",
        "summary": "Chat is the default surface, citations and live freshness stay close to each answer, and detailed architecture is consolidated on one secondary Technical/About page.",
    },
    {
        "phase": "Roadmap Phase 3",
        "title": "Public Render deployment",
        "metric": "Render · Gemini",
        "summary": "The native Python deployment keeps public ingest disabled, stores the Gemini key only on the backend, and retains the local Uvicorn path as a fallback.",
    },
]

VALIDATION_GATES = [
    {
        "name": "Phase 2 farmer-first frontend",
        "command": "validate_phase2_frontend.py",
        "result": "Bilingual IA, safe DOM rendering, conversation deletion, public ingest hiding, responsive layout, and accessibility contracts passed",
    },
    {
        "name": "Phase 1 typed foundations",
        "command": "validate_phase1_foundations.py",
        "result": "Strict models, registry, serialization, and trust-boundary checks passed",
    },
    {
        "name": "Phase 1 held-out policy",
        "command": "validate_phase1_evidence_workflow.py",
        "result": "50/50 routing, state, evidence, citation, failure, and injection cases passed",
    },
    {
        "name": "Phase 1 graph and SQLite",
        "command": "validate_phase1_graph.py",
        "result": "28/28 topology, restart, isolation, trace, cancel, and serializer checks passed",
    },
    {
        "name": "Farmer eval dataset",
        "command": "validate_farmer_eval.py",
        "result": "250 items valid",
    },
    {
        "name": "Farmer eval spot-check",
        "command": "validate_farmer_eval.py --spot-check",
        "result": "21 router/retriever checks passed",
    },
    {
        "name": "Hybrid retrieval gate",
        "command": "validate_phase5_retrieval.py",
        "result": "93% static top-1, 99% static top-3, 0 hybrid regressions",
    },
    {
        "name": "OCR pipeline",
        "command": "validate_ocr_pipeline.py",
        "result": "Image-PDF OCR path validated",
    },
    {
        "name": "Local generation",
        "command": "validate_generation.py --provider ollama",
        "result": "3/3 Ollama generation cases passed",
    },
    {
        "name": "Live data",
        "command": "validate_phase7_live.py",
        "result": "Mandi/weather metadata and safe fallbacks passed",
    },
    {
        "name": "Workflow gate",
        "command": "validate_phase8_workflows.py",
        "result": "Intent, slot filling, clarification, and follow-up routing passed",
    },
    {
        "name": "Answer quality",
        "command": "validate_answer_quality.py",
        "result": "Language, evidence, source, and follow-up quality checks passed",
    },
    {
        "name": "Security and use-case validation",
        "command": "validate_security_usecases.py",
        "result": "Secret redaction, public locks, route guardrails, and input validation passed",
    },
    {
        "name": "Setup readiness",
        "command": "validate_setup_readiness.py",
        "result": "Required local dependencies checked with clear optional setup warnings",
    },
    {
        "name": "Public demo readiness",
        "command": "validate_public_demo.py",
        "result": "Packaged Chroma index, public ingest lock, static RAG, and workflow follow-up checked",
    },
    {
        "name": "Full regression suite",
        "command": "run_regression_suite.py",
        "result": "Runs all local regression gates in one command",
    },
    {
        "name": "Corpus smoke",
        "command": "validate_corpus.py",
        "result": "15/15 checks passed",
    },
]

API_KEY_GUIDE = {
    "title": "Mandi API key setup",
    "provider": "Data.gov.in / Open Government Data Platform India",
    "steps": [
        "Create or sign in to data.gov.in using Login/Register.",
        "Open the user dashboard/profile and copy the API key.",
        "Set it only as a backend environment secret named DATA_GOV_IN_API_KEY or AGMARKNET_API_KEY.",
        "Restart the FastAPI backend and confirm /health shows mandi_api_configured=true.",
    ],
    "env": "DATA_GOV_IN_API_KEY or AGMARKNET_API_KEY",
    "note": "Weather does not need a key. PM-KISAN status remains a portal route because it is farmer-specific.",
}

PUBLIC_DEMO_FLOW = [
    "Open Chat and show the farmer-first prompt buttons.",
    "Ask a PM-KISAN amount question and show official-source RAG evidence.",
    "Ask a mandi-price question and show live data or safe official-portal fallback.",
    "Ask 'Kal baarish hogi kya, spraying karu?' and provide Jaipur when asked.",
    "Open Technical/About to show MiniLM, Chroma, LangGraph, Gemini, and validation readiness.",
]

DEMO_QUESTIONS = [
    {
        "label": "PM-KISAN amount",
        "question": "PM-KISAN mein kitne paise milte hain aur kab?",
        "kind": "rag",
    },
    {
        "label": "PMFBY claim",
        "question": "How do I claim PMFBY crop insurance after flood damage?",
        "kind": "rag",
    },
    {
        "label": "Live status",
        "question": "Mera PM-KISAN beneficiary status kya hai?",
        "kind": "dynamic_router",
    },
    {
        "label": "Mandi price",
        "question": "Aaj soybean ka mandi bhav kya hai?",
        "kind": "dynamic_router",
    },
    {
        "label": "Weather advisory",
        "question": "Kal baarish hogi kya, spraying karu?",
        "kind": "dynamic_router",
    },
    {
        "label": "Legal rights",
        "question": "Land acquisition mein farmer ke rights kya hain?",
        "kind": "rag",
    },
]

MOTION_SLOTS = [
    {
        "slot": "hero",
        "label": "Farmer AI assistant motion",
        "style": "css_farmer_ai",
    },
    {
        "slot": "rag-flow",
        "label": "RAG pipeline motion",
        "style": "css_pipeline",
    },
    {
        "slot": "router",
        "label": "Dynamic router motion",
        "style": "css_router",
    },
    {
        "slot": "retrieval",
        "label": "Retrieval motion",
        "style": "css_sticky_retrieval",
    },
    {
        "slot": "sources",
        "label": "Sources and citations motion",
        "style": "css_source_stack",
    },
]


def route_system_query(question: str) -> Optional[dict]:
    normalized = canonical_for_routing(question)
    decision = build_routing_decision(question)
    if decision.effective_intent != IntentName.SYSTEM_INFO:
        return None

    chain = get_chain(4)
    stats = chain.store.stats()
    live_status = live_config_status()
    retrieval_mode = stats.get("retrieval_mode", "vector_only")
    embedding_backend = stats.get("embedding_backend", "unknown")
    total_chunks = stats.get("total_chunks", "unknown")
    mandi_status = "configured" if live_status.get("mandi_api_configured") else "not configured"
    asks_about_retrieval = any(
        term in normalized
        for term in [
            "rag",
            "retrieve",
            "retrieval",
            "chunk",
            "chunks",
            "minilm",
            "hybrid retrieval",
            "vector search",
            "chroma",
        ]
    )
    route_reason = "system_retrieval_info" if asks_about_retrieval else "system_model_info"
    answer = (
        "For RAG retrieval, KrishiNyay first classifies the question. Static scheme, legal, credit, and crop questions go to the stored document index; live weather/mandi/status questions go to guarded tools instead. "
        f"For static RAG, the query is normalized, embedded with {embedding_backend}, searched against Chroma, then boosted with {retrieval_mode} scoring over {total_chunks} indexed chunks. "
        "The top retrieved government-source chunks are verified for route/source relevance and passed to the configured LLM for a concise farmer-facing answer. "
        f"Answer generation is currently configured as {chain.llm_provider}."
        if asks_about_retrieval
        else (
            "This is KrishiNyay AI. Retrieval uses "
            f"{embedding_backend} embeddings with {retrieval_mode} over {total_chunks} indexed chunks. "
            f"Answer generation is currently configured as {chain.llm_provider}. "
            "Local demos can use Ollama with llama3.1:8b; public hosted demos should use Gemini. "
            f"Weather uses {live_status.get('weather_provider', 'the configured weather provider')}; "
            f"mandi prices use {live_status.get('mandi_provider', 'the configured mandi provider')} "
            f"when the API key is {mandi_status}."
        )
    )

    return {
        "mode": "system_info",
        "route": "system_info",
        "route_reason": route_reason,
        "answer": answer,
        "sources": [
            {
                "display": "KrishiNyay runtime configuration",
                "url": "",
                "similarity": None,
                "category": "system",
                "state": "local",
                "source": "runtime_metadata",
                "doc_type": "System Metadata",
                "text": "Runtime metadata from the local FastAPI configuration, retrieval store, and live-data settings.",
            }
        ],
        "llm_provider": chain.llm_provider,
    }


def route_dynamic_query(
    question: str,
    *,
    state: Optional[str] = None,
    location: Optional[str] = None,
    commodity: Optional[str] = None,
    district: Optional[str] = None,
    market: Optional[str] = None,
    answer_language: Optional[str] = None,
) -> Optional[dict]:
    resolved_answer_language = normalise_answer_language(answer_language) or detect_answer_language(question)
    farmer_hindi = is_hinglish_language(resolved_answer_language)
    decision = build_routing_decision(
        question,
        hints=WorkflowSlots(
            state=state,
            location=location,
            commodity=commodity,
            district=district,
            market=market,
        ),
    )

    if decision.effective_intent == IntentName.PMKISAN_STATUS:
        answer = (
            "Yeh live, farmer-specific information hai, isliye main static documents se "
            "status guess nahi karunga. Aadhaar, registration number, ya mobile details ke "
            "saath official PM-KISAN Beneficiary Status page check karein: "
            "https://pmkisan.gov.in/BeneficiaryStatus_New.aspx"
            if farmer_hindi
            else (
                "This is live, farmer-specific information, so I should not answer it "
                "from the static knowledge base. Please check the official PM-KISAN "
                "Beneficiary Status page with your Aadhaar, registration number, or "
                "mobile details: https://pmkisan.gov.in/BeneficiaryStatus_New.aspx"
            )
        )
        return {
            "mode": "dynamic_router",
            "route": "dynamic_router",
            "route_reason": "pmkisan_live_status",
            "answer": answer,
            "answer_language": resolved_answer_language,
            "sources": [
                {
                    "display": "PM-KISAN Beneficiary Status",
                    "url": "https://pmkisan.gov.in/BeneficiaryStatus_New.aspx",
                    "similarity": None,
                    "category": "live_status",
                    "state": "central",
                    "source": "official_portal",
                    "doc_type": "Live Portal",
                    "text": "Live beneficiary status must be checked on the official PM-KISAN portal.",
                }
            ],
        }

    if decision.effective_intent == IntentName.MANDI_PRICE:
        return get_mandi_price_snapshot(
            question,
            commodity=commodity,
            state=state,
            district=district,
            market=market,
            answer_language=resolved_answer_language,
        )

    if decision.effective_intent == IntentName.WEATHER:
        return get_weather_forecast(
            question,
            location=location,
            state=state,
            answer_language=resolved_answer_language,
        )

    return None

@lru_cache(maxsize=8)
def get_chain(n_results: int) -> RAGChain:
    return RAGChain(n_results=n_results)


def track_generation_call(chain: RAGChain) -> None:
    """Increment the Gemini metric only when Gemini is the active provider."""
    if chain.llm_provider == "gemini":
        GEMINI_COUNTER.inc()
@lru_cache(maxsize=1)
def get_workflow_runtime() -> WorkflowGraphRuntime:
    """Return the process-local graph runtime backed by a safe SQLite checkpoint."""

    db_path: Optional[Path] = None
    if demo_public_enabled() and not os.environ.get("WORKFLOW_DB_PATH", "").strip():
        db_path = Path(tempfile.gettempdir()) / "krishinyay_workflow_checkpoints.sqlite3"
    # Resolve get_chain at node execution time so tests and local diagnostics
    # can safely provide a deterministic chain without rebuilding the graph.
    return create_workflow_runtime(lambda: get_chain(4), db_path=db_path)


def close_workflow_runtime() -> None:
    if get_workflow_runtime.cache_info().currsize:
        get_workflow_runtime().close()


atexit.register(close_workflow_runtime)


def infer_doc_type(source: dict) -> str:
    if source.get("doc_type") == "System Metadata":
        return "System Metadata"
    text = " ".join(
        str(source.get(key, "")) for key in ["display", "source", "url", "category", "doc_type"]
    ).lower()
    if "faq" in text:
        return "FAQ"
    if "guideline" in text or "pdf" in text:
        return "Guidelines"
    if "live" in text or "portal" in text:
        return "Live Portal"
    if "state" in text or source.get("state") not in ("", "central", None):
        return "State Scheme"
    return source.get("doc_type") or "Scheme"


def enrich_sources(sources: list[dict]) -> list[dict]:
    enriched = []
    for source in sources:
        item = dict(source)
        item["doc_type"] = infer_doc_type(item)
        if item.get("text"):
            item["text"] = item["text"][:900]
        enriched.append(item)
    return enriched


def split_live_document(text: str, chunk_size: int = 650, overlap: int = 80) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        boundary = cleaned.rfind(". ", start, end)
        if boundary > start + 180:
            end = boundary + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def setup_readiness(chain: RAGChain, live_status: dict[str, Any]) -> dict[str, Any]:
    ocr = check_ocr_dependencies()
    languages = set(ocr.get("tesseract_languages") or [])
    stats = chain.store.stats()
    public_mode = demo_public_enabled()
    configured_provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower() or "auto"
    required_paths = {
        "eval_dataset": (ROOT / "eval" / "farmer_questions.jsonl").exists(),
        "web_ui": (WEB_DIR / "index.html").exists(),
        "frontend_js": (WEB_DIR / "app.js").exists(),
        "frontend_css": (WEB_DIR / "styles.css").exists(),
        "sample_data": (ROOT / "sample_data").exists(),
    }
    public_paths = {
        "demo_chroma": (ROOT / configured_path_label("CHROMA_PATH", "chroma_db")).exists(),
        "demo_chunks": (ROOT / configured_path_label("CHUNKS_DIR", "data/chunks") / "all_chunks.jsonl").exists(),
    }
    public_demo_ready = (
        public_mode
        and stats.get("total_chunks") == 1748
        and stats.get("lexical_chunks") == 1748
        and stats.get("embedding_dim") == 384
        and chain.llm_provider == "gemini"
        and not live_ingest_enabled()
        and all(public_paths.values())
    )
    return {
        "phase": "Roadmap Phase 3",
        "demo_public": public_mode,
        "public_demo_ready": public_demo_ready,
        "configured_llm_provider": configured_provider,
        "ollama_generation_ready": chain.llm_provider.startswith("ollama:"),
        "gemini_generation_ready": chain.llm_provider == "gemini",
        "llm_provider": chain.llm_provider,
        "chroma_path": stats.get("chroma_path"),
        "chroma_runtime_path": stats.get("chroma_runtime_path"),
        "chunks_dir": stats.get("chunks_dir"),
        "ocr_ready": bool(ocr.get("available")),
        "ocr_engine": ocr.get("engine") or "",
        "ocr_languages": sorted(languages),
        "indic_ocr_ready": {"hin", "mar", "pan"}.issubset(languages),
        "mandi_api_configured": bool(live_status.get("mandi_api_configured")),
        "weather_api_configured": bool(live_status.get("weather_api_configured")),
        "live_ingest_enabled": live_ingest_enabled(),
        "live_ingest_requires_token": bool(os.environ.get("LIVE_INGEST_TOKEN", "").strip()),
        "required_paths": required_paths,
        "required_paths_ready": all(required_paths.values()),
        "public_paths": public_paths,
        "public_paths_ready": all(public_paths.values()),
        "notes": [
            "Fine-tuning is intentionally not part of the active roadmap.",
            "Install tesseract-lang before strict Indic OCR validation.",
            "Set DATA_GOV_IN_API_KEY or AGMARKNET_API_KEY for live mandi prices.",
            "Set LLM_PROVIDER=gemini and GEMINI_API_KEY for the hosted public demo.",
            "Set ENABLE_LIVE_INGEST=true only for trusted demo/admin environments.",
        ],
    }


def live_ingest_enabled() -> bool:
    if demo_public_enabled():
        return False
    return env_flag("ENABLE_LIVE_INGEST")


def verify_live_ingest_access(token: Optional[str]) -> None:
    if demo_public_enabled():
        raise HTTPException(
            status_code=403,
            detail="Live ingest is disabled in public demo mode.",
        )
    if not live_ingest_enabled():
        raise HTTPException(
            status_code=403,
            detail="Live ingest is disabled. Set ENABLE_LIVE_INGEST=true only in a trusted demo/admin environment.",
        )
    expected_token = os.environ.get("LIVE_INGEST_TOKEN", "").strip()
    if expected_token and token != expected_token:
        raise HTTPException(status_code=403, detail="Invalid or missing live ingest token.")


def source_type_summary(sources: list[dict[str, Any]]) -> list[str]:
    values = []
    for source in sources:
        value = source.get("doc_type") or source.get("category") or source.get("source") or "source"
        if value not in values:
            values.append(str(value))
    return values


def finalize_query_response(response: dict[str, Any], started_at: float) -> dict[str, Any]:
    sources = response.get("sources") or []
    if response.get("generation_error"):
        response["generation_error"] = GENERIC_GENERATION_ERROR
    response["latency_ms"] = round((time.perf_counter() - started_at) * 1000, 1)
    response["source_count"] = len(sources)
    response["source_types"] = source_type_summary(sources)

    log.info(
        "query_event %s",
        json.dumps(
            {
                "route": response.get("route"),
                "intent": response.get("intent"),
                "answer_language": response.get("answer_language"),
                "answer_kind": response.get("answer_kind"),
                "tool_used": response.get("tool_used"),
                "llm_provider": response.get("llm_provider"),
                "generation_status": response.get("generation_status"),
                "evidence_verified": response.get("evidence_verified"),
                "source_count": response.get("source_count"),
                "source_types": response.get("source_types"),
                "latency_ms": response.get("latency_ms"),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
    )
    return response


@app.get("/health")
def health():
    try:
        chain = get_chain(4)
        get_workflow_runtime()
        stats = chain.store.stats()
        live_status = live_config_status()
        readiness = setup_readiness(chain, live_status)
        return {
            "status": "ok",
            "app": "KrishiNyay AI",
            "total_chunks": stats["total_chunks"],
            "collection": stats["collection"],
            "embedding_backend": stats["embedding_backend"],
            "embedding_dim": stats.get("embedding_dim"),
            "llm_provider": chain.llm_provider,
            "retrieval_mode": stats.get("retrieval_mode", "vector_only"),
            "lexical_chunks": stats.get("lexical_chunks", 0),
            "chroma_path": stats.get("chroma_path"),
            "chroma_runtime_path": stats.get("chroma_runtime_path"),
            "chunks_dir": stats.get("chunks_dir"),
            "dynamic_router": "enabled",
            "live_data": live_status,
            "phase": "Roadmap Phase 3",
            "workflow": "enabled",
            "workflow_checkpoint": "local_sqlite",
            "workflow_schema_version": "1.0",
            "quality_hardening": "enabled",
            "fine_tuning": "not_required",
            "readiness": readiness,
            "demo_public": demo_public_enabled(),
            "public_demo_ready": readiness.get("public_demo_ready", False),
            "demo_ready": readiness.get("public_demo_ready", True) if demo_public_enabled() else True,
        }
    except Exception as exc:
        log.error("Health check failed: %s", sanitize_exception_message(exc))
        raise HTTPException(status_code=503, detail="Backend readiness is temporarily unavailable.") from exc


@app.get("/demo-config")
def demo_config():
    return {
        "app": "KrishiNyay AI",
        "phase_status": PHASE_STATUS,
        "recent_capabilities": RECENT_CAPABILITIES,
        "validation_gates": VALIDATION_GATES,
        "api_key_guide": API_KEY_GUIDE,
        "remaining_work": REMAINING_WORK,
        "demo_questions": DEMO_QUESTIONS,
        "public_demo": demo_public_enabled(),
        "demo_hosting": "render",
        "recommended_demo_flow": PUBLIC_DEMO_FLOW,
        "public_safety_notice": (
            "Public demo mode is read-only. It uses official/public sources, "
            "keeps live ingest disabled, and should be verified against official portals."
        ),
        "motion_slots": MOTION_SLOTS,
        "media_note": (
            "The homepage uses lightweight CSS/HTML motion UI. Reference MP4s "
            "stay out of the app bundle unless deliberately converted into assets later."
        ),
    }


def _graph_conversation_id(value: Optional[str], session_id: str) -> UUID:
    """Scope legacy labels to the browser session while accepting native UUIDs."""

    if value:
        cleaned = value.strip()
        try:
            return UUID(cleaned)
        except ValueError:
            scoped = _hash_identifier(f"{session_id}:{cleaned}")
            return canonical_conversation_id(f"session:{scoped}")
    return canonical_conversation_id(f"session:{_hash_identifier(session_id)}")


def _legacy_intent_label(state: GraphState) -> str:
    """Keep the existing frontend label while exposing the precise typed intent."""

    if state.effective_intent.value == "scheme_eligibility" and state.status == WorkflowStatus.AWAITING_INPUT:
        return "eligibility"
    if state.effective_intent.value in {
        "scheme_eligibility",
        "static_scheme",
        "credit",
        "insurance",
        "legal_rights",
    }:
        return "static_rag"
    return state.effective_intent.value


def _legacy_source_payload(state: GraphState) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for item in state.evidence:
        sources.append({
            "evidence_id": item.evidence_id,
            "id": item.chunk_id,
            "chunk_id": item.chunk_id,
            "doc_id": item.doc_id,
            "display": item.display_name,
            "url": item.source_url,
            "similarity": item.combined_score,
            "vector_score": item.vector_score,
            "lexical_score": item.lexical_score,
            "hybrid_score": item.combined_score,
            "category": item.category,
            "state": item.jurisdiction,
            "source": item.source_type,
            "doc_type": (
                "System Metadata"
                if item.source_type == "runtime_metadata"
                else item.source_type
            ),
            "page": item.page,
            "section": item.section,
            "index_build_id": item.index_build_id,
            "text": item.excerpt[:900],
        })
    return enrich_sources(sources)


def graph_state_response(state: GraphState) -> dict[str, Any]:
    """Adapt typed graph state to the stable frontend JSON plus Phase 1 fields."""

    sources = _legacy_source_payload(state)
    answer = state.final_answer
    route = state.selected_route.value
    answer_kind = answer.answer_kind.value if answer is not None else AnswerKind.ERROR.value
    tool = state.tool_result
    completed = state.status == WorkflowStatus.COMPLETE
    tool_verified = tool is not None and tool.status.value == "success" and tool.freshness_status.value == "fresh"
    evidence_verified = bool(sources) and completed
    if route == "dynamic_router":
        evidence_verified = evidence_verified and tool_verified
        if state.effective_intent.value == "pmkisan_status" and completed and sources:
            # The portal handoff is grounded; the farmer-specific status itself
            # remains deliberately unverified until the farmer uses the portal.
            evidence_verified = True

    spec = get_intent_spec(state.effective_intent)
    expected_categories = list(spec.expected_evidence_categories)
    category_match = not expected_categories or any(
        source.get("category") in expected_categories for source in sources
    )
    if state.status == WorkflowStatus.AWAITING_INPUT:
        verifier_status = "needs_more_input"
    elif tool is not None and tool.status.value == "unavailable":
        verifier_status = "unavailable"
    elif tool is not None and (tool.error_code == "stale" or tool.freshness_status.value == "stale"):
        verifier_status = "stale"
    else:
        verifier_status = "passed" if evidence_verified and category_match else "failed"

    if state.task_transition == TaskTransition.CONTINUE:
        workflow_state = "resumed"
    elif state.task_transition == TaskTransition.SWITCH:
        workflow_state = "switched"
    elif state.task_transition == TaskTransition.CANCEL:
        workflow_state = "cancelled"
    elif state.status == WorkflowStatus.AWAITING_INPUT:
        workflow_state = "awaiting_input"
    else:
        workflow_state = state.status.value

    if route == "system_info":
        normalized = canonical_for_routing(state.question)
        route_reason = (
            "system_retrieval_info"
            if any(term in normalized for term in ("rag", "retrieve", "retrieval", "chunk", "vector", "lexical", "embedding"))
            else "system_model_info"
        )
    elif state.missing_fields:
        route_reason = "missing_required_input"
    else:
        route_reason = f"{state.task_transition.value}:{state.effective_intent.value}"

    generation_error = None
    if any("generation" in error.code for error in state.errors):
        generation_error = GENERIC_GENERATION_ERROR
    if route == "rag":
        provider = get_chain(4).llm_provider
        generation_status = (
            "template_fallback"
            if provider == "template" and answer_kind == AnswerKind.GENERATED.value
            else "generated"
            if answer_kind == AnswerKind.GENERATED.value
            else "claim_validation_fallback"
        )
    elif route == "dynamic_router":
        provider = "router"
        generation_status = (
            "portal_handoff"
            if state.effective_intent.value == "pmkisan_status" and completed
            else "router_direct"
            if tool_verified
            else "tool_unavailable"
        )
    else:
        provider = "workflow"
        generation_status = "router_direct"

    tool_used = None
    if route != "workflow":
        tool_used = tool.tool_name if tool is not None else spec.allowed_tool

    payload: dict[str, Any] = {
        "schema_version": state.schema_version,
        "conversation_id": str(state.conversation_id),
        "turn_id": str(state.turn_id),
        "question": state.question,
        "answer": answer.summary if answer is not None else GENERIC_QUERY_ERROR,
        "structured_answer": answer.json_dict() if answer is not None else None,
        "citations": [citation.json_dict() for citation in (answer.citations if answer else [])],
        "sources": sources,
        "mode": route,
        "route": route,
        "route_reason": route_reason,
        "intent": _legacy_intent_label(state),
        "effective_intent": state.effective_intent.value,
        "detected_intent": state.detected_intent.value,
        "transition": state.task_transition.value,
        "status": state.status.value,
        "workflow_state": workflow_state,
        "missing_fields": state.missing_fields,
        "filled_slots": state.slots.non_empty(),
        "tool_used": tool_used,
        "answer_kind": answer_kind,
        "answer_language": state.answer_language,
        "workflow_context": {
            "conversation_id": str(state.conversation_id),
            "state_owner": "server",
        },
        "n_chunks": len(sources),
        "llm_provider": provider,
        "generation_status": generation_status,
        "generation_error": generation_error,
        "evidence_verified": evidence_verified and category_match,
        "evidence_verifier": {
            "status": verifier_status,
            "route_match": True,
            "has_sources": bool(sources),
            "expected_category": expected_categories[0] if len(expected_categories) == 1 else expected_categories,
            "category_match": category_match,
            "live_status": tool.status.value if tool is not None else None,
            "reasons": [error.code for error in state.errors],
        },
        "tool_result": tool.json_dict() if tool is not None else None,
        "errors": [error.json_dict() for error in state.errors],
        "node_trace": [event.json_dict() for event in state.node_trace],
    }
    if tool is not None:
        payload.update({
            "live_status": (
                "success"
                if tool_verified
                else "needs_more_input"
                if tool.status.value == "needs_input"
                else tool.error_code or tool.status.value
            ),
            "data_provider": tool.provider,
            "fetched_at": tool.observed_at.isoformat(),
            "live_data": tool.fields,
        })
    return payload


def record_route_metrics(state: GraphState) -> None:
    """Count RAG and live-data turns, and Gemini calls made for RAG answers."""
    route = state.selected_route.value
    if route == "dynamic_router":
        LIVE_COUNTER.inc()
    elif route == "rag":
        RAG_COUNTER.inc()
        track_generation_call(get_chain(4))


@app.post("/query")
@QUERY_LATENCY.time()
def query(payload: QueryRequest, request: Request, response: Response):
    REQUEST_COUNTER.inc()
    QUERY_COUNTER.inc()
    session_id = enforce_query_rate_limit(request, response)
    started_at = time.perf_counter()
    conversation_id = _graph_conversation_id(payload.conversation_id, session_id)
    runtime = get_workflow_runtime()
    prior = runtime.get_state(conversation_id)
    fallback_language = None
    if prior is not None:
        fallback_language = (
            prior.pending_task.answer_language
            if prior.pending_task is not None
            else prior.answer_language
        )
    answer_language = detect_answer_language(payload.question, fallback=fallback_language)
    graph_request = QueryGraphRequest(
        question=payload.question,
        conversation_id=conversation_id,
        state=payload.state,
        location=payload.location,
        commodity=payload.commodity,
        district=payload.district,
        market=payload.market,
        scheme=payload.scheme,
        crop=payload.crop,
        season=payload.season,
        n_results=payload.n_results,
    )
    state = runtime.invoke_state(graph_request, answer_language=answer_language)
    record_route_metrics(state)
    return finalize_query_response(graph_state_response(state), started_at)


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: UUID):
    """Clear one server-owned checkpoint thread using its unguessable UUID."""

    deleted = get_workflow_runtime().delete_conversation(conversation_id)
    return {"status": "deleted" if deleted else "not_found", "conversation_id": str(conversation_id)}

    return finalize_query_response(rag_result, started_at)

@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest, x_ingest_token: Optional[str] = Header(default=None)):
    verify_live_ingest_access(x_ingest_token)
    try:
        chain = get_chain(4)
        chunks = split_live_document(payload.text)
        digest = hashlib.sha1(f"{payload.title}:{payload.text}".encode("utf-8")).hexdigest()[:10]
        doc_id = f"live_{digest}"
        ids = [f"{doc_id}_c{i}" for i in range(len(chunks))]
        embeddings = [chain.store.embed_fn(chunk) for chunk in chunks]
        metadatas = [
            {
                "doc_id": doc_id,
                "source": "live_ingest",
                "display": payload.title,
                "url": payload.url,
                "category": payload.category,
                "state": payload.state,
                "priority": "live",
                "language": "mixed",
                "chunk_idx": str(i),
                "doc_type": payload.doc_type,
            }
            for i in range(len(chunks))
        ]
        chain.store.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        live_records = []
        for chunk_id, chunk, metadata in zip(ids, chunks, metadatas):
            searchable = " ".join(
                str(metadata.get(key, ""))
                for key in ["display", "source", "category", "state", "language", "doc_type"]
            )
            searchable = f"{chunk} {searchable}"
            live_records.append({
                "id": chunk_id,
                "text": chunk,
                "source": metadata["source"],
                "display": metadata["display"],
                "url": metadata["url"],
                "category": metadata["category"],
                "state": metadata["state"],
                "priority": metadata["priority"],
                "tokens": chain.store._tokenize(searchable),
            })
        if hasattr(chain.store, "chunk_records"):
            live_ids = set(ids)
            chain.store.chunk_records = [
                record for record in chain.store.chunk_records if record.get("id") not in live_ids
            ]
            chain.store.chunk_records.extend(live_records)
        return IngestResponse(status="indexed", doc_id=doc_id, chunks_added=len(chunks))
    except Exception as exc:
        log.error("Live ingest failed: %s", sanitize_exception_message(exc))
        raise HTTPException(status_code=500, detail="Live ingest failed.") from exc


app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/{page_name}")
def page(page_name: str):
    if page_name in {"about", "chat", "knowledge", "ingest", "system"}:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail="Not found")
