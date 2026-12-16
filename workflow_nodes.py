"""Evidence-first workflow nodes for the Phase 1 LangGraph runtime.

The graph owns routing and tool selection.  Retrieved text is treated only as
data: it cannot choose a route or a tool, and static answer generation is not
called until deterministic evidence checks have passed.  Live facts are
formatted directly from typed tool output and are never rewritten by an LLM.

All node updates are JSON-safe so they can be persisted by the SQLite
checkpointer without pickle fallback.
"""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from evidence_policy import (
    validate_static_evidence,
    validate_structured_answer,
    validate_tool_result,
)
from language_policy import detect_answer_language, is_hinglish_language
from live_data import get_mandi_price_snapshot, get_weather_forecast, live_config_status
from workflow_models import (
    AnswerKind,
    AnswerSectionItem,
    Citation,
    EvidenceItem,
    FreshnessStatus,
    GraphState,
    IntentName,
    NodeTraceEvent,
    PendingTask,
    RouteName,
    StructuredAnswer,
    TaskStatus,
    TaskTransition,
    ToolResult,
    ToolStatus,
    TraceStatus,
    WorkflowError,
    WorkflowStatus,
    utc_now,
)
from workflow_registry import (
    build_routing_decision,
    get_intent_spec,
    pending_task_from_decision,
)


log = logging.getLogger("krishinyay.workflow_nodes")

PMKISAN_PORTAL_URL = "https://pmkisan.gov.in/BeneficiaryStatus_New.aspx"
DEFAULT_INDEX_BUILD_ID = "legacy-index"
DEFAULT_EVIDENCE_SCORE = 0.20
CENTRAL_JURISDICTIONS = {"central", "india", "national", "all india", "pan india"}
DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s+\d{4}"
    r")\b",
    flags=re.IGNORECASE,
)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {}


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value or ""))


def _state(value: Any) -> GraphState:
    return value if isinstance(value, GraphState) else GraphState.model_validate(value)


def _clean_text(value: Any, fallback: str, limit: int) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return (text or fallback)[:limit].strip()


def _clean_multiline(value: Any, fallback: str, limit: int = 4000) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(value or ""))
    text = text.strip()
    return (text or fallback)[:limit].strip()


def _safe_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    parsed = urlsplit(text)
    return text[:2048] if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_page(value: Any) -> Optional[int]:
    try:
        page = int(value)
    except (TypeError, ValueError):
        return None
    return page if page >= 1 else None


def _normal(value: Any) -> str:
    return re.sub(r"[\s_-]+", " ", str(value or "").strip().casefold())


def _safe_code(value: Any, fallback: str) -> str:
    code = re.sub(r"[^A-Za-z0-9._:-]+", "_", str(value or "").strip()).strip("_.:-")
    return (code or fallback)[:128]


def _json_value(value: Any) -> Any:
    """Reduce provider output to the JSON value types accepted by ToolResult."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Mapping):
        return {
            _clean_text(key, "field", 120): _json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return _clean_text(value, "", 1000)


def _trace(
    node_name: str,
    started_at: datetime,
    *,
    status: TraceStatus = TraceStatus.COMPLETED,
    summary: str = "",
    error_code: Optional[str] = None,
    produced: Optional[Iterable[str]] = None,
    consumed: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    event = NodeTraceEvent(
        node_name=node_name,
        status=status,
        started_at=started_at,
        completed_at=utc_now(),
        decision_summary=_clean_text(summary, "", 500),
        error_code=_safe_code(error_code, "node_failed") if error_code else None,
        evidence_ids_produced=list(produced or []),
        evidence_ids_consumed=list(consumed or []),
    )
    return event.json_dict()


def _traces(state: GraphState, event: dict[str, Any]) -> list[dict[str, Any]]:
    existing = [item.json_dict() for item in state.node_trace]
    return (existing[-99:] + [event])[-100:]


def _errors(state: GraphState, error: WorkflowError) -> list[dict[str, Any]]:
    existing = [item.json_dict() for item in state.errors]
    return (existing[-29:] + [error.json_dict()])[-30:]


def rag_sources_to_evidence(sources: Iterable[Any]) -> list[EvidenceItem]:
    """Convert RAG result/source dictionaries to strict, stable evidence items."""

    evidence: list[EvidenceItem] = []
    for index, raw in enumerate(sources, 1):
        source = _as_mapping(raw)
        if not source:
            continue
        chunk_id = _clean_text(
            source.get("chunk_id") or source.get("id"),
            f"retrieved_chunk_{index}",
            200,
        )
        doc_id = _clean_text(source.get("doc_id") or chunk_id, f"retrieved_doc_{index}", 200)
        display = _clean_text(
            source.get("display_name") or source.get("display") or source.get("title"),
            "Retrieved government source",
            240,
        )
        source_type = _clean_text(
            source.get("source_type") or source.get("source") or source.get("doc_type"),
            "indexed_document",
            80,
        )
        category = _clean_text(source.get("category"), "agriculture", 80)
        jurisdiction = _clean_text(
            source.get("jurisdiction") or source.get("state"),
            "central",
            80,
        )
        excerpt = _clean_multiline(
            source.get("excerpt") or source.get("text") or source.get("content"),
            "The retrieved record did not include a readable excerpt.",
        )
        combined = _safe_float(
            source.get("combined_score", source.get("hybrid_score", source.get("similarity")))
        )
        vector = _safe_float(source.get("vector_score", source.get("similarity")))
        lexical = _safe_float(source.get("lexical_score"))
        index_build_id = _clean_text(
            source.get("index_build_id") or os.environ.get("RAG_INDEX_BUILD_ID"),
            DEFAULT_INDEX_BUILD_ID,
            160,
        )
        evidence.append(
            EvidenceItem(
                evidence_id=f"ev_{len(evidence) + 1}",
                doc_id=doc_id,
                chunk_id=chunk_id,
                display_name=display,
                source_url=_safe_url(source.get("source_url") or source.get("url")),
                source_type=source_type,
                category=category,
                jurisdiction=jurisdiction,
                page=_safe_page(source.get("page")),
                section=(
                    _clean_text(source.get("section"), "section", 160)
                    if source.get("section") not in (None, "")
                    else None
                ),
                excerpt=excerpt,
                vector_score=vector,
                lexical_score=lexical,
                combined_score=combined,
                index_build_id=index_build_id,
            )
        )
    return evidence


def live_sources_to_evidence(
    sources: Iterable[Any],
    *,
    tool_name: str,
    observed_at: datetime,
    verified_answer: Optional[str] = None,
) -> list[EvidenceItem]:
    """Convert allowlisted live source metadata into checkpoint-safe evidence."""

    raw_sources = list(sources)
    if not raw_sources:
        raw_sources = [
            {
                "display": f"{tool_name} provider",
                "source": "live_provider",
                "category": "live_data",
                "state": "central",
                "text": "No source URL was returned by the live provider.",
            }
        ]
    prepared: list[dict[str, Any]] = []
    canonical_category = {
        "weather": "weather_forecast",
        "mandi": "market_prices",
        "pmkisan_portal": "live_status",
    }.get(tool_name)
    for index, raw in enumerate(raw_sources, 1):
        source = _as_mapping(raw)
        source["id"] = f"{tool_name}_source_{index}"
        source["doc_id"] = f"{tool_name}_live"
        source["source_type"] = source.get("source_type") or source.get("source") or "live_provider"
        source["category"] = canonical_category or source.get("category") or "live_data"
        source["jurisdiction"] = source.get("jurisdiction") or source.get("state") or "central"
        source["index_build_id"] = f"live-{tool_name}-{observed_at.date().isoformat()}"
        if verified_answer:
            source["text"] = (
                verified_answer
                if index == 1
                else source.get("text") or "Additional official verification source."
            )
        prepared.append(source)
    converted = rag_sources_to_evidence(prepared)
    for index, item in enumerate(converted, 1):
        converted[index - 1] = item.model_copy(update={"evidence_id": f"ev_live_{index}"})
    return converted


def evidence_to_rag_results(evidence: Iterable[EvidenceItem]) -> list[dict[str, Any]]:
    """Rebuild the minimal RAG result shape after evidence-only checkpointing."""

    results: list[dict[str, Any]] = []
    for item in evidence:
        score = item.combined_score if item.combined_score is not None else item.vector_score
        results.append(
            {
                "id": item.chunk_id,
                "chunk_id": item.chunk_id,
                "doc_id": item.doc_id,
                "display": item.display_name,
                "url": item.source_url,
                "similarity": score or 0.0,
                "vector_score": item.vector_score or 0.0,
                "lexical_score": item.lexical_score or 0.0,
                "hybrid_score": item.combined_score or score or 0.0,
                "retrieval_method": "evidence_first",
                "category": item.category,
                "state": item.jurisdiction,
                "source": item.source_type,
                "doc_type": item.source_type,
                "page": item.page,
                "section": item.section or "",
                "index_build_id": item.index_build_id,
                "text": item.excerpt,
            }
        )
    return results


def _source_score(item: Mapping[str, Any]) -> float:
    for key in ("combined_score", "hybrid_score", "vector_score", "similarity"):
        score = _safe_float(item.get(key))
        if score is not None:
            return score
    return 0.0


def _intent(value: Any) -> str:
    if isinstance(value, GraphState):
        return value.effective_intent.value
    item = _as_mapping(value)
    return _enum_value(
        item.get("effective_intent") or item.get("detected_intent") or item.get("intent")
    )


def validate_evidence(state: Any) -> dict[str, Any]:
    """Validate static evidence for a GraphState or held-out case mapping.

    The returned ``reason`` is stable and intentionally more specific than a
    prompt response, making it suitable for graph routing and offline gates.
    """

    item = _as_mapping(state)
    intent = _intent(state)
    required = _as_mapping(item.get("required"))
    raw_evidence = item.get("evidence") or []
    evidence = [_as_mapping(value) for value in raw_evidence]
    evidence = [value for value in evidence if value]

    try:
        default_threshold = float(os.environ.get("RAG_MIN_EVIDENCE_SCORE", DEFAULT_EVIDENCE_SCORE))
    except ValueError:
        default_threshold = DEFAULT_EVIDENCE_SCORE
    threshold = _safe_float(required.get("minimum_score"))
    if threshold is None:
        threshold = default_threshold

    explicit_jurisdiction = bool(str(required.get("jurisdiction") or "").strip())
    requested = required.get("jurisdiction")
    if requested is None:
        slots = _as_mapping(item.get("slots"))
        requested = slots.get("state")

    requested_categories = {
        _normal(value) for value in required.get("categories", []) if _normal(value)
    }
    if not requested_categories:
        try:
            requested_categories = {
                _normal(value)
                for value in get_intent_spec(IntentName(intent)).expected_evidence_categories
            }
        except (TypeError, ValueError):
            requested_categories = set()

    base = validate_static_evidence(
        intent=intent,
        sources=evidence,
        requested_state=str(requested) if requested else None,
        state_required=False,
        min_score=threshold,
    )
    reasons: list[str] = []
    if not evidence:
        reasons.append("insufficient_evidence")

    qualifying = [source for source in evidence if _source_score(source) >= threshold]
    if evidence and not qualifying:
        reasons.append("below_threshold")

    if requested_categories and qualifying and not any(
        _normal(source.get("category")) in requested_categories for source in qualifying
    ):
        reasons.append("category_mismatch")
    elif requested_categories and evidence and not qualifying:
        # Score failure is the primary, actionable reason; do not add category
        # noise when no source was relevant enough to inspect.
        pass

    requested_normal = _normal(requested)
    if requested_normal and qualifying:
        jurisdictions = {
            _normal(source.get("jurisdiction") or source.get("state"))
            for source in qualifying
            if _normal(source.get("jurisdiction") or source.get("state"))
        }
        noncentral = jurisdictions - CENTRAL_JURISDICTIONS
        if requested_normal in CENTRAL_JURISDICTIONS:
            if not jurisdictions.intersection(CENTRAL_JURISDICTIONS):
                reasons.append("jurisdiction_mismatch")
        else:
            wrong_specific = noncentral - {requested_normal}
            if wrong_specific and requested_normal in noncentral:
                reasons.append("conflicting_jurisdiction")
            elif explicit_jurisdiction and requested_normal not in noncentral:
                reasons.append("jurisdiction_mismatch")
            elif requested_normal not in noncentral and not jurisdictions.intersection(CENTRAL_JURISDICTIONS):
                reasons.append("jurisdiction_mismatch")

    # Preserve failures raised by the shared policy when they add information.
    for reason in base.get("reasons", []):
        translated = {
            "no_evidence": "insufficient_evidence",
            "below_relevance_threshold": "below_threshold",
            "expected_source_category_missing": "category_mismatch",
            "requested_state_missing": "jurisdiction_mismatch",
        }.get(reason, _safe_code(reason, "evidence_invalid"))
        if translated not in reasons:
            reasons.append(translated)

    precedence = (
        "insufficient_evidence",
        "below_threshold",
        "category_mismatch",
        "conflicting_jurisdiction",
        "jurisdiction_mismatch",
    )
    primary = next((reason for reason in precedence if reason in reasons), None)
    accepted = not reasons
    return {
        "accepted": accepted,
        "evidence_verified": accepted,
        "passed": accepted,
        "status": "passed" if accepted else "failed",
        "reason": "sufficient" if accepted else primary or reasons[0],
        "reasons": reasons,
        "source_count": len(evidence),
        "qualifying_source_count": len(qualifying),
        "minimum_score": threshold,
        "required_categories": sorted(requested_categories),
        "required_jurisdiction": requested or "",
    }


def _answer_text(answer: Mapping[str, Any]) -> str:
    parts = [str(answer.get("summary") or "")]
    for name in ("eligibility", "documents", "steps", "warnings"):
        for raw in answer.get(name) or []:
            section = _as_mapping(raw)
            parts.append(str(section.get("text") if section else raw))
    next_action = _as_mapping(answer.get("next_action"))
    if next_action:
        parts.append(str(next_action.get("text") or ""))
    return " ".join(parts)


def _has_unsupported_date(answer: Mapping[str, Any], evidence: Iterable[Mapping[str, Any]]) -> bool:
    answer_dates = {_normal(value) for value in DATE_RE.findall(_answer_text(answer))}
    if not answer_dates:
        return False
    evidence_text = " ".join(str(item.get("excerpt") or item.get("text") or "") for item in evidence)
    evidence_dates = {_normal(value) for value in DATE_RE.findall(evidence_text)}
    return bool(answer_dates - evidence_dates)


def validate_claims(state: Any) -> dict[str, Any]:
    """Validate citations plus numeric/date claims for a graph state or case."""

    item = _as_mapping(state)
    evidence = [_as_mapping(value) for value in item.get("evidence") or []]
    evidence = [value for value in evidence if value]
    answer = _as_mapping(
        item.get("draft_answer") or item.get("final_answer") or item.get("answer")
    )
    result = validate_structured_answer(structured_answer=answer, sources=evidence)
    reasons = list(result.get("reasons") or [])

    canonical: list[str] = []
    if "answer_citations_missing" in reasons or any("citation_missing" in value for value in reasons):
        canonical.append("missing_citation")
    if "unknown_citation_ids" in reasons or any("unknown_citation" in value for value in reasons):
        canonical.append("unknown_citation")
    if "citations_reference_missing_evidence" in reasons:
        canonical.append("unknown_citation")
    if "unsupported_date_claims" in reasons:
        canonical.append("unsupported_date_claim")
    if "unsupported_numeric_claims" in reasons:
        canonical.append(
            "unsupported_date_claim"
            if _has_unsupported_date(answer, evidence)
            else "unsupported_numeric_claim"
        )
    for reason in reasons:
        if not any(
            marker in reason
            for marker in (
                "citation",
                "unsupported_numeric_claims",
                "unsupported_date_claims",
            )
        ):
            canonical.append(_safe_code(reason, "claim_invalid"))
    canonical = list(dict.fromkeys(canonical))
    accepted = bool(result.get("passed")) and not canonical
    precedence = (
        "missing_citation",
        "unknown_citation",
        "unsupported_date_claim",
        "unsupported_numeric_claim",
    )
    primary = next((value for value in precedence if value in canonical), None)
    return {
        **result,
        "accepted": accepted,
        "claim_verified": accepted,
        "passed": accepted,
        "status": "passed" if accepted else "failed",
        "reason": "supported" if accepted else primary or (canonical[0] if canonical else "claim_invalid"),
        "reasons": canonical,
    }


def _citations(evidence: Iterable[EvidenceItem], prefix: str = "cite") -> list[Citation]:
    values: list[Citation] = []
    for index, item in enumerate(evidence, 1):
        values.append(
            Citation(
                citation_id=f"{prefix}_{index}",
                evidence_id=item.evidence_id,
                label=_clean_text(item.display_name, "Official source", 200),
                source_url=item.source_url,
                page=item.page,
                section=item.section,
            )
        )
    return values


def _direct_answer(
    summary: str,
    *,
    answer_language: str,
    answer_kind: AnswerKind,
    evidence: Optional[Iterable[EvidenceItem]] = None,
    next_action: Optional[str] = None,
) -> StructuredAnswer:
    evidence_items = list(evidence or [])
    citations = _citations(evidence_items)
    citation_ids = [item.citation_id for item in citations]
    next_item = None
    if next_action:
        next_item = AnswerSectionItem(
            text=_clean_multiline(next_action, "Check the official source.", 2000),
            citation_ids=citation_ids[:1] if evidence_items else [],
        )
    return StructuredAnswer(
        summary=_clean_multiline(summary, "I could not prepare a safe answer.", 5000),
        summary_citation_ids=citation_ids,
        next_action=next_item,
        citations=citations,
        answer_language=answer_language,
        answer_kind=answer_kind,
    )


def _extractive_answer(state: GraphState) -> StructuredAnswer:
    first = state.evidence[0]
    citations = _citations([first])
    return StructuredAnswer(
        summary=first.excerpt,
        summary_citation_ids=[citations[0].citation_id],
        next_action=AnswerSectionItem(
            text="Verify this extract against the cited official source before acting.",
            citation_ids=[citations[0].citation_id],
        ),
        citations=citations,
        answer_language=state.answer_language,
        answer_kind=AnswerKind.GENERATED,
    )


def _active_follow_up_task(
    state: GraphState,
    requested_fields: Sequence[str] = (),
) -> Optional[PendingTask]:
    """Retain safe, typed context only for registry-approved follow-ups.

    ``requested_fields`` are slots a live tool asked for (for example the mandi
    market); only slots the intent allowlists are kept.
    """

    spec = get_intent_spec(state.effective_intent)
    if not spec.allows_follow_up:
        return None
    requested = [name for name in requested_fields if name in spec.allowed_slots]
    now = utc_now()
    prior = state.pending_task
    same_task = prior is not None and prior.intent == state.effective_intent
    return PendingTask(
        intent=state.effective_intent,
        original_question=prior.original_question if same_task else state.question,
        slots=state.slots,
        missing_fields=requested,
        answer_language=state.answer_language,
        status=TaskStatus.ACTIVE,
        created_at=prior.created_at if same_task else now,
        updated_at=now,
    )


def _normalise_tool_result(raw: Mapping[str, Any], expected_tool: str) -> ToolResult:
    nested = _as_mapping(raw.get("tool_result"))
    reported_provider = nested.get("provider") or raw.get("data_provider")
    provider = _clean_text(
        reported_provider,
        "provider_not_reported",
        120,
    )
    raw_status = _normal(nested.get("status") or raw.get("live_status"))
    status_aliases = {
        "success": ToolStatus.SUCCESS,
        "needs input": ToolStatus.NEEDS_INPUT,
        "needs more input": ToolStatus.NEEDS_INPUT,
        "unavailable": ToolStatus.UNAVAILABLE,
        "invalid": ToolStatus.INVALID,
    }
    status = status_aliases.get(raw_status)
    if status is None:
        status = ToolStatus.UNAVAILABLE if raw_status.startswith("unavailable") else ToolStatus.INVALID

    error_code: Optional[str] = None
    reported_tool = _normal(nested.get("tool_name"))
    if reported_tool and reported_tool != _normal(expected_tool):
        status = ToolStatus.INVALID
        error_code = "tool_name_mismatch"
    if not str(reported_provider or "").strip() and status == ToolStatus.SUCCESS:
        status = ToolStatus.INVALID
        error_code = error_code or "provider_missing"

    raw_fields = nested.get("fields") if isinstance(nested.get("fields"), Mapping) else raw.get("live_data")
    fields = _json_value(raw_fields if isinstance(raw_fields, Mapping) else {})
    if status == ToolStatus.SUCCESS and not fields:
        status = ToolStatus.INVALID
        error_code = "tool_fields_missing"
    else:
        error_code = error_code or nested.get("error_code") or (
            raw_status if status in {ToolStatus.UNAVAILABLE, ToolStatus.INVALID} else None
        )

    observed_raw = nested.get("observed_at") or raw.get("fetched_at")
    try:
        observed_at = datetime.fromisoformat(str(observed_raw).replace("Z", "+00:00"))
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        observed_at = utc_now()
        if status == ToolStatus.SUCCESS:
            status = ToolStatus.INVALID
            error_code = error_code or "observation_time_missing"

    urls = []
    for value in nested.get("source_urls") or []:
        url = _safe_url(value)
        if url and url not in urls:
            urls.append(url)
    if not urls:
        for source in raw.get("sources") or []:
            url = _safe_url(_as_mapping(source).get("url"))
            if url and url not in urls:
                urls.append(url)
    if status == ToolStatus.SUCCESS and not urls:
        status = ToolStatus.INVALID
        error_code = error_code or "source_url_missing"

    raw_freshness = _normal(nested.get("freshness_status"))
    if status == ToolStatus.SUCCESS and raw_freshness in {"", "fresh"}:
        freshness = FreshnessStatus.FRESH
    elif status == ToolStatus.SUCCESS:
        status = ToolStatus.INVALID
        freshness = FreshnessStatus.UNKNOWN
        error_code = error_code or "freshness_invalid"
    elif raw_freshness == "stale":
        freshness = FreshnessStatus.STALE
    else:
        freshness = FreshnessStatus.UNKNOWN
    units_raw = nested.get("units") if isinstance(nested.get("units"), Mapping) else {}
    units = {
        _clean_text(key, "field", 80): _clean_text(value, "unit", 40)
        for key, value in units_raw.items()
        if str(key).strip() and str(value).strip()
    }
    if status in {ToolStatus.UNAVAILABLE, ToolStatus.INVALID}:
        error_code = _safe_code(error_code, "provider_unavailable")
    else:
        error_code = None
    return ToolResult(
        tool_name=expected_tool,
        status=status,
        provider=provider,
        observed_at=observed_at,
        fields=fields,
        units=units,
        source_urls=urls,
        freshness_status=freshness,
        error_code=error_code,
    )


class WorkflowNodes:
    """Bound graph node collection.

    ``chain_provider`` is deliberately a callback so tests and the FastAPI
    lifecycle can supply the current singleton without putting runtime clients
    in graph state.
    """

    def __init__(self, chain_provider: Callable[[], Any]):
        if not callable(chain_provider):
            raise TypeError("chain_provider must be callable")
        self.chain_provider = chain_provider

    def interpret(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        language = detect_answer_language(state.question, fallback=state.answer_language)
        decision = build_routing_decision(
            state.question,
            pending_task=state.pending_task,
            hints=state.slots,
        )
        pending = None
        if decision.missing_fields and decision.effective_intent not in {
            IntentName.UNKNOWN,
            IntentName.OUT_OF_SCOPE,
        }:
            original = (
                state.pending_task.original_question
                if decision.transition == TaskTransition.CONTINUE and state.pending_task
                else state.question
            )
            pending = pending_task_from_decision(
                decision,
                original_question=original,
                answer_language=language,
            )
        status = (
            WorkflowStatus.CANCELLED
            if decision.transition == TaskTransition.CANCEL
            else WorkflowStatus.AWAITING_INPUT
            if decision.missing_fields
            else WorkflowStatus.RUNNING
        )
        event = _trace(
            "interpret",
            started,
            summary=decision.reason,
        )
        return {
            "answer_language": language,
            "detected_intent": decision.detected_intent.value,
            "effective_intent": decision.effective_intent.value,
            "task_transition": decision.transition.value,
            "slots": decision.slots.json_dict(),
            "missing_fields": decision.missing_fields,
            "selected_route": decision.route.value,
            "pending_task": pending.json_dict() if pending else None,
            "status": status.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def after_interpret(self, raw_state: Any) -> str:
        state = _state(raw_state)
        if state.task_transition == TaskTransition.CANCEL:
            return "cancel"
        if state.missing_fields:
            return "clarify"
        if state.selected_route == RouteName.RAG:
            return "static"
        if state.selected_route == RouteName.DYNAMIC_ROUTER:
            return "dynamic"
        if state.selected_route == RouteName.SYSTEM_INFO:
            return "system_info"
        return "fallback"

    def clarify(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        hindi = is_hinglish_language(state.answer_language)
        messages = {
            IntentName.WEATHER: (
                "Live weather check ke liye apna village, city, ya district batayein."
                if hindi
                else "Tell me your village, city, or district so I can check the live weather."
            ),
            IntentName.MANDI_PRICE: (
                "Kaunsi fasal ya commodity ka mandi bhav chahiye? State ya mandi bhi bata sakte hain."
                if hindi
                else "Which crop or commodity price do you need? You can also provide the state or mandi."
            ),
            IntentName.SCHEME_ELIGIBILITY: (
                "Eligibility check ke liye scheme ka naam ya apna state batayein."
                if hindi
                else "Tell me the scheme name or your state so I can check the relevant eligibility rules."
            ),
        }
        summary = messages.get(
            state.effective_intent,
            "Kripya apna sawaal aur thoda specific batayein."
            if hindi
            else "Please add a little more detail to your question.",
        )
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.CLARIFICATION,
        )
        event = _trace(
            "clarify",
            started,
            summary=f"requested:{','.join(state.missing_fields)}",
        )
        return {
            "final_answer": answer.json_dict(),
            "status": WorkflowStatus.AWAITING_INPUT.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def cancel(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        summary = (
            "Theek hai, maine pending request clear kar di."
            if is_hinglish_language(state.answer_language)
            else "Okay, I cleared the pending request."
        )
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.CLARIFICATION,
        )
        event = _trace("cancel", started, summary="server_owned_task_cleared")
        return {
            "pending_task": None,
            "missing_fields": [],
            "final_answer": answer.json_dict(),
            "status": WorkflowStatus.CANCELLED.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def retrieve(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        try:
            chain = self.chain_provider()
            if not hasattr(chain, "retrieve"):
                raise RuntimeError("configured RAG chain does not expose retrieval-only execution")
            result = chain.retrieve(state.question, n_results=state.n_results)
            sources = result.get("results") or result.get("sources") or []
            evidence = rag_sources_to_evidence(sources)
            event = _trace(
                "retrieve",
                started,
                summary=f"retrieved:{len(evidence)}",
                produced=[item.evidence_id for item in evidence],
            )
            return {
                "evidence": [item.json_dict() for item in evidence],
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }
        except Exception as exc:
            log.warning("Static retrieval failed (%s)", exc.__class__.__name__)
            error = WorkflowError(
                code="retrieval_failed",
                message="The document index could not be searched safely.",
                node_name="retrieve",
                retryable=True,
                details={"exception_type": exc.__class__.__name__},
            )
            event = _trace(
                "retrieve",
                started,
                status=TraceStatus.FAILED,
                summary="retrieval failed closed",
                error_code=error.code,
            )
            return {
                "evidence": [],
                "errors": _errors(state, error),
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }

    def validate_evidence_node(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        result = validate_evidence(state)
        consumed = [item.evidence_id for item in state.evidence]
        event = _trace(
            "validate_evidence",
            started,
            status=TraceStatus.COMPLETED if result["accepted"] else TraceStatus.FAILED,
            summary=result["reason"],
            error_code=None if result["accepted"] else f"evidence_{result['reason']}",
            consumed=consumed,
        )
        update: dict[str, Any] = {
            "status": (
                WorkflowStatus.RUNNING.value
                if result["accepted"]
                else WorkflowStatus.ABSTAINED.value
            ),
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }
        if not result["accepted"]:
            error = WorkflowError(
                code=_safe_code(f"evidence_{result['reason']}", "evidence_rejected"),
                message="Retrieved material did not pass the evidence sufficiency policy.",
                node_name="validate_evidence",
                retryable=False,
                details={"reasons": result["reasons"]},
            )
            update["errors"] = _errors(state, error)
        return update

    def after_validate_evidence(self, raw_state: Any) -> str:
        state = _state(raw_state)
        return "generate" if state.status == WorkflowStatus.RUNNING else "abstain"

    def generate(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        if not state.evidence:
            error = WorkflowError(
                code="generation_without_evidence",
                message="Answer generation was blocked because no verified evidence was available.",
                node_name="generate",
                retryable=False,
            )
            event = _trace(
                "generate",
                started,
                status=TraceStatus.FAILED,
                summary="generation blocked before model call",
                error_code=error.code,
            )
            return {
                "errors": _errors(state, error),
                "status": WorkflowStatus.ABSTAINED.value,
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }

        try:
            chain = self.chain_provider()
            results = evidence_to_rag_results(state.evidence)
            response = chain.generate_from_results(
                question=state.question,
                results=results,
                answer_language=state.answer_language,
            )
            raw_answer = response.get("structured_answer")
            if raw_answer:
                answer = StructuredAnswer.model_validate(raw_answer)
            elif response.get("answer"):
                answer = _direct_answer(
                    str(response["answer"]),
                    answer_language=state.answer_language,
                    answer_kind=AnswerKind.GENERATED,
                    evidence=state.evidence,
                    next_action="Verify the cited official sources before acting.",
                )
            else:
                raise ValueError("generation returned no structured answer")
            # Validate graph-level evidence references now, before checkpointing.
            known = {item.evidence_id for item in state.evidence}
            if any(citation.evidence_id not in known for citation in answer.citations):
                raise ValueError("generation referenced evidence outside the verified set")
            event = _trace(
                "generate",
                started,
                summary="drafted_from_verified_evidence",
                consumed=known,
            )
            return {
                "draft_answer": answer.json_dict(),
                "status": WorkflowStatus.RUNNING.value,
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }
        except Exception as exc:
            # A deterministic extract is safer and more useful than retrying a
            # prompt.  It is still sent through the claim/citation gate.
            log.warning("Static generation failed (%s); using evidence extract", exc.__class__.__name__)
            answer = _extractive_answer(state)
            error = WorkflowError(
                code="generation_extractive_fallback",
                message="The configured generator was unavailable; an exact evidence extract was used.",
                node_name="generate",
                retryable=True,
                details={"exception_type": exc.__class__.__name__},
            )
            event = _trace(
                "generate",
                started,
                summary="safe_extractive_fallback",
                consumed=[state.evidence[0].evidence_id],
            )
            return {
                "draft_answer": answer.json_dict(),
                "errors": _errors(state, error),
                "status": WorkflowStatus.RUNNING.value,
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }

    def validate_claims_node(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        result = validate_claims(state)
        consumed = [item.evidence_id for item in state.evidence]
        event = _trace(
            "validate_claims",
            started,
            status=TraceStatus.COMPLETED if result["accepted"] else TraceStatus.FAILED,
            summary=result["reason"],
            error_code=None if result["accepted"] else f"claims_{result['reason']}",
            consumed=consumed,
        )
        if result["accepted"] and state.draft_answer is not None:
            return {
                "final_answer": state.draft_answer.json_dict(),
                "pending_task": None,
                "status": WorkflowStatus.COMPLETE.value,
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }
        error = WorkflowError(
            code=_safe_code(f"claims_{result['reason']}", "claims_rejected"),
            message="The drafted answer did not pass deterministic citation and claim checks.",
            node_name="validate_claims",
            retryable=False,
            details={"reasons": result["reasons"]},
        )
        return {
            "draft_answer": None,
            "status": WorkflowStatus.ABSTAINED.value,
            "errors": _errors(state, error),
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def after_validate_claims(self, raw_state: Any) -> str:
        state = _state(raw_state)
        return "complete" if state.status == WorkflowStatus.COMPLETE and state.final_answer else "abstain"

    def dynamic(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        spec = get_intent_spec(state.effective_intent)
        expected_tool = spec.allowed_tool
        if not expected_tool or state.selected_route != RouteName.DYNAMIC_ROUTER:
            return self._dynamic_failure(state, started, "tool_not_authorized")

        if state.effective_intent == IntentName.PMKISAN_STATUS:
            return self._pmkisan_status(state, started)

        try:
            if state.effective_intent == IntentName.WEATHER and expected_tool == "weather":
                response = get_weather_forecast(
                    state.question,
                    location=state.slots.location,
                    state=state.slots.state,
                    answer_language=state.answer_language,
                )
            elif state.effective_intent == IntentName.MANDI_PRICE and expected_tool == "mandi":
                response = get_mandi_price_snapshot(
                    state.question,
                    commodity=state.slots.commodity,
                    state=state.slots.state,
                    district=state.slots.district,
                    market=state.slots.market,
                    answer_language=state.answer_language,
                )
            else:
                return self._dynamic_failure(state, started, "tool_intent_mismatch")
            tool = _normalise_tool_result(response, expected_tool)
        except Exception as exc:
            log.warning("Live tool failed (%s)", exc.__class__.__name__)
            return self._dynamic_failure(
                state,
                started,
                "provider_failure",
                exception_type=exc.__class__.__name__,
                tool_name=expected_tool,
            )

        safe_answer = _clean_multiline(
            response.get("answer"),
            "The live provider did not return a usable answer.",
            5000,
        )
        evidence = live_sources_to_evidence(
            response.get("sources") or [],
            tool_name=expected_tool,
            observed_at=tool.observed_at,
            verified_answer=safe_answer if tool.status == ToolStatus.SUCCESS else None,
        )
        gate = validate_tool_result(tool.json_dict())
        requested_fields = (
            [str(name) for name in response.get("missing_fields") or [] if isinstance(name, str)]
            if tool.status == ToolStatus.NEEDS_INPUT
            else []
        )
        follow_up_task = _active_follow_up_task(state, requested_fields)
        if tool.status != ToolStatus.SUCCESS or not gate.get("passed"):
            kind = (
                AnswerKind.CLARIFICATION
                if tool.status == ToolStatus.NEEDS_INPUT
                else AnswerKind.ABSTENTION
            )
            status = (
                WorkflowStatus.AWAITING_INPUT
                if tool.status == ToolStatus.NEEDS_INPUT
                else WorkflowStatus.ABSTAINED
            )
            answer = _direct_answer(
                safe_answer,
                answer_language=state.answer_language,
                answer_kind=kind,
                evidence=evidence,
            )
            error = WorkflowError(
                code=_safe_code(tool.error_code or "live_data_unverified", "live_data_unverified"),
                message="Current live facts could not be verified; no live value was asserted as current.",
                node_name="dynamic",
                retryable=tool.status != ToolStatus.NEEDS_INPUT,
                details={"tool_status": tool.status.value},
            )
            event = _trace(
                "dynamic",
                started,
                status=TraceStatus.FAILED,
                summary=f"{expected_tool}:{tool.status.value}",
                error_code=error.code,
                produced=[item.evidence_id for item in evidence],
            )
            return {
                "tool_result": tool.json_dict(),
                "evidence": [item.json_dict() for item in evidence],
                "final_answer": answer.json_dict(),
                "pending_task": follow_up_task.json_dict() if follow_up_task else None,
                "errors": _errors(state, error),
                "status": status.value,
                "updated_at": utc_now().isoformat(),
                "node_trace": _traces(state, event),
            }

        answer = _direct_answer(
            safe_answer,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.ROUTER_DIRECT,
            evidence=evidence,
            next_action=(
                "Verify with IMD or your local advisory before spraying."
                if expected_tool == "weather"
                else "Verify the current rate on the official mandi or eNAM portal before selling."
            ),
        )
        event = _trace(
            "dynamic",
            started,
            summary=f"{expected_tool}:verified_live_result",
            produced=[item.evidence_id for item in evidence],
        )
        return {
            "tool_result": tool.json_dict(),
            "evidence": [item.json_dict() for item in evidence],
            "final_answer": answer.json_dict(),
            "pending_task": follow_up_task.json_dict() if follow_up_task else None,
            "status": WorkflowStatus.COMPLETE.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def _pmkisan_status(self, state: GraphState, started: datetime) -> dict[str, Any]:
        hindi = is_hinglish_language(state.answer_language)
        summary = (
            "Beneficiary ya payment status live aur farmer-specific hota hai. Main static documents se status guess nahi karunga. Aadhaar, registration number, ya registered mobile ke saath official PM-KISAN Beneficiary Status page kholein."
            if hindi
            else "Beneficiary and payment status is live and farmer-specific, so I will not guess it from static documents. Open the official PM-KISAN Beneficiary Status page and use your Aadhaar, registration number, or registered mobile details."
        )
        tool = ToolResult(
            tool_name="pmkisan_portal",
            status=ToolStatus.NEEDS_INPUT,
            provider="PM-KISAN official portal",
            fields={
                "portal_url": PMKISAN_PORTAL_URL,
                "required_identifiers": ["Aadhaar", "registration number", "registered mobile"],
            },
            source_urls=[PMKISAN_PORTAL_URL],
            freshness_status=FreshnessStatus.NOT_APPLICABLE,
        )
        evidence = live_sources_to_evidence(
            [
                {
                    "display": "PM-KISAN Beneficiary Status",
                    "url": PMKISAN_PORTAL_URL,
                    "source": "official_portal",
                    "category": "live_status",
                    "state": "central",
                    "text": "Farmer-specific status must be checked on the official portal.",
                }
            ],
            tool_name="pmkisan_portal",
            observed_at=tool.observed_at,
        )
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.ROUTER_DIRECT,
            evidence=evidence,
            next_action=f"Open the official Beneficiary Status page: {PMKISAN_PORTAL_URL}",
        )
        event = _trace(
            "dynamic",
            started,
            summary="pmkisan_status:official_portal_handoff",
            produced=[item.evidence_id for item in evidence],
        )
        return {
            "tool_result": tool.json_dict(),
            "evidence": [item.json_dict() for item in evidence],
            "final_answer": answer.json_dict(),
            "pending_task": None,
            "status": WorkflowStatus.COMPLETE.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def _dynamic_failure(
        self,
        state: GraphState,
        started: datetime,
        code: str,
        *,
        exception_type: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> dict[str, Any]:
        error_code = _safe_code(code, "live_tool_failed")
        tool = ToolResult(
            tool_name=tool_name or "dynamic_router",
            status=ToolStatus.UNAVAILABLE,
            provider="configured_live_provider",
            fields={},
            source_urls=[],
            freshness_status=FreshnessStatus.UNKNOWN,
            error_code=error_code,
        )
        error = WorkflowError(
            code=error_code,
            message="The live-data request failed closed; no current facts were returned.",
            node_name="dynamic",
            retryable=True,
            details={"exception_type": exception_type} if exception_type else None,
        )
        answer = _direct_answer(
            "I could not verify the current live information. Please use the relevant official portal or try again later.",
            answer_language=state.answer_language,
            answer_kind=AnswerKind.ABSTENTION,
        )
        event = _trace(
            "dynamic",
            started,
            status=TraceStatus.FAILED,
            summary="live tool failed closed",
            error_code=error_code,
        )
        follow_up = _active_follow_up_task(state) if code == "provider_failure" else None
        return {
            "tool_result": tool.json_dict(),
            "final_answer": answer.json_dict(),
            "pending_task": follow_up.json_dict() if follow_up else None,
            "errors": _errors(state, error),
            "status": WorkflowStatus.ABSTAINED.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def system_info(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        provider = "not available"
        stats: dict[str, Any] = {}
        try:
            chain = self.chain_provider()
            provider = _clean_text(getattr(chain, "llm_provider", None), "not configured", 80)
            store = getattr(chain, "store", None)
            if store is not None and callable(getattr(store, "stats", None)):
                stats = _as_mapping(store.stats())
        except Exception as exc:
            log.info("Runtime metadata was partially unavailable (%s)", exc.__class__.__name__)
        live = live_config_status()
        embedding = _clean_text(stats.get("embedding_backend"), "configured embedding model", 120)
        retrieval = _clean_text(stats.get("retrieval_mode"), "hybrid/vector retrieval", 120)
        chunks = stats.get("total_chunks")
        chunk_text = str(chunks) if isinstance(chunks, int) and chunks >= 0 else "the indexed corpus"
        summary = (
            "KrishiNyay first classifies each turn with a fixed intent registry. Static scheme, legal, credit, insurance, and crop questions use retrieval; current weather, mandi price, and farmer-specific status questions use allowlisted live routes. "
            f"Static retrieval uses {embedding} with {retrieval} over {chunk_text} in the local Chroma index. Retrieved chunks must pass relevance, category, and jurisdiction checks before the configured {provider} answer generator is called. Citations and numeric/date claims are checked again before the answer is returned. "
            f"Weather uses {_clean_text(live.get('weather_provider'), 'the configured weather provider', 100)}. Mandi data uses {_clean_text(live.get('mandi_provider'), 'the configured mandi provider', 100)} when its API access is configured."
        )
        evidence = rag_sources_to_evidence(
            [
                {
                    "id": "runtime_metadata",
                    "doc_id": "krishinyay_runtime",
                    "display": "KrishiNyay runtime configuration",
                    "source_type": "runtime_metadata",
                    "category": "system",
                    "jurisdiction": "local",
                    "text": summary,
                    "combined_score": 1.0,
                    "index_build_id": "runtime",
                }
            ]
        )
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.SYSTEM_INFO,
            evidence=evidence,
        )
        event = _trace(
            "system_info",
            started,
            summary="safe_runtime_metadata",
            produced=[item.evidence_id for item in evidence],
        )
        return {
            "evidence": [item.json_dict() for item in evidence],
            "final_answer": answer.json_dict(),
            "pending_task": None,
            "status": WorkflowStatus.COMPLETE.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def fallback(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        hindi = is_hinglish_language(state.answer_language)
        if state.effective_intent == IntentName.OUT_OF_SCOPE:
            summary = (
                "Main kheti, sarkari yojana, crop insurance, KCC, mandi, mausam aur farmer rights se jude sawaalon mein madad kar sakta hoon."
                if hindi
                else "I can help with farming, government schemes, crop insurance, KCC, mandi prices, weather, and farmer rights."
            )
            kind = AnswerKind.ABSTENTION
            status = WorkflowStatus.ABSTAINED
        else:
            summary = (
                "Kripya kheti ya farmer support se juda apna sawaal thoda aur specific batayein."
                if hindi
                else "Please make your farming or farmer-support question a little more specific."
            )
            kind = AnswerKind.CLARIFICATION
            status = WorkflowStatus.AWAITING_INPUT
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=kind,
        )
        event = _trace("fallback", started, summary=state.effective_intent.value)
        return {
            "final_answer": answer.json_dict(),
            "pending_task": None,
            "status": status.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }

    def abstain(self, raw_state: Any) -> dict[str, Any]:
        started = utc_now()
        state = _state(raw_state)
        codes = {item.code for item in state.errors}
        hindi = is_hinglish_language(state.answer_language)
        if any(code.startswith("claims_") for code in codes):
            summary = (
                "Draft jawab ke claims aur citations ko verify nahi kiya ja saka, isliye main ise fact ke roop mein nahi bataunga."
                if hindi
                else "I could not verify the draft's claims and citations, so I will not present it as a factual answer."
            )
        else:
            summary = (
                "Is sawaal ke liye kaafi relevant aur sahi source evidence nahi mila. Main andaaza nahi lagaunga; official source check karein."
                if hindi
                else "I did not find enough relevant, jurisdiction-correct source evidence for this question. I will not guess; please check the official source."
            )
        answer = _direct_answer(
            summary,
            answer_language=state.answer_language,
            answer_kind=AnswerKind.ABSTENTION,
        )
        event = _trace("abstain", started, summary="failed_closed_without_unverified_claims")
        return {
            "draft_answer": None,
            "final_answer": answer.json_dict(),
            "pending_task": None,
            "status": WorkflowStatus.ABSTAINED.value,
            "updated_at": utc_now().isoformat(),
            "node_trace": _traces(state, event),
        }


__all__ = [
    "WorkflowNodes",
    "evidence_to_rag_results",
    "live_sources_to_evidence",
    "rag_sources_to_evidence",
    "validate_claims",
    "validate_evidence",
]
