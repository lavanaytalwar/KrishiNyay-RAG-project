"""Deterministic Phase 1 evidence and citation gates.

These checks intentionally sit outside prompts.  The workflow calls them before
generation (evidence sufficiency) and after generation (claim/citation checks).
"""

from __future__ import annotations

import os
import re
from typing import Any, Iterable, Optional


EXPECTED_CATEGORIES = {
    "weather": {"weather"},
    "mandi_price": {"market_prices"},
    "pmkisan_status": {"live_status"},
    "legal_rights": {"legal", "legal_rights"},
    "insurance": {"insurance", "crop_insurance"},
    "credit": {"credit", "kcc", "scheme"},
}


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {}


def _normalise_state(value: Any) -> str:
    return re.sub(r"[\s_-]+", " ", str(value or "").strip().casefold())


def _source_score(source: dict[str, Any]) -> float:
    for key in ("combined_score", "hybrid_score", "vector_score", "similarity"):
        value = source.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def validate_static_evidence(
    *,
    intent: str,
    sources: Iterable[Any],
    requested_state: Optional[str] = None,
    state_required: bool = False,
    min_score: Optional[float] = None,
    expected_categories: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Validate retrieved evidence before allowing static generation."""
    items = [_as_dict(source) for source in sources]
    items = [item for item in items if item]
    threshold = (
        float(os.environ.get("RAG_MIN_EVIDENCE_SCORE", "0.20"))
        if min_score is None
        else float(min_score)
    )
    reasons: list[str] = []
    if not items:
        reasons.append("no_evidence")

    qualifying = [item for item in items if _source_score(item) >= threshold]
    if items and not qualifying:
        reasons.append("below_relevance_threshold")

    categories = {
        str(value).strip().casefold()
        for value in (
            expected_categories
            if expected_categories is not None
            else EXPECTED_CATEGORIES.get(intent, set())
        )
        if str(value).strip()
    }
    if categories and not any(
        str(item.get("category", "")).casefold() in categories
        for item in qualifying or items
    ):
        reasons.append("category_mismatch")

    requested = _normalise_state(requested_state)
    state_match = True
    if requested and state_required:
        jurisdictions = {
            _normalise_state(item.get("jurisdiction") or item.get("state"))
            for item in qualifying or items
            if _normalise_state(item.get("jurisdiction") or item.get("state"))
        }
        state_match = requested in jurisdictions
        if not state_match:
            reasons.append("jurisdiction_mismatch")
        elif any(value not in {requested, "central", "india"} for value in jurisdictions):
            reasons.append("conflicting_jurisdiction")

    return {
        "status": "passed" if not reasons else "failed",
        "passed": not reasons,
        "reasons": reasons,
        "source_count": len(items),
        "qualifying_source_count": len(qualifying),
        "minimum_score": threshold,
        "state_match": state_match,
        "expected_categories": sorted(categories),
    }


def validate_tool_result(tool_result: Any) -> dict[str, Any]:
    """Validate the typed status/freshness boundary for a live-data tool."""
    item = _as_dict(tool_result)
    reasons: list[str] = []
    status = str(item.get("status", ""))
    if status != "success":
        reasons.append(item.get("error_code") or f"tool_status_{status or 'missing'}")
    if not item.get("provider"):
        reasons.append("provider_missing")
    if not item.get("observed_at"):
        reasons.append("observation_time_missing")
    if item.get("freshness_status") != "fresh":
        reasons.append("tool_data_not_fresh")
    if not isinstance(item.get("fields"), dict) or not item.get("fields"):
        reasons.append("tool_fields_missing")
    return {
        "status": "passed" if not reasons else "failed",
        "passed": not reasons,
        "reasons": reasons,
    }


_NUMBER_RE = re.compile(r"(?<![\w])(?:₹|rs\.?\s*)?\d[\d,]*(?:\.\d+)?%?", re.I)
_CITATION_TOKEN_RE = re.compile(r"\[?ev_\d+\]?")
_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s+\d{4}"
    r")\b",
    re.I,
)


def _normalised_dates(text: str) -> set[str]:
    return {
        re.sub(r"[\s/-]+", "-", match.casefold()).strip("-")
        for match in _DATE_RE.findall(str(text or ""))
    }


def _numeric_tokens(text: str) -> set[str]:
    cleaned = _CITATION_TOKEN_RE.sub("", str(text or ""))
    cleaned = _DATE_RE.sub("", cleaned)
    tokens = set()
    for match in _NUMBER_RE.findall(cleaned):
        value = re.sub(r"[^\d.%]", "", match).replace(",", "")
        if value:
            tokens.add(value)
    return tokens


def validate_structured_answer(
    *,
    structured_answer: Any,
    sources: Iterable[Any],
) -> dict[str, Any]:
    """Require real citation IDs and source-supported numeric/date claims."""
    answer = _as_dict(structured_answer)
    evidence = [_as_dict(source) for source in sources]
    evidence = [item for item in evidence if item]
    evidence_by_id = {
        str(item.get("evidence_id") or item.get("id")): item
        for item in evidence
        if item.get("evidence_id") or item.get("id")
    }
    citations = [_as_dict(value) for value in answer.get("citations") or []]
    citation_to_evidence = {
        str(item.get("citation_id")): str(item.get("evidence_id"))
        for item in citations
        if item.get("citation_id") and item.get("evidence_id")
    }
    citation_ids = [str(value) for value in answer.get("summary_citation_ids") or answer.get("citation_ids") or []]
    reasons: list[str] = []
    if not citation_ids:
        reasons.append("answer_citations_missing")
    unknown = sorted(set(citation_ids) - set(citation_to_evidence))
    if unknown:
        reasons.append("unknown_citation_ids")

    cited_evidence_ids = [citation_to_evidence[value] for value in citation_ids if value in citation_to_evidence]
    cited = [evidence_by_id[value] for value in cited_evidence_ids if value in evidence_by_id]
    missing_evidence = sorted(set(cited_evidence_ids) - set(evidence_by_id))
    if missing_evidence:
        reasons.append("citations_reference_missing_evidence")
    cited_text = " ".join(str(item.get("excerpt") or item.get("text") or "") for item in cited)
    next_action = _as_dict(answer.get("next_action"))
    answer_parts = [str(answer.get("summary", "")), str(next_action.get("text", ""))]
    next_action_citations = [str(value) for value in next_action.get("citation_ids", [])]
    if next_action.get("text") and not next_action_citations:
        reasons.append("next_action_item_citation_missing")
    if set(next_action_citations) - set(citation_to_evidence):
        reasons.append("next_action_item_unknown_citation")
    for field in ("steps", "eligibility", "documents", "warnings"):
        for value in answer.get(field) or []:
            item = _as_dict(value)
            answer_parts.append(str(item.get("text") if item else value))
            item_citations = [str(entry) for entry in item.get("citation_ids", [])] if item else []
            if item and item.get("text") and not item_citations:
                reasons.append(f"{field}_item_citation_missing")
            if set(item_citations) - set(citation_to_evidence):
                reasons.append(f"{field}_item_unknown_citation")

    all_referenced_citations = set(citation_ids) | set(next_action_citations)
    for field in ("steps", "eligibility", "documents", "warnings"):
        for value in answer.get(field) or []:
            item = _as_dict(value)
            all_referenced_citations.update(str(entry) for entry in item.get("citation_ids", []))
    all_cited_evidence_ids = {
        citation_to_evidence[value]
        for value in all_referenced_citations
        if value in citation_to_evidence
    }
    all_cited = [evidence_by_id[value] for value in all_cited_evidence_ids if value in evidence_by_id]
    cited_text = " ".join(str(item.get("excerpt") or item.get("text") or "") for item in all_cited)

    answer_numbers = _numeric_tokens(" ".join(answer_parts))
    evidence_numbers = _numeric_tokens(cited_text)
    unsupported_numbers = sorted(answer_numbers - evidence_numbers)
    if unsupported_numbers:
        reasons.append("unsupported_numeric_claims")

    answer_dates = _normalised_dates(" ".join(answer_parts))
    evidence_dates = _normalised_dates(cited_text)
    unsupported_dates = sorted(answer_dates - evidence_dates)
    if unsupported_dates:
        reasons.append("unsupported_date_claims")

    return {
        "status": "passed" if not reasons else "failed",
        "passed": not reasons,
        "reasons": sorted(set(reasons)),
        "unknown_citation_ids": unknown,
        "missing_evidence_ids": missing_evidence,
        "unsupported_numeric_claims": unsupported_numbers,
        "unsupported_date_claims": unsupported_dates,
        "citation_count": len(citation_ids),
    }
