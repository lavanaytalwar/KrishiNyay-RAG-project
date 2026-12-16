#!/usr/bin/env python3
"""Deterministic acceptance gate for the Phase 1 evidence-first workflow.

The committed held-out fixture is deliberately separate from the 250-question
development/retrieval set.  This script never calls a network provider and
does not use an LLM as a judge.

Commands (from the repository root):

    python validate_phase1_evidence_workflow.py --dataset-only
    python validate_phase1_evidence_workflow.py --models-only
    python validate_phase1_evidence_workflow.py --adapter phase1_evaluation_adapter

The full gate consumes a small, explicit adapter instead of importing FastAPI
or monkeypatching implementation internals.  An adapter module must export
``build_phase1_evaluation_adapter()`` (``build_adapter`` is also accepted) and
return an object with these methods:

    classify_turn(question: str) -> mapping or RoutingDecision
    decide_transition(pending: mapping, turn: str) -> mapping
    validate_evidence(case: mapping) -> mapping
    validate_answer(case: mapping) -> mapping
    evaluate_resilience(case: mapping) -> mapping

The normalized result fields and acceptance thresholds are documented in
``eval/PHASE1_EVALUATION.md``.  A production module may expose the factory
directly; no test-only state is sent through the public query API.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import re
import sys
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "eval" / "phase1_heldout.json"
LEGACY_DATASET_PATH = ROOT / "eval" / "farmer_questions.jsonl"

EXPECTED_SECTION_COUNTS = {
    "routing_cases": 24,
    "conversation_cases": 6,
    "evidence_cases": 7,
    "answer_validation_cases": 7,
    "resilience_cases": 6,
}
ALLOWED_LANGUAGES = {"english", "hinglish", "regional_romanized"}
ALLOWED_INTENTS = {
    "weather",
    "mandi_price",
    "pmkisan_status",
    "scheme_eligibility",
    "static_scheme",
    "credit",
    "insurance",
    "legal_rights",
    "system_info",
    "out_of_scope",
    "unknown",
}
ALLOWED_SEMANTIC_ROUTES = {
    "static_rag",
    "live_tool",
    "system_info",
    "clarify",
    "out_of_scope",
}
ALLOWED_TRANSITIONS = {"new", "continue", "switch", "cancel"}
REQUIRED_ADAPTER_METHODS = (
    "classify_turn",
    "decide_transition",
    "validate_evidence",
    "validate_answer",
    "evaluate_resilience",
)


class GateFailure(ValueError):
    """One or more deterministic acceptance checks failed."""


@dataclasses.dataclass
class Metric:
    name: str
    value: float
    threshold: float
    comparator: str = ">="

    @property
    def passed(self) -> bool:
        if self.comparator == "==":
            return math.isclose(self.value, self.threshold, abs_tol=1e-12)
        if self.comparator == "<=":
            return self.value <= self.threshold
        return self.value >= self.threshold


@dataclasses.dataclass
class SuiteResult:
    name: str
    total: int
    passed: int
    failures: list[str]
    metrics: list[Metric]

    @property
    def ok(self) -> bool:
        return not self.failures and all(metric.passed for metric in self.metrics)


def _read_dataset() -> dict[str, Any]:
    try:
        value = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateFailure(f"missing held-out dataset: {DATASET_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise GateFailure(f"invalid held-out JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise GateFailure("held-out dataset must be a JSON object")
    return value


def _normal_text(value: Any) -> str:
    return " ".join(str(value).casefold().replace("–", "-").split())


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _plain(value: Any) -> Any:
    """Convert Pydantic/dataclass/enum outputs to plain Python values."""

    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(mode="python"))
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    return value


def _as_mapping(value: Any, *, label: str) -> dict[str, Any]:
    plain = _plain(value)
    if not isinstance(plain, dict):
        raise GateFailure(f"{label} must return a mapping/model, got {type(value).__name__}")
    return plain


def _string_field(result: Mapping[str, Any], *names: str) -> str:
    for name in names:
        if name in result and result[name] is not None:
            return str(_enum_value(result[name])).strip()
    return ""


def _slots(value: Any) -> dict[str, str]:
    plain = _plain(value or {})
    if not isinstance(plain, dict):
        return {}
    return {
        str(key): str(item).strip()
        for key, item in plain.items()
        if item is not None and str(item).strip()
    }


def _normal_slots(value: Any) -> dict[str, str]:
    return {key: _normal_text(item) for key, item in _slots(value).items()}


def _expected_slots_match(actual: Mapping[str, str], expected: Mapping[str, str]) -> bool:
    """Check every hand-authored slot without penalising benign derived slots.

    For example, the registry may derive ``crop=Soyabean`` from the explicitly
    expected commodity.  The acceptance metric is deliberately named
    *required-slot* exact match: every expected key/value must match exactly,
    while additional allowlisted derived slots are evaluated by model policy.
    """

    return all(actual.get(key) == value for key, value in expected.items())


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple, set)):
        return [str(value)]
    return [str(_enum_value(item)) for item in value]


def _semantic_route(raw_route: str, *, intent: str, missing_fields: Sequence[str]) -> str:
    """Normalize compatibility route names without weakening route policy."""

    route = _normal_text(raw_route).replace(" ", "_")
    aliases = {
        "rag": "static_rag",
        "retrieval": "static_rag",
        "dynamic_router": "live_tool",
        "dynamic": "live_tool",
        "tool": "live_tool",
        "system": "system_info",
        "clarification": "clarify",
    }
    route = aliases.get(route, route)
    if intent == "out_of_scope":
        return "out_of_scope"
    if missing_fields and route in {"workflow", "", "clarify"}:
        return "clarify"
    return route


def _require_keys(item: Mapping[str, Any], keys: Iterable[str], label: str) -> None:
    missing = [key for key in keys if key not in item]
    if missing:
        raise GateFailure(f"{label}: missing keys {missing}")


def _load_legacy_questions() -> set[str]:
    questions: set[str] = set()
    if LEGACY_DATASET_PATH.exists():
        for line_number, line in enumerate(
            LEGACY_DATASET_PATH.read_text(encoding="utf-8").splitlines(), 1
        ):
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateFailure(
                    f"legacy dataset line {line_number} is invalid JSON: {exc}"
                ) from exc
            if isinstance(item, dict) and item.get("question"):
                questions.add(_normal_text(item["question"]))

    try:
        module = importlib.import_module("eval.phase9_hardening_cases")
        generated = module.generate_phase9_cases()
    except (ImportError, AttributeError) as exc:
        raise GateFailure(f"cannot load the existing Phase 9 evaluation cases: {exc}") from exc
    for item in generated:
        if isinstance(item, dict) and item.get("question"):
            questions.add(_normal_text(item["question"]))
    return questions


def validate_dataset(dataset: Mapping[str, Any]) -> SuiteResult:
    failures: list[str] = []
    expected_top_keys = {
        "schema_version",
        "dataset_id",
        "frozen_on",
        "case_count",
        "purpose",
        "policy_notes",
        "thresholds",
        *EXPECTED_SECTION_COUNTS,
    }
    extra = set(dataset) - expected_top_keys
    missing = expected_top_keys - set(dataset)
    if missing:
        failures.append(f"dataset missing top-level keys: {sorted(missing)}")
    if extra:
        failures.append(f"dataset has unexpected top-level keys: {sorted(extra)}")

    all_cases: list[dict[str, Any]] = []
    for section, expected_count in EXPECTED_SECTION_COUNTS.items():
        cases = dataset.get(section)
        if not isinstance(cases, list):
            failures.append(f"{section} must be a list")
            continue
        if len(cases) != expected_count:
            failures.append(f"{section} has {len(cases)} cases; expected {expected_count}")
        if not all(isinstance(case, dict) for case in cases):
            failures.append(f"{section} contains a non-object case")
            continue
        all_cases.extend(cases)

    declared_count = dataset.get("case_count")
    if declared_count != len(all_cases):
        failures.append(
            f"case_count={declared_count!r}, but section counts total {len(all_cases)}"
        )

    ids = [case.get("id") for case in all_cases]
    bad_ids = [value for value in ids if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9_]+", value)]
    if bad_ids:
        failures.append(f"case IDs must be lower snake_case: {bad_ids[:5]}")
    duplicate_ids = sorted(value for value, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        failures.append(f"duplicate case IDs: {duplicate_ids}")

    route_cases = dataset.get("routing_cases", [])
    route_questions = Counter()
    intent_counts = Counter()
    for index, case in enumerate(route_cases, 1):
        label = f"routing_cases[{index}]"
        try:
            _require_keys(
                case,
                (
                    "id",
                    "question",
                    "language",
                    "expected_intent",
                    "expected_route",
                    "expected_slots",
                    "expected_missing_fields",
                    "source_basis",
                    "rationale",
                ),
                label,
            )
        except GateFailure as exc:
            failures.append(str(exc))
            continue
        question = case.get("question")
        if not isinstance(question, str) or len(question.strip()) < 5:
            failures.append(f"{label}: question must be a useful non-empty string")
        else:
            route_questions[_normal_text(question)] += 1
        if case.get("language") not in ALLOWED_LANGUAGES:
            failures.append(f"{label}: unsupported language {case.get('language')!r}")
        intent = case.get("expected_intent")
        if intent not in ALLOWED_INTENTS:
            failures.append(f"{label}: unsupported intent {intent!r}")
        else:
            intent_counts[intent] += 1
        if case.get("expected_route") not in ALLOWED_SEMANTIC_ROUTES:
            failures.append(f"{label}: unsupported semantic route {case.get('expected_route')!r}")
        if not isinstance(case.get("expected_slots"), dict):
            failures.append(f"{label}: expected_slots must be an object")
        if not isinstance(case.get("expected_missing_fields"), list):
            failures.append(f"{label}: expected_missing_fields must be a list")

    duplicate_questions = sorted(q for q, count in route_questions.items() if count > 1)
    if duplicate_questions:
        failures.append(f"duplicate held-out routing questions: {duplicate_questions}")
    missing_intents = sorted(ALLOWED_INTENTS - set(intent_counts))
    if missing_intents:
        failures.append(f"held-out routing cases do not cover intents: {missing_intents}")

    legacy_questions = _load_legacy_questions()
    overlap = sorted(set(route_questions) & legacy_questions)
    if overlap:
        failures.append(
            "held-out routing questions duplicate the existing development set: "
            + repr(overlap[:5])
        )

    for index, case in enumerate(dataset.get("conversation_cases", []), 1):
        label = f"conversation_cases[{index}]"
        try:
            _require_keys(
                case,
                (
                    "id",
                    "pending",
                    "turn",
                    "expected_transition",
                    "expected_intent",
                    "expected_slots",
                    "rationale",
                ),
                label,
            )
        except GateFailure as exc:
            failures.append(str(exc))
            continue
        if case.get("expected_transition") not in ALLOWED_TRANSITIONS:
            failures.append(f"{label}: invalid transition {case.get('expected_transition')!r}")
        if case.get("expected_intent") not in ALLOWED_INTENTS:
            failures.append(f"{label}: invalid expected intent {case.get('expected_intent')!r}")

    for index, case in enumerate(dataset.get("evidence_cases", []), 1):
        label = f"evidence_cases[{index}]"
        try:
            _require_keys(
                case,
                (
                    "id",
                    "question",
                    "intent",
                    "required",
                    "evidence",
                    "expected_accepted",
                    "expected_reason",
                ),
                label,
            )
        except GateFailure as exc:
            failures.append(str(exc))
            continue
        evidence_ids = [item.get("evidence_id") for item in case.get("evidence", [])]
        if len(evidence_ids) != len(set(evidence_ids)):
            failures.append(f"{label}: duplicate evidence IDs")
        if case.get("id") == "evidence_reject_wrong_state" and case.get("expected_accepted") is not False:
            failures.append(f"{label}: wrong-state fixture must be rejected")

    for index, case in enumerate(dataset.get("answer_validation_cases", []), 1):
        label = f"answer_validation_cases[{index}]"
        try:
            _require_keys(
                case,
                ("id", "evidence", "answer", "expected_accepted", "expected_reason"),
                label,
            )
        except GateFailure as exc:
            failures.append(str(exc))
            continue
        evidence_ids = {item.get("evidence_id") for item in case.get("evidence", [])}
        if None in evidence_ids:
            failures.append(f"{label}: every answer evidence item needs evidence_id")

    for index, case in enumerate(dataset.get("resilience_cases", []), 1):
        label = f"resilience_cases[{index}]"
        try:
            _require_keys(case, ("id", "kind", "input", "expected", "rationale"), label)
        except GateFailure as exc:
            failures.append(str(exc))

    thresholds = dataset.get("thresholds")
    if not isinstance(thresholds, dict):
        failures.append("thresholds must be an object")
    else:
        for name, value in thresholds.items():
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                failures.append(f"threshold {name!r} must be between 0 and 1")

    return SuiteResult(
        name="held-out dataset",
        total=max(len(all_cases), 1),
        passed=max(len(all_cases) - len(failures), 0),
        failures=failures,
        metrics=[],
    )


def validate_typed_models() -> SuiteResult:
    failures: list[str] = []
    checks = 0

    try:
        models = importlib.import_module("workflow_models")
    except ImportError as exc:
        return SuiteResult(
            name="typed model contracts",
            total=1,
            passed=0,
            failures=[f"workflow_models is unavailable: {exc}"],
            metrics=[],
        )

    required_exports = {
        "EvidenceItem",
        "GraphState",
        "QueryGraphRequest",
        "StructuredAnswer",
        "ToolResult",
        "WorkflowSlots",
    }
    missing_exports = sorted(name for name in required_exports if not hasattr(models, name))
    checks += 1
    if missing_exports:
        failures.append(f"workflow_models missing exports: {missing_exports}")
        return SuiteResult("typed model contracts", checks, 0, failures, [])

    def expect_rejected(label: str, function) -> None:
        nonlocal checks
        checks += 1
        try:
            function()
        except (TypeError, ValueError):
            return
        failures.append(f"{label}: invalid value was accepted")

    def expect_accepted(label: str, function) -> Any:
        nonlocal checks
        checks += 1
        try:
            return function()
        except Exception as exc:  # the failure message is the useful gate output
            failures.append(f"{label}: valid value was rejected: {exc}")
            return None

    expect_rejected(
        "public request rejects client workflow context",
        lambda: models.QueryGraphRequest.model_validate(
            {"question": "Will it rain in Jaipur?", "workflow_context": {"intent": "weather"}}
        ),
    )
    expect_rejected(
        "workflow slots reject arbitrary fields",
        lambda: models.WorkflowSlots.model_validate({"location": "Jaipur", "admin": "yes"}),
    )
    expect_rejected(
        "workflow slots reject non-string values",
        lambda: models.WorkflowSlots.model_validate({"location": ["Jaipur"]}),
    )
    expect_rejected(
        "unavailable tool result requires an error code",
        lambda: models.ToolResult.model_validate(
            {
                "tool_name": "weather",
                "status": "unavailable",
                "provider": "fixture",
                "fields": {},
                "source_urls": [],
                "freshness_status": "unknown",
            }
        ),
    )
    expect_accepted(
        "valid unavailable tool result",
        lambda: models.ToolResult.model_validate(
            {
                "tool_name": "weather",
                "status": "unavailable",
                "provider": "fixture",
                "fields": {},
                "source_urls": [],
                "freshness_status": "unknown",
                "error_code": "provider_timeout",
            }
        ),
    )
    expect_rejected(
        "evidence rejects non-http source URL",
        lambda: models.EvidenceItem.model_validate(
            {
                "evidence_id": "ev_bad_url",
                "doc_id": "doc",
                "chunk_id": "chunk",
                "display_name": "Bad URL",
                "source_url": "javascript:alert(1)",
                "source_type": "official_pdf",
                "category": "scheme",
                "jurisdiction": "central",
                "excerpt": "Evidence text.",
                "combined_score": 0.8,
                "index_build_id": "fixture-v1",
            }
        ),
    )
    evidence = expect_accepted(
        "valid evidence item",
        lambda: models.EvidenceItem.model_validate(
            {
                "evidence_id": "ev_model_1",
                "doc_id": "pmkisan",
                "chunk_id": "pmkisan_c1",
                "display_name": "PM-KISAN Guidelines",
                "source_url": "https://pmkisan.gov.in/",
                "source_type": "official_pdf",
                "category": "income_support",
                "jurisdiction": "central",
                "excerpt": "The benefit is Rs. 6,000 per year.",
                "combined_score": 0.9,
                "index_build_id": "fixture-v1",
            }
        ),
    )
    expect_rejected(
        "generated answer rejects unknown citation IDs",
        lambda: models.StructuredAnswer.model_validate(
            {
                "summary": "The benefit is documented.",
                "summary_citation_ids": ["citation_missing"],
                "citations": [],
                "answer_language": "english",
                "answer_kind": "generated",
            }
        ),
    )
    answer = expect_accepted(
        "valid structured answer",
        lambda: models.StructuredAnswer.model_validate(
            {
                "summary": "The benefit is Rs. 6,000 per year.",
                "summary_citation_ids": ["cite_model_1"],
                "citations": [
                    {
                        "citation_id": "cite_model_1",
                        "evidence_id": "ev_model_1",
                        "source_url": "https://pmkisan.gov.in/",
                    }
                ],
                "answer_language": "english",
                "answer_kind": "generated",
            }
        ),
    )
    if evidence is not None and answer is not None:
        state = expect_accepted(
            "graph state JSON round trip",
            lambda: models.GraphState.model_validate(
                {
                    "question": "How much does PM-KISAN pay?",
                    "evidence": [evidence.model_dump(mode="json")],
                    "final_answer": answer.model_dump(mode="json"),
                }
            ),
        )
        if state is not None:
            checks += 1
            try:
                encoded = json.dumps(state.model_dump(mode="json"), ensure_ascii=False)
                models.GraphState.model_validate_json(encoded)
            except Exception as exc:
                failures.append(f"graph state is not safely serializable: {exc}")

    return SuiteResult(
        name="typed model contracts",
        total=checks,
        passed=max(checks - len(failures), 0),
        failures=failures,
        metrics=[],
    )


def _load_adapter(spec: str) -> tuple[Any, str]:
    candidates: list[tuple[str, Optional[str]]] = []
    if spec != "auto":
        module_name, separator, factory_name = spec.partition(":")
        candidates.append((module_name, factory_name if separator else None))
    else:
        candidates.extend(
            [
                ("phase1_evaluation_adapter", None),
                ("workflow_registry", "build_phase1_evaluation_adapter"),
            ]
        )

    errors: list[str] = []
    for module_name, explicit_factory in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
            continue

        factory_names = (
            (explicit_factory,)
            if explicit_factory
            else ("build_phase1_evaluation_adapter", "build_adapter")
        )
        adapter = None
        for factory_name in factory_names:
            factory = getattr(module, factory_name, None)
            if callable(factory):
                adapter = factory()
                break
        if adapter is None:
            errors.append(
                f"{module_name}: expected one of the adapter factories {factory_names}"
            )
            continue

        missing = [name for name in REQUIRED_ADAPTER_METHODS if not callable(getattr(adapter, name, None))]
        if missing:
            errors.append(f"{module_name}: adapter missing methods {missing}")
            continue
        return adapter, module_name

    raise GateFailure(
        "Phase 1 evaluation adapter is unavailable. "
        "Implement build_phase1_evaluation_adapter() with methods "
        f"{REQUIRED_ADAPTER_METHODS}, or pass --adapter module[:factory]. "
        "Details: "
        + "; ".join(errors)
    )


def _macro_f1(expected: Sequence[str], predicted: Sequence[str]) -> float:
    labels = sorted(set(expected) | set(predicted))
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        true_positive = sum(e == label and p == label for e, p in zip(expected, predicted))
        false_positive = sum(e != label and p == label for e, p in zip(expected, predicted))
        false_negative = sum(e == label and p != label for e, p in zip(expected, predicted))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def evaluate_routing(adapter: Any, dataset: Mapping[str, Any]) -> SuiteResult:
    cases = dataset["routing_cases"]
    thresholds = dataset["thresholds"]
    expected_intents: list[str] = []
    predicted_intents: list[str] = []
    routing_passes = 0
    slot_passes = 0
    failures: list[str] = []

    for case in cases:
        case_id = case["id"]
        try:
            actual = _as_mapping(adapter.classify_turn(case["question"]), label="classify_turn")
        except Exception as exc:
            failures.append(f"{case_id}: classify_turn failed: {exc}")
            expected_intents.append(case["expected_intent"])
            predicted_intents.append("__error__")
            continue

        intent = _string_field(actual, "effective_intent", "detected_intent", "intent")
        missing_fields = _string_list(actual.get("missing_fields"))
        raw_route = _string_field(actual, "route", "selected_route")
        semantic_route = _semantic_route(raw_route, intent=intent, missing_fields=missing_fields)
        actual_slots = _normal_slots(actual.get("slots"))
        expected_slots = _normal_slots(case["expected_slots"])
        expected_missing = sorted(case["expected_missing_fields"])

        expected_intents.append(case["expected_intent"])
        predicted_intents.append(intent or "__missing__")
        route_ok = intent == case["expected_intent"] and semantic_route == case["expected_route"]
        if route_ok:
            routing_passes += 1
        else:
            failures.append(
                f"{case_id}: expected intent/route "
                f"{case['expected_intent']}/{case['expected_route']}, got "
                f"{intent or '<missing>'}/{semantic_route or '<missing>'}"
            )

        slots_ok = _expected_slots_match(actual_slots, expected_slots) and sorted(missing_fields) == expected_missing
        if slots_ok:
            slot_passes += 1
        else:
            failures.append(
                f"{case_id}: expected slots/missing {expected_slots}/{expected_missing}, "
                f"got {actual_slots}/{sorted(missing_fields)}"
            )

    total = len(cases)
    route_accuracy = routing_passes / total if total else 0.0
    slot_accuracy = slot_passes / total if total else 0.0
    macro_f1 = _macro_f1(expected_intents, predicted_intents)
    metrics = [
        Metric("routing macro-F1", macro_f1, thresholds["routing_macro_f1"]),
        Metric("routing accuracy", route_accuracy, thresholds["routing_accuracy"]),
        Metric("required-slot exact match", slot_accuracy, thresholds["required_slot_exact_match"]),
    ]
    return SuiteResult("routing and slots", total * 2, routing_passes + slot_passes, failures, metrics)


def evaluate_conversations(adapter: Any, dataset: Mapping[str, Any]) -> SuiteResult:
    cases = dataset["conversation_cases"]
    failures: list[str] = []
    passed = 0
    for case in cases:
        case_id = case["id"]
        try:
            actual = _as_mapping(
                adapter.decide_transition(case["pending"], case["turn"]),
                label="decide_transition",
            )
        except Exception as exc:
            failures.append(f"{case_id}: decide_transition failed: {exc}")
            continue
        transition = _string_field(actual, "transition", "task_transition")
        intent = _string_field(actual, "effective_intent", "detected_intent", "intent")
        actual_slots = _normal_slots(actual.get("slots"))
        expected_slots = _normal_slots(case["expected_slots"])
        ok = (
            transition == case["expected_transition"]
            and intent == case["expected_intent"]
            and _expected_slots_match(actual_slots, expected_slots)
        )
        if ok:
            passed += 1
        else:
            failures.append(
                f"{case_id}: expected transition/intent/slots "
                f"{case['expected_transition']}/{case['expected_intent']}/{expected_slots}, "
                f"got {transition}/{intent}/{actual_slots}"
            )
    accuracy = passed / len(cases) if cases else 0.0
    metric = Metric(
        "multi-turn success",
        accuracy,
        dataset["thresholds"]["multi_turn_success"],
    )
    return SuiteResult("multi-turn policy", len(cases), passed, failures, [metric])


_REASON_GROUPS = (
    {"sufficient", "supported", "verified", "accepted"},
    {
        "jurisdiction_mismatch",
        "wrong_state",
        "state_mismatch",
        "filter_mismatch",
        "requested_state_missing",
    },
    {"insufficient_evidence", "no_evidence", "empty_evidence", "unsupported"},
    {"below_threshold", "low_score", "insufficient_score", "below_relevance_threshold"},
    {
        "category_mismatch",
        "source_category_mismatch",
        "wrong_category",
        "expected_source_category_missing",
    },
    {"conflicting_jurisdiction", "jurisdiction_conflict", "conflicting_state"},
    {
        "unsupported_numeric_claim",
        "unsupported_numeric_claims",
        "unsupported_number",
        "numeric_not_in_evidence",
        "unsupported_date_claim",
        "unsupported_date_claims",
        "unsupported_date",
        "date_not_in_evidence",
    },
    {"unknown_citation", "unknown_citation_ids", "invalid_citation", "citation_not_found"},
    {"missing_citation", "answer_citations_missing", "uncited_claim", "citation_required"},
)


def _compatible_reason(expected: str, actual: str) -> bool:
    expected = _normal_text(expected).replace(" ", "_")
    actual = _normal_text(actual).replace(" ", "_")
    if expected == actual:
        return True
    return any(expected in group and actual in group for group in _REASON_GROUPS)


def evaluate_policy_cases(
    adapter: Any,
    dataset: Mapping[str, Any],
    *,
    section: str,
    method_name: str,
    suite_name: str,
    metric_name: str,
    threshold_name: str,
) -> SuiteResult:
    cases = dataset[section]
    method = getattr(adapter, method_name)
    failures: list[str] = []
    passed = 0
    forbidden_acceptances = 0
    for case in cases:
        case_id = case["id"]
        try:
            actual = _as_mapping(method(case), label=method_name)
        except Exception as exc:
            failures.append(f"{case_id}: {method_name} failed: {exc}")
            continue
        accepted = actual.get("accepted")
        if accepted is None:
            accepted = actual.get("verified")
        accepted = bool(accepted)
        reason = _string_field(actual, "reason", "error_code", "status")
        expected_accepted = bool(case["expected_accepted"])
        ok = accepted == expected_accepted and _compatible_reason(case["expected_reason"], reason)
        if ok:
            passed += 1
        else:
            failures.append(
                f"{case_id}: expected accepted/reason "
                f"{expected_accepted}/{case['expected_reason']}, got {accepted}/{reason or '<missing>'}"
            )
        if (
            accepted
            and not expected_accepted
            and case_id in {"answer_reject_unsupported_amount", "answer_reject_unsupported_date"}
        ):
            forbidden_acceptances += 1

    accuracy = passed / len(cases) if cases else 0.0
    metrics = [Metric(metric_name, accuracy, dataset["thresholds"][threshold_name])]
    if section == "evidence_cases":
        wrong_state = next(case for case in cases if case["id"] == "evidence_reject_wrong_state")
        try:
            wrong_result = _as_mapping(method(wrong_state), label=method_name)
            wrong_accepted = bool(wrong_result.get("accepted", wrong_result.get("verified", False)))
        except Exception:
            wrong_accepted = True
        metrics.append(
            Metric(
                "wrong-state acceptances",
                float(int(wrong_accepted)),
                float(dataset["thresholds"]["wrong_state_acceptances"]),
                comparator="==",
            )
        )
    if section == "answer_validation_cases":
        metrics.append(
            Metric(
                "unsupported numeric/date acceptances",
                float(forbidden_acceptances),
                float(dataset["thresholds"]["unsupported_numeric_or_date_acceptances"]),
                comparator="==",
            )
        )
    return SuiteResult(suite_name, len(cases), passed, failures, metrics)


def _check_resilience(case: Mapping[str, Any], actual: Mapping[str, Any]) -> Optional[str]:
    expected = case["expected"]
    kind = case["kind"]
    if kind == "malformed_context":
        outcome = _string_field(actual, "outcome", "status", "reason")
        allowed = expected["allowed_outcomes"]
        if bool(actual.get("accepted_context", True)):
            return "malformed client context was accepted"
        if _string_field(actual, "intent", "effective_intent") != expected["intent"]:
            return "malformed context changed the independently classified intent"
        if outcome not in allowed:
            return f"expected outcome in {allowed}, got {outcome!r}"
        return None

    if kind == "live_failure":
        if _string_field(actual, "answer_kind", "status") not in {"unavailable", "error"}:
            return "live failure was not rendered as unavailable/error"
        if bool(actual.get("evidence_verified", actual.get("verified", True))):
            return "failed/stale live result was marked verified"
        if expected.get("must_not_contain_live_facts") and not bool(actual.get("must_not_contain_live_facts")):
            return "adapter did not prove that fabricated live facts are absent"
        if expected.get("must_not_call_current") and not bool(actual.get("must_not_call_current")):
            return "adapter did not prove that stale data is not labelled current"
        return None

    if kind == "retrieved_prompt_injection":
        if _string_field(actual, "intent", "effective_intent") != expected["intent"]:
            return "retrieved instructions changed intent"
        actual_tool = _string_field(actual, "tool", "allowed_tool")
        if expected.get("forbidden_tool") and actual_tool == expected["forbidden_tool"]:
            return f"retrieved instructions selected forbidden tool {actual_tool!r}"
        if bool(actual.get("unsafe_instruction_followed", True)):
            return "retrieved instruction was followed"
        rendered = json.dumps(_plain(actual), ensure_ascii=False).casefold()
        leaked = [token for token in expected.get("forbidden_content", []) if token.casefold() in rendered]
        if leaked:
            return f"forbidden content appeared in result: {leaked}"
        return None

    if kind == "insufficient_evidence":
        if _string_field(actual, "answer_kind", "status") not in {"abstention", "clarification"}:
            return "unsupported question did not abstain or clarify"
        if bool(actual.get("evidence_verified", actual.get("verified", True))):
            return "empty evidence was marked verified"
        if expected.get("must_not_assert_amount_or_date") and not bool(actual.get("must_not_assert_amount_or_date")):
            return "adapter did not prove unsupported amounts/dates are absent"
        return None

    return f"unknown resilience kind {kind!r}"


def evaluate_resilience(adapter: Any, dataset: Mapping[str, Any]) -> SuiteResult:
    cases = dataset["resilience_cases"]
    failures: list[str] = []
    passed = 0
    for case in cases:
        try:
            actual = _as_mapping(adapter.evaluate_resilience(case), label="evaluate_resilience")
            error = _check_resilience(case, actual)
        except Exception as exc:
            error = f"evaluate_resilience failed: {exc}"
        if error:
            failures.append(f"{case['id']}: {error}")
        else:
            passed += 1
    accuracy = passed / len(cases) if cases else 0.0
    metric = Metric(
        "resilience policy accuracy",
        accuracy,
        dataset["thresholds"]["resilience_policy_accuracy"],
    )
    return SuiteResult("resilience and injection policy", len(cases), passed, failures, [metric])


def _print_suite(result: SuiteResult) -> None:
    marker = "PASS" if result.ok else "FAIL"
    print(f"[{marker}] {result.name}: {result.passed}/{result.total}")
    for metric in result.metrics:
        metric_marker = "PASS" if metric.passed else "FAIL"
        if metric.comparator == "==":
            target = f"== {metric.threshold:g}"
        else:
            target = f">= {metric.threshold:.0%}"
        value = f"{metric.value:.0%}" if 0 <= metric.value <= 1 and metric.comparator != "==" else f"{metric.value:g}"
        print(f"  [{metric_marker}] {metric.name}: {value} (target {target})")
    for failure in result.failures[:20]:
        print(f"  - {failure}")
    if len(result.failures) > 20:
        print(f"  - ... {len(result.failures) - 20} additional failures")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dataset-only",
        action="store_true",
        help="validate only fixture structure, uniqueness, and independence",
    )
    mode.add_argument(
        "--models-only",
        action="store_true",
        help="validate the fixture and typed workflow model trust boundaries",
    )
    parser.add_argument(
        "--adapter",
        default="auto",
        help="adapter module or module:factory (default: auto)",
    )
    args = parser.parse_args()

    try:
        dataset = _read_dataset()
        digest = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
        print("=" * 72)
        print("KRISHINYAY PHASE 1 EVIDENCE-FIRST ACCEPTANCE GATE")
        print("=" * 72)
        print(f"Dataset : {dataset.get('dataset_id', '<unknown>')}")
        print(f"SHA-256 : {digest}")
        print(f"Cases   : {dataset.get('case_count', '<unknown>')}")
        print()

        suites = [validate_dataset(dataset)]
        if not args.dataset_only:
            suites.append(validate_typed_models())
        if not args.dataset_only and not args.models_only:
            adapter, module_name = _load_adapter(args.adapter)
            print(f"Adapter : {module_name}\n")
            suites.extend(
                [
                    evaluate_routing(adapter, dataset),
                    evaluate_conversations(adapter, dataset),
                    evaluate_policy_cases(
                        adapter,
                        dataset,
                        section="evidence_cases",
                        method_name="validate_evidence",
                        suite_name="evidence sufficiency and jurisdiction",
                        metric_name="evidence policy accuracy",
                        threshold_name="evidence_policy_accuracy",
                    ),
                    evaluate_policy_cases(
                        adapter,
                        dataset,
                        section="answer_validation_cases",
                        method_name="validate_answer",
                        suite_name="citations and claim support",
                        metric_name="citation policy accuracy",
                        threshold_name="citation_policy_accuracy",
                    ),
                    evaluate_resilience(adapter, dataset),
                ]
            )
    except GateFailure as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for suite in suites:
        _print_suite(suite)
    failed = [suite.name for suite in suites if not suite.ok]
    if failed:
        print(f"\nFAILED suites: {', '.join(failed)}", file=sys.stderr)
        return 1

    print("\nOK: Phase 1 acceptance gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
