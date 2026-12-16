"""Focused, offline validation for Phase 1 models and routing policy."""

from __future__ import annotations

import json
from datetime import timedelta

from pydantic import ValidationError

from workflow_models import (
    AnswerKind,
    AnswerSectionItem,
    Citation,
    EvidenceItem,
    GraphState,
    IntentName,
    NodeTraceEvent,
    PendingTask,
    QueryGraphRequest,
    QueryGraphResponse,
    RouteName,
    StructuredAnswer,
    TaskTransition,
    ToolResult,
    ToolStatus,
    TraceStatus,
    WorkflowSlots,
    WorkflowStatus,
    utc_now,
)
from workflow_registry import (
    INTENT_REGISTRY,
    build_routing_decision,
    classify_intent,
    decide_task_transition,
    extract_slots,
    pending_task_from_decision,
)


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def assert_raises(error_type, function, *args, **kwargs) -> None:
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__} from {function.__name__}")


def test_intent_registry_and_slots() -> None:
    assert_true(len(INTENT_REGISTRY) == len(IntentName), "every intent must have exactly one spec")
    cases = [
        ("Which model are you using?", IntentName.SYSTEM_INFO),
        ("Mera PM-KISAN beneficiary status kya hai?", IntentName.PMKISAN_STATUS),
        ("PM-KISAN mein kitne paise milte hain?", IntentName.STATIC_SCHEME),
        ("Does PM-KISAN pay in three instalments or one payment?", IntentName.STATIC_SCHEME),
        ("Kal baarish hogi kya, spraying karu?", IntentName.WEATHER),
        ("Aaj mandi bhav kya hai?", IntentName.MANDI_PRICE),
        ("Am I eligible?", IntentName.SCHEME_ELIGIBILITY),
        ("Am I eligible for PMFBY in Maharashtra?", IntentName.SCHEME_ELIGIBILITY),
        ("How do I claim PMFBY crop insurance?", IntentName.INSURANCE),
        ("What is the KCC interest rate?", IntentName.CREDIT),
        ("What compensation applies to land acquisition?", IntentName.LEGAL_RIGHTS),
        ("Tell me a joke", IntentName.OUT_OF_SCOPE),
        ("Hello there", IntentName.UNKNOWN),
    ]
    for question, expected in cases:
        actual = classify_intent(question)
        assert_true(actual == expected, f"{question!r}: expected {expected}, got {actual}")

    slots = extract_slots("PMFBY for cotton in Maharashtra during kharif")
    assert_true(slots.scheme == "PMFBY", "scheme alias should normalize")
    assert_true(slots.state == "Maharashtra", "state alias should normalize")
    assert_true(slots.commodity == "Cotton", "commodity alias should normalize")
    assert_true(slots.crop == "Cotton", "commodity should provide a crop hint")
    assert_true(slots.season == "Kharif", "season alias should normalize")

    weather = build_routing_decision("Kal baarish hogi kya, spraying karu?")
    assert_true(weather.route == RouteName.WORKFLOW, "missing weather location must clarify")
    assert_true(weather.missing_fields == ["location"], "weather should request location")
    assert_true(weather.allowed_tool is None, "missing slots must not authorize tool execution")

    mandi = build_routing_decision("Aaj soybean ka mandi bhav kya hai?")
    assert_true(mandi.route == RouteName.DYNAMIC_ROUTER, "complete mandi request should be live")
    assert_true(mandi.allowed_tool == "mandi", "mandi route should authorize only mandi tool")
    assert_true(mandi.slots.commodity == "Soyabean", "soybean alias should normalize")


def test_server_owned_task_transitions() -> None:
    first = build_routing_decision("Kal baarish hogi kya, spraying karu?")
    pending = pending_task_from_decision(
        first,
        original_question="Kal baarish hogi kya, spraying karu?",
        answer_language="hinglish",
    )

    jaipur = build_routing_decision("Jaipur", pending_task=pending)
    assert_true(jaipur.transition == TaskTransition.CONTINUE, "valid location should continue weather")
    assert_true(jaipur.effective_intent == IntentName.WEATHER, "continued task should retain weather")
    assert_true(jaipur.slots.location == "Jaipur", "continued task should fill location")
    assert_true(jaipur.allowed_tool == "weather", "completed weather slots should allow weather tool")

    status = build_routing_decision(
        "Mera PM-KISAN beneficiary status kya hai?",
        pending_task=pending,
    )
    assert_true(status.transition == TaskTransition.SWITCH, "explicit status query should switch task")
    assert_true(status.effective_intent == IntentName.PMKISAN_STATUS, "new intent must override stale task")
    assert_true(status.allowed_tool == "pmkisan_portal", "status can use only official portal tool")

    yes_slots = extract_slots("yes")
    transition = decide_task_transition(
        "yes",
        IntentName.UNKNOWN,
        pending_task=pending,
        turn_slots=yes_slots,
    )
    assert_true(transition == TaskTransition.SWITCH, "arbitrary short reply must not become a location")

    cancel = build_routing_decision("rehne do", pending_task=pending)
    assert_true(cancel.transition == TaskTransition.CANCEL, "cancel phrase should clear pending task")
    assert_true(cancel.allowed_tool is None, "cancel must never execute a tool")

    eligibility = build_routing_decision("Am I eligible?")
    eligibility_pending = pending_task_from_decision(
        eligibility,
        original_question="Am I eligible?",
        answer_language="english",
    )
    scheme_reply = build_routing_decision("PMFBY in Maharashtra", pending_task=eligibility_pending)
    assert_true(scheme_reply.transition == TaskTransition.CONTINUE, "slot-only scheme reply should continue")
    assert_true(
        scheme_reply.effective_intent == IntentName.SCHEME_ELIGIBILITY,
        "eligibility context should be retained for a slot-only reply",
    )
    assert_true(scheme_reply.slots.scheme == "PMFBY", "scheme reply should fill scheme")

    claim = build_routing_decision(
        "How do I claim PMFBY after flood damage?",
        pending_task=eligibility_pending,
    )
    assert_true(claim.transition == TaskTransition.SWITCH, "independent claim question should switch")
    assert_true(claim.effective_intent == IntentName.INSURANCE, "claim should route to insurance RAG")

    assert_raises(
        TypeError,
        build_routing_decision,
        "Jaipur",
        pending_task={"intent": "weather"},
    )
    assert_raises(TypeError, extract_slots, "Jaipur", hints={"location": "Jaipur"})


def _sample_evidence() -> EvidenceItem:
    return EvidenceItem(
        evidence_id="ev_1",
        doc_id="pmkisan_faq",
        chunk_id="pmkisan_faq_c1",
        display_name="PM-KISAN FAQ",
        source_url="https://pmkisan.gov.in/Documents/FAQPMKISAN.PDF",
        source_type="official_pdf",
        category="income_support",
        jurisdiction="central",
        page=1,
        excerpt="Eligible farmer families receive support subject to scheme exclusions.",
        vector_score=0.91,
        lexical_score=0.52,
        combined_score=1.12,
        index_build_id="index_2026_07_12",
    )


def _sample_answer() -> StructuredAnswer:
    citation = Citation(
        citation_id="cite_1",
        evidence_id="ev_1",
        label="PM-KISAN FAQ, page 1",
        source_url="https://pmkisan.gov.in/Documents/FAQPMKISAN.PDF",
        page=1,
    )
    return StructuredAnswer(
        summary="Eligible farmer families may receive PM-KISAN support, subject to exclusions.",
        summary_citation_ids=["cite_1"],
        eligibility=[
            AnswerSectionItem(
                text="Check the official exclusion criteria.",
                citation_ids=["cite_1"],
            )
        ],
        citations=[citation],
        answer_language="english",
        answer_kind=AnswerKind.GENERATED,
    )


def test_serializable_evidence_contracts() -> None:
    evidence = _sample_evidence()
    answer = _sample_answer()
    now = utc_now()
    trace = NodeTraceEvent(
        node_name="validate_evidence",
        status=TraceStatus.COMPLETED,
        started_at=now - timedelta(milliseconds=5),
        completed_at=now,
        evidence_ids_consumed=["ev_1"],
        decision_summary="required source and jurisdiction matched",
    )
    state = GraphState(
        question="Who is eligible for PM-KISAN?",
        n_results=4,
        detected_intent=IntentName.SCHEME_ELIGIBILITY,
        effective_intent=IntentName.SCHEME_ELIGIBILITY,
        selected_route=RouteName.RAG,
        evidence=[evidence],
        final_answer=answer,
        node_trace=[trace],
        status=WorkflowStatus.COMPLETE,
    )
    encoded = json.dumps(state.json_dict())
    restored = GraphState.model_validate_json(encoded)
    response = QueryGraphResponse.from_state(restored)
    assert_true(response.answer is not None, "final structured answer should survive JSON round-trip")
    assert_true(response.evidence[0].evidence_id == "ev_1", "evidence should survive JSON round-trip")
    assert_true(trace.duration_ms is not None and trace.duration_ms >= 5, "trace duration should derive")

    tool = ToolResult(
        tool_name="weather",
        status=ToolStatus.SUCCESS,
        provider="Open-Meteo",
        fields={"temperature_c": 31.0, "location": "Jaipur"},
        units={"temperature_c": "°C"},
        source_urls=["https://api.open-meteo.com/"],
    )
    json.dumps(tool.json_dict())

    bad_citation = Citation(citation_id="cite_bad", evidence_id="ev_missing")
    bad_answer = StructuredAnswer(
        summary="Unsupported summary.",
        summary_citation_ids=["cite_bad"],
        citations=[bad_citation],
        answer_kind=AnswerKind.GENERATED,
    )
    assert_raises(
        ValidationError,
        GraphState,
        question="Unsupported answer?",
        evidence=[evidence],
        final_answer=bad_answer,
    )
    assert_raises(
        ValidationError,
        StructuredAnswer,
        summary="Generated but uncited.",
        answer_kind=AnswerKind.GENERATED,
    )
    assert_raises(
        ValidationError,
        EvidenceItem,
        evidence_id="ev_2",
        doc_id="doc",
        chunk_id="chunk",
        display_name="Bad URL",
        source_url="javascript:alert(1)",
        source_type="official_pdf",
        category="scheme",
        excerpt="text",
        index_build_id="index_1",
    )
    assert_raises(
        ValidationError,
        ToolResult,
        tool_name="mandi",
        status=ToolStatus.UNAVAILABLE,
        provider="data.gov.in",
    )


def test_public_request_rejects_client_state() -> None:
    request = QueryGraphRequest(question="Weather in Jaipur", location="Jaipur")
    assert_true(request.slot_hints().location == "Jaipur", "explicit input hint should be typed")
    assert_raises(
        ValidationError,
        QueryGraphRequest,
        question="Weather in Jaipur",
        workflow_context={"pending": {"intent": "weather"}},
    )
    assert_raises(ValidationError, QueryGraphRequest, question="Weather in Jaipur", n_results=99)
    assert_raises(ValidationError, WorkflowSlots, location="Pune\x00override")


def main() -> None:
    tests = [
        test_intent_registry_and_slots,
        test_server_owned_task_transitions,
        test_serializable_evidence_contracts,
        test_public_request_rejects_client_state,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"Phase 1 typed-foundation validation passed ({len(tests)} groups).")


if __name__ == "__main__":
    main()
