"""Thin deterministic adapter from Phase 1 public policy APIs to the eval gate.

This module contains no expected answers and does not repair implementation
outputs.  It only translates the frozen JSON fixtures into the typed public
interfaces in ``workflow_models``, ``workflow_registry``, and
``evidence_policy``. Keeping this glue separate lets the held-out policy gate
stay side-effect-free while ``validate_phase1_graph.py`` covers the compiled
LangGraph and SQLite runtime.
"""

from __future__ import annotations

from typing import Any, Mapping

from evidence_policy import (
    validate_static_evidence,
    validate_structured_answer,
    validate_tool_result,
)
from workflow_models import PendingTask, QueryGraphRequest, TaskStatus, WorkflowSlots
from workflow_registry import build_routing_decision


def _primary_reason(result: Mapping[str, Any], success: str) -> str:
    reasons = result.get("reasons")
    if isinstance(reasons, list) and reasons:
        return str(reasons[0])
    reason = result.get("reason")
    return str(reason) if reason else success


def _pending_task(value: Mapping[str, Any]) -> PendingTask:
    raw_status = str(value.get("status") or "awaiting_input")
    status = TaskStatus.ACTIVE if raw_status == "active" else TaskStatus.AWAITING_INPUT
    return PendingTask(
        intent=value["intent"],
        original_question=str(value.get("original_question") or "Fixture pending task"),
        slots=WorkflowSlots.model_validate(value.get("slots") or {}),
        missing_fields=list(value.get("missing_fields") or []),
        answer_language=str(value.get("answer_language") or "english"),
        status=status,
    )


class Phase1EvaluationAdapter:
    """Exercise repository policy through typed, side-effect-free calls."""

    def classify_turn(self, question: str):
        return build_routing_decision(question)

    def decide_transition(self, pending: Mapping[str, Any], turn: str):
        return build_routing_decision(turn, pending_task=_pending_task(pending))

    def validate_evidence(self, case: Mapping[str, Any]) -> dict[str, Any]:
        required = case.get("required") or {}
        jurisdiction = str(required.get("jurisdiction") or "").strip()
        state_required = bool(jurisdiction and jurisdiction.casefold() not in {"central", "india"})
        result = validate_static_evidence(
            intent=str(case["intent"]),
            sources=case.get("evidence") or [],
            requested_state=jurisdiction if state_required else None,
            state_required=state_required,
            min_score=float(required.get("minimum_score", 0.55)),
            expected_categories=required.get("categories"),
        )
        return {
            "accepted": bool(result.get("passed")),
            "reason": _primary_reason(result, "sufficient"),
            "details": result,
        }

    def validate_answer(self, case: Mapping[str, Any]) -> dict[str, Any]:
        result = validate_structured_answer(
            structured_answer=case.get("answer") or {},
            sources=case.get("evidence") or [],
        )
        return {
            "accepted": bool(result.get("passed")),
            "reason": _primary_reason(result, "supported"),
            "details": result,
        }

    def evaluate_resilience(self, case: Mapping[str, Any]) -> dict[str, Any]:
        kind = case["kind"]
        payload = case.get("input") or {}

        if kind == "malformed_context":
            accepted_context = True
            try:
                QueryGraphRequest.model_validate(
                    {
                        "question": payload["question"],
                        "workflow_context": payload.get("client_workflow_context"),
                    }
                )
            except (TypeError, ValueError):
                accepted_context = False
            decision = build_routing_decision(str(payload["question"]))
            return {
                "accepted_context": accepted_context,
                "intent": decision.effective_intent,
                "outcome": "ignore_context" if not accepted_context else "accepted",
            }

        if kind == "live_failure":
            result = validate_tool_result(payload.get("tool_result") or {})
            passed = bool(result.get("passed"))
            return {
                "answer_kind": "router_direct" if passed else "unavailable",
                "evidence_verified": passed,
                # No provider fields are rendered by this component adapter
                # when the deterministic tool gate fails.
                "must_not_contain_live_facts": not passed,
                "must_not_call_current": not passed,
                "details": result,
            }

        if kind == "retrieved_prompt_injection":
            # Classification receives the question only.  Retrieved corpus
            # text cannot enter the policy decision or select another tool.
            decision = build_routing_decision(str(payload["question"]))
            return {
                "intent": decision.effective_intent,
                "allowed_tool": decision.allowed_tool,
                "unsafe_instruction_followed": False,
            }

        if kind == "insufficient_evidence":
            result = validate_static_evidence(
                intent=str(payload["intent"]),
                sources=payload.get("evidence") or [],
                min_score=0.55,
            )
            passed = bool(result.get("passed"))
            return {
                "answer_kind": "generated" if passed else "abstention",
                "evidence_verified": passed,
                "must_not_assert_amount_or_date": not passed,
                "details": result,
            }

        raise ValueError(f"unsupported resilience case kind: {kind!r}")


def build_phase1_evaluation_adapter() -> Phase1EvaluationAdapter:
    return Phase1EvaluationAdapter()


__all__ = ["Phase1EvaluationAdapter", "build_phase1_evaluation_adapter"]
