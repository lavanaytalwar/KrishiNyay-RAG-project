#!/usr/bin/env python3
"""Offline integration gate for the compiled Phase 1 LangGraph runtime.

This validator deliberately uses a tiny deterministic RAG double.  It tests
graph topology and SQLite conversation semantics without loading embeddings,
calling an LLM, or accessing a live-data provider.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("LLM_PROVIDER", "template")

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import ValidationError

from workflow_graph import WorkflowGraphRuntime, canonical_conversation_id
from workflow_models import (
    IntentName,
    QueryGraphRequest,
    RouteName,
    TaskTransition,
    WorkflowStatus,
)


class OfflineStore:
    def stats(self) -> dict[str, Any]:
        return {
            "embedding_backend": "offline-test-embedding",
            "retrieval_mode": "hybrid",
            "total_chunks": 1,
        }


class OfflineChain:
    """Small source-grounded chain implementing the WorkflowNodes adapter."""

    llm_provider = "offline-test-generator"
    store = OfflineStore()

    @staticmethod
    def _record() -> dict[str, Any]:
        return {
            "id": "pmkisan_guidelines_chunk_1",
            "chunk_id": "pmkisan_guidelines_chunk_1",
            "doc_id": "pmkisan_guidelines",
            "display": "PM-KISAN official guidelines",
            "url": "https://pmkisan.gov.in/",
            "similarity": 0.95,
            "vector_score": 0.95,
            "lexical_score": 0.90,
            "hybrid_score": 0.95,
            "combined_score": 0.95,
            "category": "income_support",
            "state": "central",
            "source": "official_guideline",
            "doc_type": "scheme",
            "text": (
                "Eligible landholding farmer families receive Rs 6,000 per year "
                "in three installments, subject to the official exclusions."
            ),
            "index_build_id": "offline-phase1-build-v2",
            "section": "Benefits",
        }

    def retrieve(
        self,
        question: str,
        *,
        n_results: int = 4,
        category: str = None,
        state: str = None,
    ) -> dict[str, Any]:
        del question, n_results, category, state
        record = self._record()
        return {"results": [record], "sources": [record]}

    def generate_from_results(
        self,
        *,
        question: str,
        results: list[dict[str, Any]],
        answer_language: str = None,
    ) -> dict[str, Any]:
        del question
        if not results:
            raise AssertionError("generator must never run without verified evidence")
        return {
            "structured_answer": {
                "summary": (
                    "Eligible landholding farmer families receive Rs 6,000 per year "
                    "in three installments, subject to the official exclusions."
                ),
                "summary_citation_ids": ["cite_1"],
                "eligibility": [],
                "documents": [],
                "steps": [],
                "warnings": [],
                "next_action": {
                    "text": "Verify eligibility in the official PM-KISAN guidelines.",
                    "citation_ids": ["cite_1"],
                },
                "citations": [
                    {
                        "citation_id": "cite_1",
                        "evidence_id": "ev_1",
                        "label": "PM-KISAN official guidelines",
                        "source_url": "https://pmkisan.gov.in/",
                        "section": "Benefits",
                    }
                ],
                "answer_language": answer_language or "english",
                "answer_kind": "generated",
            }
        }


class Gate:
    def __init__(self) -> None:
        self.checks = 0

    def require(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            raise AssertionError(message)

    def rejects(self, function, message: str) -> None:
        self.checks += 1
        try:
            function()
        except (ValidationError, TypeError, ValueError):
            return
        raise AssertionError(message)


def _edge_pairs(runtime: WorkflowGraphRuntime) -> set[tuple[str, str]]:
    return {(edge.source, edge.target) for edge in runtime.graph.get_graph().edges}


def run() -> int:
    gate = Gate()
    chain = OfflineChain()

    legacy = canonical_conversation_id("web-phase1-offline")
    gate.require(isinstance(legacy, UUID) and legacy.version == 5, "legacy IDs must map to UUID5")
    gate.require(
        canonical_conversation_id("web-phase1-offline") == legacy,
        "legacy conversation mapping must be deterministic",
    )
    native = uuid4()
    gate.require(canonical_conversation_id(native) == native, "native UUIDs must pass through")

    gate.rejects(
        lambda: QueryGraphRequest.model_validate(
            {
                "question": "weather tomorrow",
                "workflow_context": {
                    "intent": "weather",
                    "location": "attacker-controlled",
                },
            }
        ),
        "public request accepted a client-owned workflow context",
    )

    with tempfile.TemporaryDirectory(prefix="krishinyay-phase1-graph-") as directory:
        database = Path(directory) / "workflow.sqlite3"
        runtime = WorkflowGraphRuntime(lambda: chain, db_path=database)
        try:
            serializer = runtime._checkpointer.serde
            gate.require(
                isinstance(serializer, JsonPlusSerializer),
                "SQLite checkpointer must use JsonPlusSerializer",
            )
            gate.require(
                getattr(serializer, "pickle_fallback", None) is False,
                "checkpoint pickle fallback must remain disabled",
            )

            graph = runtime.graph.get_graph()
            expected_nodes = {
                "interpret",
                "clarify",
                "cancel",
                "retrieve",
                "validate_evidence",
                "generate",
                "validate_claims",
                "dynamic",
                "system_info",
                "fallback",
                "abstain",
            }
            gate.require(expected_nodes.issubset(set(graph.nodes)), "compiled graph is missing Phase 1 nodes")
            required_edges = {
                ("__start__", "interpret"),
                ("retrieve", "validate_evidence"),
                ("validate_evidence", "generate"),
                ("validate_evidence", "abstain"),
                ("generate", "validate_claims"),
                ("validate_claims", "abstain"),
                ("validate_claims", "__end__"),
            }
            gate.require(
                required_edges.issubset(_edge_pairs(runtime)),
                "compiled graph does not enforce evidence-before-generation topology",
            )

            gate.rejects(
                lambda: runtime.invoke_state(
                    {
                        "question": "weather tomorrow",
                        "workflow_context": {"pending_task": {"intent": "weather"}},
                    }
                ),
                "runtime accepted a client-owned workflow context",
            )

            direct = runtime.invoke(
                QueryGraphRequest(question="How much PM-KISAN support is available?")
            )
            gate.require(direct.status == WorkflowStatus.COMPLETE, "static graph path did not complete")
            gate.require(direct.route == RouteName.RAG, "static question did not use the RAG route")
            gate.require(
                [event.node_name for event in direct.node_trace]
                == [
                    "interpret",
                    "retrieve",
                    "validate_evidence",
                    "generate",
                    "validate_claims",
                ],
                "static graph trace does not match the compiled evidence-first path",
            )
            gate.require(
                bool(direct.answer and direct.answer.citations and direct.evidence),
                "completed static response is missing evidence or citations",
            )

            pending = runtime.invoke_state(
                QueryGraphRequest(question="Am I eligible for this scheme?")
            )
            continuation_id = pending.conversation_id
            gate.require(
                pending.status == WorkflowStatus.AWAITING_INPUT
                and pending.pending_task is not None
                and pending.missing_fields == ["scheme_or_state"],
                "clarification did not create a typed server-owned pending task",
            )
            gate.require(
                [event.node_name for event in pending.node_trace] == ["interpret", "clarify"],
                "clarification trace is incomplete",
            )

            isolated_id = uuid4()
            isolated = runtime.invoke_state(
                QueryGraphRequest(question="Which model are you using?", conversation_id=isolated_id)
            )
            gate.require(
                isolated.task_transition == TaskTransition.NEW
                and isolated.effective_intent == IntentName.SYSTEM_INFO
                and isolated.pending_task is None,
                "pending state leaked into a different conversation",
            )
            gate.require(
                runtime.get_state(continuation_id).pending_task is not None,
                "isolated conversation changed the original pending task",
            )
        finally:
            runtime.close()

        gate.require(database.exists() and database.stat().st_size > 0, "SQLite checkpoint was not created")

        # Reopen the same database to prove continuation is checkpoint-backed,
        # rather than process memory held by WorkflowNodes or the RAG double.
        runtime = WorkflowGraphRuntime(lambda: chain, db_path=database)
        try:
            continued = runtime.invoke_state(
                QueryGraphRequest(question="PM-KISAN", conversation_id=continuation_id)
            )
            gate.require(
                continued.task_transition == TaskTransition.CONTINUE,
                "pending task did not continue after SQLite runtime restart",
            )
            gate.require(
                continued.status == WorkflowStatus.COMPLETE
                and continued.pending_task is None
                and continued.final_answer is not None,
                "continued static task did not finish and clear pending state",
            )
            gate.require(
                runtime.get_state(continuation_id).turn_id == continued.turn_id,
                "latest persisted checkpoint does not match the completed turn",
            )
            gate.require(
                [event.node_name for event in continued.node_trace]
                == [
                    "interpret",
                    "retrieve",
                    "validate_evidence",
                    "generate",
                    "validate_claims",
                ],
                "new-turn node trace retained stale events or missed executed nodes",
            )

            cancel_id = uuid4()
            awaiting_cancel = runtime.invoke_state(
                QueryGraphRequest(question="weather tomorrow", conversation_id=cancel_id)
            )
            gate.require(
                awaiting_cancel.pending_task is not None,
                "weather clarification did not persist a pending task",
            )
            cancelled = runtime.invoke_state(
                QueryGraphRequest(question="cancel", conversation_id=cancel_id)
            )
            gate.require(
                cancelled.status == WorkflowStatus.CANCELLED
                and cancelled.task_transition == TaskTransition.CANCEL
                and cancelled.pending_task is None,
                "cancel did not clear the server-owned task",
            )
            gate.require(
                [event.node_name for event in cancelled.node_trace] == ["interpret", "cancel"],
                "cancel trace is incomplete",
            )
            gate.require(runtime.delete_conversation(cancel_id), "existing conversation was not deleted")
            gate.require(runtime.get_state(cancel_id) is None, "deleted checkpoint is still readable")
            gate.require(
                runtime.delete_conversation(cancel_id) is False,
                "deleting an absent conversation should report false",
            )
        finally:
            runtime.close()

    print(f"Phase 1 compiled graph gate: {gate.checks}/{gate.checks} checks passed")
    print("  topology: evidence before generation, claim gate before completion")
    print("  persistence: SQLite restart continuation and trace persistence passed")
    print("  isolation: typed request boundary and per-conversation state passed")
    print("  safety: pickle fallback disabled; cancel/delete semantics passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
