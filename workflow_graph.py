"""Persistent, server-owned LangGraph runtime for the Phase 1 workflow.

Only validated request fields enter the graph.  Conversation continuation is
loaded from the local SQLite checkpointer, and only the typed ``PendingTask``
from the previous checkpoint is carried into a new turn.  In particular, no
browser-provided workflow/state dictionary is accepted or merged here.

The SQLite saver deliberately uses ``JsonPlusSerializer`` with pickle fallback
disabled.  Checkpoints therefore remain data, not an executable deserialization
surface.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Union
from uuid import UUID, uuid4, uuid5

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from workflow_models import (
    GraphState,
    QueryGraphRequest,
    QueryGraphResponse,
    utc_now,
)


DEFAULT_WORKFLOW_DB_PATH = "data/workflow_checkpoints.sqlite3"
WORKFLOW_DB_ENV = "WORKFLOW_DB_PATH"

# A fixed, application-specific namespace gives legacy browser conversation
# labels a deterministic UUID without storing the original label in a graph
# checkpoint.  Native UUIDs pass through unchanged.
_LEGACY_CONVERSATION_NAMESPACE = UUID("8933c6d6-a328-5abc-940d-c72df29ab8e5")


ChainProvider = Callable[[], Any]


class WorkflowNodeSet(Protocol):
    """Structural contract used by :func:`build_workflow_graph`.

    ``WorkflowNodes`` implements this protocol.  Keeping the builder structural
    also makes the routing topology independently smoke-testable with small
    deterministic node doubles.
    """

    def interpret(self, state: GraphState) -> dict[str, Any]: ...

    def clarify(self, state: GraphState) -> dict[str, Any]: ...

    def cancel(self, state: GraphState) -> dict[str, Any]: ...

    def retrieve(self, state: GraphState) -> dict[str, Any]: ...

    def validate_evidence_node(self, state: GraphState) -> dict[str, Any]: ...

    def generate(self, state: GraphState) -> dict[str, Any]: ...

    def validate_claims_node(self, state: GraphState) -> dict[str, Any]: ...

    def dynamic(self, state: GraphState) -> dict[str, Any]: ...

    def system_info(self, state: GraphState) -> dict[str, Any]: ...

    def fallback(self, state: GraphState) -> dict[str, Any]: ...

    def abstain(self, state: GraphState) -> dict[str, Any]: ...

    def after_interpret(self, state: GraphState) -> str: ...

    def after_validate_evidence(self, state: GraphState) -> str: ...

    def after_validate_claims(self, state: GraphState) -> str: ...


def canonical_conversation_id(value: Optional[Union[UUID, str]] = None) -> UUID:
    """Return a UUID suitable for a LangGraph ``thread_id``.

    The public typed API already accepts only UUID values.  Deterministic UUID5
    mapping is provided for the existing college-demo frontend, whose earlier
    releases used labels such as ``web-...``.  It is a compatibility adapter,
    not a path for importing client-owned workflow state.
    """

    if value is None:
        return uuid4()
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str):
        raise TypeError("conversation_id must be a UUID, string, or None")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError("conversation_id cannot be blank")
    if len(cleaned) > 200:
        raise ValueError("conversation_id is too long")
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise ValueError("conversation_id contains control characters")
    try:
        return UUID(cleaned)
    except ValueError:
        return uuid5(_LEGACY_CONVERSATION_NAMESPACE, cleaned)


def build_workflow_graph(nodes: WorkflowNodeSet, checkpointer: SqliteSaver):
    """Compile the evidence-first workflow against a supplied checkpointer."""

    builder = StateGraph(GraphState)

    builder.add_node("interpret", nodes.interpret)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("cancel", nodes.cancel)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("validate_evidence", nodes.validate_evidence_node)
    builder.add_node("generate", nodes.generate)
    builder.add_node("validate_claims", nodes.validate_claims_node)
    builder.add_node("dynamic", nodes.dynamic)
    builder.add_node("system_info", nodes.system_info)
    builder.add_node("fallback", nodes.fallback)
    builder.add_node("abstain", nodes.abstain)

    builder.set_entry_point("interpret")
    builder.add_conditional_edges(
        "interpret",
        nodes.after_interpret,
        {
            "cancel": "cancel",
            "clarify": "clarify",
            "static": "retrieve",
            "dynamic": "dynamic",
            "system_info": "system_info",
            "fallback": "fallback",
        },
    )
    builder.add_edge("retrieve", "validate_evidence")
    builder.add_conditional_edges(
        "validate_evidence",
        nodes.after_validate_evidence,
        {"generate": "generate", "abstain": "abstain"},
    )
    builder.add_edge("generate", "validate_claims")
    builder.add_conditional_edges(
        "validate_claims",
        nodes.after_validate_claims,
        {"complete": END, "abstain": "abstain"},
    )

    for terminal_node in (
        "clarify",
        "cancel",
        "dynamic",
        "system_info",
        "fallback",
        "abstain",
    ):
        builder.add_edge(terminal_node, END)

    return builder.compile(checkpointer=checkpointer)


def _database_location(value: Optional[Union[str, Path]]) -> str:
    configured = value if value is not None else os.getenv(WORKFLOW_DB_ENV, DEFAULT_WORKFLOW_DB_PATH)
    raw = str(configured).strip()
    if not raw:
        raise ValueError("workflow database path cannot be blank")
    if raw == ":memory:":
        return raw

    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path.resolve())


class WorkflowGraphRuntime:
    """Synchronous local runtime with serialized checkpoint access.

    A single re-entrant lock covers state load, graph execution, and checkpoint
    writes.  That prevents two requests for the same conversation from both
    continuing from stale pending state and is appropriate for this college
    project's single-process FastAPI deployment.
    """

    def __init__(
        self,
        chain_provider: ChainProvider,
        *,
        db_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if not callable(chain_provider):
            raise TypeError("chain_provider must be callable")

        # Import lazily so the graph topology can be tested with a structural
        # node double without importing retrieval/model dependencies.
        from workflow_nodes import WorkflowNodes

        self._database_path = _database_location(db_path)
        self._lock = threading.RLock()
        self._closed = False
        self._connection = sqlite3.connect(
            self._database_path,
            timeout=30.0,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA busy_timeout=30000")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA synchronous=NORMAL")

        serializer = JsonPlusSerializer(pickle_fallback=False)
        self._checkpointer = SqliteSaver(self._connection, serde=serializer)
        # Fail during application startup, rather than on the first farmer
        # request, if the local database is not writable or is malformed.
        with self._lock:
            self._checkpointer.setup()

        self._nodes = WorkflowNodes(chain_provider)
        self._graph = build_workflow_graph(self._nodes, self._checkpointer)

    @property
    def database_path(self) -> str:
        return self._database_path

    @property
    def graph(self):
        """Expose the compiled graph for read-only diagnostics/visualization."""

        return self._graph

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("workflow graph runtime is closed")

    @staticmethod
    def _config(conversation_id: UUID) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": str(conversation_id)},
            "recursion_limit": 24,
        }

    def _load_state_unlocked(self, conversation_id: UUID) -> Optional[GraphState]:
        snapshot = self._graph.get_state(self._config(conversation_id))
        if not snapshot.values:
            return None
        state = GraphState.model_validate(dict(snapshot.values))
        if state.conversation_id != conversation_id:
            raise RuntimeError("checkpoint conversation_id does not match its server thread_id")
        return state

    def get_state(self, conversation_id: Union[UUID, str]) -> Optional[GraphState]:
        """Return the latest validated server checkpoint for a conversation."""

        resolved = canonical_conversation_id(conversation_id)
        with self._lock:
            self._ensure_open()
            return self._load_state_unlocked(resolved)

    def _initial_turn_state(
        self,
        request: QueryGraphRequest,
        *,
        conversation_id: UUID,
        prior: Optional[GraphState],
        answer_language: Optional[str],
    ) -> GraphState:
        if answer_language is None:
            if prior is not None and prior.pending_task is not None:
                language = prior.pending_task.answer_language
            else:
                language = "english"
        elif not isinstance(answer_language, str):
            raise TypeError("answer_language must be a string or None")
        else:
            language = " ".join(answer_language.split())
            if not language:
                raise ValueError("answer_language cannot be blank")

        now = utc_now()
        return GraphState(
            conversation_id=conversation_id,
            turn_id=uuid4(),
            question=request.question,
            n_results=request.n_results,
            answer_language=language,
            slots=request.slot_hints(),
            # This is the only conversational workflow value retained between
            # turns, and it was validated when the previous checkpoint loaded.
            pending_task=prior.pending_task if prior is not None else None,
            created_at=prior.created_at if prior is not None else now,
            updated_at=now,
        )

    def invoke_state(
        self,
        request: QueryGraphRequest,
        *,
        answer_language: Optional[str] = "english",
    ) -> GraphState:
        """Run one turn and return its fully validated, persisted state."""

        if not isinstance(request, QueryGraphRequest):
            request = QueryGraphRequest.model_validate(request)
        conversation_id = canonical_conversation_id(request.conversation_id)

        with self._lock:
            self._ensure_open()
            prior = self._load_state_unlocked(conversation_id)
            initial = self._initial_turn_state(
                request,
                conversation_id=conversation_id,
                prior=prior,
                answer_language=answer_language,
            )
            output = self._graph.invoke(
                initial.json_dict(),
                config=self._config(conversation_id),
            )
            state = GraphState.model_validate(dict(output))
            if state.conversation_id != conversation_id:
                raise RuntimeError("graph changed the immutable conversation_id")
            if state.turn_id != initial.turn_id:
                raise RuntimeError("graph changed the immutable turn_id")
            return state

    def invoke(
        self,
        request: QueryGraphRequest,
        *,
        answer_language: Optional[str] = "english",
    ) -> QueryGraphResponse:
        """Run one turn and return the public typed response contract."""

        return QueryGraphResponse.from_state(
            self.invoke_state(request, answer_language=answer_language)
        )

    def delete_conversation(self, conversation_id: Union[UUID, str]) -> bool:
        """Permanently clear one local conversation's server checkpoints."""

        resolved = canonical_conversation_id(conversation_id)
        with self._lock:
            self._ensure_open()
            existed = self._load_state_unlocked(resolved) is not None
            self._checkpointer.delete_thread(str(resolved))
            return existed

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def __enter__(self) -> "WorkflowGraphRuntime":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def create_workflow_runtime(
    chain_provider: ChainProvider,
    *,
    db_path: Optional[Union[str, Path]] = None,
) -> WorkflowGraphRuntime:
    """Public factory used by the FastAPI application and tests."""

    return WorkflowGraphRuntime(chain_provider, db_path=db_path)


__all__ = [
    "ChainProvider",
    "DEFAULT_WORKFLOW_DB_PATH",
    "WORKFLOW_DB_ENV",
    "WorkflowGraphRuntime",
    "WorkflowNodeSet",
    "build_workflow_graph",
    "canonical_conversation_id",
    "create_workflow_runtime",
]
