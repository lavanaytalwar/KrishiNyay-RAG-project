"""Typed, serializable contracts for the evidence-first workflow.

These models are deliberately independent from FastAPI, LangGraph, Chroma,
and provider clients.  Graph checkpoints should contain only values accepted
by these models (or their ``model_dump(mode="json")`` representation), never
runtime clients or unrestricted state supplied by a browser.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Optional
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)


SCHEMA_VERSION = "1.0"
_IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
_SAFE_SLOT_PATTERN = re.compile(r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+$")


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp suitable for checkpoints."""

    return datetime.now(timezone.utc)


def _validated_url(value: str, *, allow_empty: bool = True) -> str:
    value = value.strip()
    if not value and allow_empty:
        return ""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must be an absolute http(s) URL")
    return value


def _aware_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include timezone information")
    return value


class StrictWorkflowModel(BaseModel):
    """Base configuration shared by checkpoint and API contracts."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    def json_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary for LangGraph/SQLite persistence."""

        return self.model_dump(mode="json")


class IntentName(str, Enum):
    WEATHER = "weather"
    MANDI_PRICE = "mandi_price"
    PMKISAN_STATUS = "pmkisan_status"
    SCHEME_ELIGIBILITY = "scheme_eligibility"
    STATIC_SCHEME = "static_scheme"
    CREDIT = "credit"
    INSURANCE = "insurance"
    LEGAL_RIGHTS = "legal_rights"
    SYSTEM_INFO = "system_info"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"


class TaskTransition(str, Enum):
    NEW = "new"
    CONTINUE = "continue"
    SWITCH = "switch"
    CANCEL = "cancel"


class RouteName(str, Enum):
    RAG = "rag"
    DYNAMIC_ROUTER = "dynamic_router"
    SYSTEM_INFO = "system_info"
    WORKFLOW = "workflow"


class WorkflowStatus(str, Enum):
    RUNNING = "running"
    AWAITING_INPUT = "awaiting_input"
    COMPLETE = "complete"
    ABSTAINED = "abstained"
    CANCELLED = "cancelled"
    FAILED = "failed"


class ToolStatus(str, Enum):
    SUCCESS = "success"
    NEEDS_INPUT = "needs_input"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"


class FreshnessStatus(str, Enum):
    FRESH = "fresh"
    STALE = "stale"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class TraceStatus(str, Enum):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AnswerKind(str, Enum):
    GENERATED = "generated"
    ROUTER_DIRECT = "router_direct"
    CLARIFICATION = "clarification"
    ABSTENTION = "abstention"
    SYSTEM_INFO = "system_info"
    ERROR = "error"


class TaskStatus(str, Enum):
    AWAITING_INPUT = "awaiting_input"
    ACTIVE = "active"


class WorkflowSlots(StrictWorkflowModel):
    """Allowlisted workflow slots; arbitrary keys cannot enter graph state."""

    SLOT_NAMES: ClassVar[tuple[str, ...]] = (
        "scheme",
        "state",
        "location",
        "commodity",
        "district",
        "market",
        "crop",
        "season",
    )

    scheme: Optional[str] = Field(default=None, min_length=1, max_length=120)
    state: Optional[str] = Field(default=None, min_length=1, max_length=80)
    location: Optional[str] = Field(default=None, min_length=1, max_length=120)
    commodity: Optional[str] = Field(default=None, min_length=1, max_length=80)
    district: Optional[str] = Field(default=None, min_length=1, max_length=100)
    market: Optional[str] = Field(default=None, min_length=1, max_length=120)
    crop: Optional[str] = Field(default=None, min_length=1, max_length=80)
    season: Optional[str] = Field(default=None, min_length=1, max_length=40)

    @field_validator(*SLOT_NAMES, mode="before")
    @classmethod
    def clean_slot_value(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("slot values must be strings")
        cleaned = re.sub(r"\s+", " ", value).strip(" \t\r\n,.;")
        if not cleaned:
            return None
        if not _SAFE_SLOT_PATTERN.fullmatch(cleaned):
            raise ValueError("slot value contains control characters")
        return cleaned

    def non_empty(self) -> dict[str, str]:
        return {
            name: value
            for name in self.SLOT_NAMES
            if (value := getattr(self, name)) is not None
        }

    def merged(self, newer: "WorkflowSlots", *, allow: Optional[set[str]] = None) -> "WorkflowSlots":
        values = self.non_empty()
        for name, value in newer.non_empty().items():
            if allow is None or name in allow:
                values[name] = value
        return WorkflowSlots.model_validate(values)


class EvidenceItem(StrictWorkflowModel):
    """One immutable piece of retrieved or tool-provided evidence."""

    evidence_id: str = Field(..., pattern=_IDENTIFIER_PATTERN)
    doc_id: str = Field(..., min_length=1, max_length=200)
    chunk_id: str = Field(..., min_length=1, max_length=200)
    display_name: str = Field(..., min_length=1, max_length=240)
    source_url: str = Field(default="", max_length=2048)
    source_type: str = Field(..., min_length=1, max_length=80)
    category: str = Field(..., min_length=1, max_length=80)
    jurisdiction: str = Field(default="central", min_length=1, max_length=80)
    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = Field(default=None, min_length=1, max_length=160)
    excerpt: str = Field(..., min_length=1, max_length=4000)
    vector_score: Optional[float] = None
    lexical_score: Optional[float] = None
    combined_score: Optional[float] = None
    index_build_id: str = Field(..., min_length=1, max_length=160)

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        return _validated_url(value)

    @field_validator("vector_score", "lexical_score", "combined_score")
    @classmethod
    def validate_finite_score(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("retrieval scores must be finite")
        return value


class ToolResult(StrictWorkflowModel):
    """Validated output from an allowlisted live-data tool."""

    tool_name: str = Field(..., min_length=1, max_length=80)
    status: ToolStatus
    provider: str = Field(..., min_length=1, max_length=120)
    observed_at: datetime = Field(default_factory=utc_now)
    fields: dict[str, JsonValue] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    source_urls: list[str] = Field(default_factory=list, max_length=12)
    freshness_status: FreshnessStatus = FreshnessStatus.UNKNOWN
    error_code: Optional[str] = Field(default=None, pattern=_IDENTIFIER_PATTERN)

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: datetime) -> datetime:
        return _aware_datetime(value)

    @field_validator("source_urls")
    @classmethod
    def validate_source_urls(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(_validated_url(value, allow_empty=False) for value in values))

    @field_validator("units")
    @classmethod
    def validate_units(cls, values: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for name, unit in values.items():
            name = name.strip()
            unit = unit.strip()
            if not name or not unit:
                raise ValueError("unit names and values cannot be blank")
            if len(name) > 80 or len(unit) > 40:
                raise ValueError("unit entry is too long")
            cleaned[name] = unit
        return cleaned

    @model_validator(mode="after")
    def validate_result_semantics(self):
        if self.status == ToolStatus.SUCCESS and not self.fields:
            raise ValueError("successful tool results must include fields")
        if self.status in {ToolStatus.UNAVAILABLE, ToolStatus.INVALID} and not self.error_code:
            raise ValueError("unavailable or invalid tool results require an error_code")
        return self


class Citation(StrictWorkflowModel):
    citation_id: str = Field(..., pattern=_IDENTIFIER_PATTERN)
    evidence_id: str = Field(..., pattern=_IDENTIFIER_PATTERN)
    label: Optional[str] = Field(default=None, min_length=1, max_length=200)
    source_url: str = Field(default="", max_length=2048)
    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = Field(default=None, min_length=1, max_length=160)

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        return _validated_url(value)


class NodeTraceEvent(StrictWorkflowModel):
    node_name: str = Field(..., pattern=_IDENTIFIER_PATTERN)
    status: TraceStatus
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = Field(default=None, ge=0)
    decision_summary: str = Field(default="", max_length=500)
    error_code: Optional[str] = Field(default=None, pattern=_IDENTIFIER_PATTERN)
    evidence_ids_produced: list[str] = Field(default_factory=list)
    evidence_ids_consumed: list[str] = Field(default_factory=list)

    @field_validator("started_at", "completed_at")
    @classmethod
    def validate_trace_timestamp(cls, value: Optional[datetime]) -> Optional[datetime]:
        return None if value is None else _aware_datetime(value)

    @field_validator("evidence_ids_produced", "evidence_ids_consumed")
    @classmethod
    def unique_evidence_ids(cls, values: list[str]) -> list[str]:
        for value in values:
            if not re.fullmatch(_IDENTIFIER_PATTERN, value):
                raise ValueError("invalid evidence identifier")
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def complete_timing(self):
        if self.status in {TraceStatus.COMPLETED, TraceStatus.FAILED, TraceStatus.SKIPPED}:
            completed_at = self.completed_at or utc_now()
            if completed_at < self.started_at:
                raise ValueError("completed_at cannot precede started_at")
            object.__setattr__(self, "completed_at", completed_at)
            if self.duration_ms is None:
                elapsed = (completed_at - self.started_at).total_seconds() * 1000
                object.__setattr__(self, "duration_ms", max(0.0, elapsed))
        return self


class AnswerSectionItem(StrictWorkflowModel):
    text: str = Field(..., min_length=1, max_length=2000)
    citation_ids: list[str] = Field(default_factory=list, max_length=12)

    @field_validator("citation_ids")
    @classmethod
    def validate_citation_ids(cls, values: list[str]) -> list[str]:
        for value in values:
            if not re.fullmatch(_IDENTIFIER_PATTERN, value):
                raise ValueError("invalid citation identifier")
        return list(dict.fromkeys(values))


class StructuredAnswer(StrictWorkflowModel):
    """Farmer-facing answer with claim-level citation references."""

    summary: str = Field(..., min_length=1, max_length=5000)
    summary_citation_ids: list[str] = Field(default_factory=list, max_length=12)
    eligibility: list[AnswerSectionItem] = Field(default_factory=list, max_length=30)
    documents: list[AnswerSectionItem] = Field(default_factory=list, max_length=30)
    steps: list[AnswerSectionItem] = Field(default_factory=list, max_length=30)
    warnings: list[AnswerSectionItem] = Field(default_factory=list, max_length=30)
    next_action: Optional[AnswerSectionItem] = None
    citations: list[Citation] = Field(default_factory=list, max_length=40)
    answer_language: str = Field(default="english", min_length=2, max_length=40)
    answer_kind: AnswerKind = AnswerKind.GENERATED

    @field_validator("summary_citation_ids")
    @classmethod
    def validate_summary_citation_ids(cls, values: list[str]) -> list[str]:
        for value in values:
            if not re.fullmatch(_IDENTIFIER_PATTERN, value):
                raise ValueError("invalid citation identifier")
        return list(dict.fromkeys(values))

    def section_items(self) -> list[AnswerSectionItem]:
        items = self.eligibility + self.documents + self.steps + self.warnings
        if self.next_action is not None:
            items.append(self.next_action)
        return items

    @model_validator(mode="after")
    def validate_citation_references(self):
        citation_ids = [citation.citation_id for citation in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("citation_id values must be unique")
        known = set(citation_ids)
        referenced = set(self.summary_citation_ids)
        for item in self.section_items():
            referenced.update(item.citation_ids)
        unknown = sorted(referenced - known)
        if unknown:
            raise ValueError(f"answer references unknown citation IDs: {unknown}")

        if self.answer_kind == AnswerKind.GENERATED:
            if not self.summary_citation_ids:
                raise ValueError("generated answer summary requires at least one citation")
            uncited = [item.text for item in self.section_items() if not item.citation_ids]
            if uncited:
                raise ValueError("every generated answer section item requires a citation")
        return self


class WorkflowError(StrictWorkflowModel):
    code: str = Field(..., pattern=_IDENTIFIER_PATTERN)
    message: str = Field(..., min_length=1, max_length=500)
    node_name: Optional[str] = Field(default=None, pattern=_IDENTIFIER_PATTERN)
    retryable: bool = False
    details: Optional[JsonValue] = None


class PendingTask(StrictWorkflowModel):
    """Server-checkpointed task context; never accepted in QueryGraphRequest."""

    intent: IntentName
    original_question: str = Field(..., min_length=2, max_length=1000)
    slots: WorkflowSlots = Field(default_factory=WorkflowSlots)
    missing_fields: list[str] = Field(default_factory=list, max_length=12)
    answer_language: str = Field(default="english", min_length=2, max_length=40)
    status: TaskStatus = TaskStatus.AWAITING_INPUT
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("missing_fields")
    @classmethod
    def validate_missing_fields(cls, values: list[str]) -> list[str]:
        for value in values:
            if not re.fullmatch(_IDENTIFIER_PATTERN, value):
                raise ValueError("invalid missing-field identifier")
        return list(dict.fromkeys(values))

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_task_timestamp(cls, value: datetime) -> datetime:
        return _aware_datetime(value)

    @model_validator(mode="after")
    def validate_task_times(self):
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        if self.intent in {IntentName.UNKNOWN, IntentName.OUT_OF_SCOPE}:
            raise ValueError("unknown and out-of-scope intents cannot become pending tasks")
        return self


class RoutingDecision(StrictWorkflowModel):
    detected_intent: IntentName
    effective_intent: IntentName
    transition: TaskTransition
    route: RouteName
    allowed_tool: Optional[str] = Field(default=None, min_length=1, max_length=80)
    slots: WorkflowSlots = Field(default_factory=WorkflowSlots)
    missing_fields: list[str] = Field(default_factory=list, max_length=12)
    clarification_key: Optional[str] = Field(default=None, pattern=_IDENTIFIER_PATTERN)
    reason: str = Field(..., min_length=1, max_length=240)

    @field_validator("missing_fields")
    @classmethod
    def unique_missing_fields(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))


class GraphState(StrictWorkflowModel):
    """Versioned state persisted by the server-side graph checkpointer."""

    schema_version: str = Field(default=SCHEMA_VERSION, pattern=r"^\d+\.\d+$")
    conversation_id: UUID = Field(default_factory=uuid4)
    turn_id: UUID = Field(default_factory=uuid4)
    question: str = Field(..., min_length=2, max_length=1000)
    n_results: int = Field(default=4, ge=1, le=8)
    answer_language: str = Field(default="english", min_length=2, max_length=40)
    detected_intent: IntentName = IntentName.UNKNOWN
    effective_intent: IntentName = IntentName.UNKNOWN
    task_transition: TaskTransition = TaskTransition.NEW
    slots: WorkflowSlots = Field(default_factory=WorkflowSlots)
    missing_fields: list[str] = Field(default_factory=list, max_length=12)
    selected_route: RouteName = RouteName.WORKFLOW
    pending_task: Optional[PendingTask] = None
    evidence: list[EvidenceItem] = Field(default_factory=list, max_length=40)
    tool_result: Optional[ToolResult] = None
    draft_answer: Optional[StructuredAnswer] = None
    final_answer: Optional[StructuredAnswer] = None
    errors: list[WorkflowError] = Field(default_factory=list, max_length=30)
    node_trace: list[NodeTraceEvent] = Field(default_factory=list, max_length=100)
    status: WorkflowStatus = WorkflowStatus.RUNNING
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at", "updated_at")
    @classmethod
    def validate_state_timestamp(cls, value: datetime) -> datetime:
        return _aware_datetime(value)

    @field_validator("missing_fields")
    @classmethod
    def deduplicate_missing_fields(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def validate_state_references(self):
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence_id values must be unique")
        known_evidence = set(evidence_ids)
        for answer in (self.draft_answer, self.final_answer):
            if answer is None:
                continue
            missing = sorted(
                citation.evidence_id
                for citation in answer.citations
                if citation.evidence_id not in known_evidence
            )
            if missing:
                raise ValueError(f"answer citations reference missing evidence IDs: {missing}")
        return self


class QueryGraphRequest(StrictWorkflowModel):
    """Public input contract; intentionally has no workflow_context/state blob."""

    question: str = Field(..., min_length=2, max_length=1000)
    conversation_id: Optional[UUID] = None
    state: Optional[str] = Field(default=None, min_length=1, max_length=80)
    location: Optional[str] = Field(default=None, min_length=1, max_length=120)
    commodity: Optional[str] = Field(default=None, min_length=1, max_length=80)
    district: Optional[str] = Field(default=None, min_length=1, max_length=100)
    market: Optional[str] = Field(default=None, min_length=1, max_length=120)
    scheme: Optional[str] = Field(default=None, min_length=1, max_length=120)
    crop: Optional[str] = Field(default=None, min_length=1, max_length=80)
    season: Optional[str] = Field(default=None, min_length=1, max_length=40)
    n_results: int = Field(default=4, ge=1, le=8)

    def slot_hints(self) -> WorkflowSlots:
        return WorkflowSlots(
            scheme=self.scheme,
            state=self.state,
            location=self.location,
            commodity=self.commodity,
            district=self.district,
            market=self.market,
            crop=self.crop,
            season=self.season,
        )


class QueryGraphResponse(StrictWorkflowModel):
    schema_version: str = Field(default=SCHEMA_VERSION, pattern=r"^\d+\.\d+$")
    conversation_id: UUID
    turn_id: UUID
    status: WorkflowStatus
    intent: IntentName
    transition: TaskTransition
    route: RouteName
    answer: Optional[StructuredAnswer] = None
    missing_fields: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    tool_result: Optional[ToolResult] = None
    errors: list[WorkflowError] = Field(default_factory=list)
    node_trace: list[NodeTraceEvent] = Field(default_factory=list)

    @classmethod
    def from_state(cls, state: GraphState) -> "QueryGraphResponse":
        return cls(
            schema_version=state.schema_version,
            conversation_id=state.conversation_id,
            turn_id=state.turn_id,
            status=state.status,
            intent=state.effective_intent,
            transition=state.task_transition,
            route=state.selected_route,
            answer=state.final_answer,
            missing_fields=state.missing_fields,
            evidence=state.evidence,
            tool_result=state.tool_result,
            errors=state.errors,
            node_trace=state.node_trace,
        )


__all__ = [
    "AnswerKind",
    "AnswerSectionItem",
    "Citation",
    "EvidenceItem",
    "FreshnessStatus",
    "GraphState",
    "IntentName",
    "NodeTraceEvent",
    "PendingTask",
    "QueryGraphRequest",
    "QueryGraphResponse",
    "RouteName",
    "RoutingDecision",
    "SCHEMA_VERSION",
    "StructuredAnswer",
    "TaskStatus",
    "TaskTransition",
    "ToolResult",
    "ToolStatus",
    "TraceStatus",
    "WorkflowError",
    "WorkflowSlots",
    "WorkflowStatus",
    "utc_now",
]
