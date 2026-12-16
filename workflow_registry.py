"""Single declarative intent, slot, and task-transition policy.

The current application contains overlapping routing checks in ``app.py`` and
``workflow.py``.  This module is the Phase 1 replacement contract: every turn
is classified independently, then compared with a *typed, server-owned*
``PendingTask``.  Callers cannot pass an arbitrary context dictionary.
"""

from __future__ import annotations

import re
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

from pydantic import ConfigDict, Field, field_validator, model_validator

from query_utils import canonical_for_routing
from workflow_models import (
    IntentName,
    PendingTask,
    RouteName,
    RoutingDecision,
    StrictWorkflowModel,
    TaskTransition,
    WorkflowSlots,
)


class FreshnessPolicy(str, Enum):
    LIVE = "live"
    STATIC = "static"
    NOT_APPLICABLE = "not_applicable"


class MatchPolicy(str, Enum):
    SYSTEM_INFO = "system_info"
    PMKISAN_STATUS = "pmkisan_status"
    WEATHER = "weather"
    MANDI_PRICE = "mandi_price"
    DECLARATIVE = "declarative"
    FALLBACK = "fallback"


class SlotRequirement(StrictWorkflowModel):
    """A group where at least one allowlisted slot must be present."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    any_of: tuple[str, ...] = Field(..., min_length=1)
    missing_label: str = Field(..., pattern=r"^[a-z][a-z0-9_]{0,79}$")

    @field_validator("any_of")
    @classmethod
    def validate_slot_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(values) - set(WorkflowSlots.SLOT_NAMES)
        if unknown:
            raise ValueError(f"unknown slot names: {sorted(unknown)}")
        return tuple(dict.fromkeys(values))


class IntentSpec(StrictWorkflowModel):
    """Declarative routing policy for one intent."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    intent: IntentName
    priority: int = Field(..., ge=0, le=1000)
    route: RouteName
    allowed_tool: Optional[str] = Field(default=None, min_length=1, max_length=80)
    freshness_policy: FreshnessPolicy
    match_policy: MatchPolicy = MatchPolicy.DECLARATIVE
    any_terms: tuple[str, ...] = ()
    all_term_groups: tuple[tuple[str, ...], ...] = ()
    any_patterns: tuple[str, ...] = ()
    excluded_terms: tuple[str, ...] = ()
    required_slots: tuple[str, ...] = ()
    required_any: tuple[SlotRequirement, ...] = ()
    optional_slots: tuple[str, ...] = ()
    expected_evidence_categories: tuple[str, ...] = ()
    clarification_key: Optional[str] = Field(
        default=None,
        pattern=r"^[a-z][a-z0-9_]{0,79}$",
    )
    allows_follow_up: bool = False

    @field_validator("required_slots", "optional_slots")
    @classmethod
    def validate_declared_slots(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(values) - set(WorkflowSlots.SLOT_NAMES)
        if unknown:
            raise ValueError(f"unknown slot names: {sorted(unknown)}")
        return tuple(dict.fromkeys(values))

    @model_validator(mode="after")
    def validate_policy(self):
        if self.route == RouteName.DYNAMIC_ROUTER and self.freshness_policy != FreshnessPolicy.LIVE:
            raise ValueError("dynamic routes must use live freshness policy")
        if self.route in {RouteName.RAG, RouteName.DYNAMIC_ROUTER, RouteName.SYSTEM_INFO}:
            if not self.allowed_tool:
                raise ValueError("executable routes require an allowlisted tool")
        return self

    @property
    def allowed_slots(self) -> frozenset[str]:
        names = set(self.required_slots) | set(self.optional_slots)
        for requirement in self.required_any:
            names.update(requirement.any_of)
        return frozenset(names)


SYSTEM_INFO_PATTERNS = (
    r"\b(which|what)\s+(model|llm)\s+(is this|are you using|are you)\b",
    r"\b(model|llm)\s+(name|provider)\b",
    r"\b(which|what)\s+ai\s+model\b",
    r"\b(is this|are you using)\s+(ollama|llama|claude|gemini|openrouter)\b",
    r"\bwhich\s+provider\b",
    r"\bhow\b.*\b(retrieve|retrieval|rag|chunks?)\b",
    r"\b(retrieve|retrieval)\b.*\b(rag|chunks?)\b",
    r"\bhow\b.*\brag\b.*\b(work|works|working)\b",
    r"\b(minilm|hybrid retrieval|lexical retrieval|vector search|chroma|langgraph)\b",
    r"\b(embedding|encoder)\s+(model|backend)\b.*\b(retrieval|project|search)\b",
    r"\brag\b.*\b(vector|lexical|hybrid)\b.*\b(search|retrieval|milata|combine)\b",
)

AGRICULTURE_MODEL_CONTEXT = (
    "yield",
    "pmfby",
    "fasal",
    "bima",
    "crop",
    "scheme",
    "insurance",
    "estimation",
)

PMKISAN_TERMS = ("pm-kisan", "pm kisan", "pmkisan", "kisan samman")
PMKISAN_DYNAMIC_TERMS = (
    "status",
    "beneficiary status",
    "application status",
    "registration status",
    "rejected",
    "rejection",
    "payment status",
    "credited",
    "credit",
    "credit hui",
    "credit hogi",
    "kist",
    "beneficiary list",
    "naam list",
    "next installment",
    "next instalment",
    "agli kist",
    "kab aayegi",
    "kab aaegi",
)
PMKISAN_STATIC_FACT_TERMS = (
    "amount",
    "how much",
    "kitna",
    "kitne",
    "6000",
    "three installment",
    "three instalment",
    "eligibility",
    "eligible",
    "documents",
    "rules",
)
PMKISAN_PERSONAL_LIVE_TERMS = (
    "my status",
    "mera status",
    "meri kist",
    "mere account",
    "hamara naam",
    "my payment",
    "my application",
    "beneficiary status",
    "payment status",
    "credited",
    "credit",
    "credit hui",
    "credit hogi",
    "kist",
    "rejected",
    "rejection",
    "next installment",
    "next instalment",
    "agli kist",
    "kab aayegi",
    "kab aaegi",
)

WEATHER_TERMS = (
    "weather",
    "rain",
    "baarish",
    "barish",
    "paus",
    "mausam",
    "temperature",
    "forecast",
    "spray",
    "spraying",
)
WEATHER_TIME_TERMS = ("today", "tomorrow", "kal", "aaj", "parso", "forecast")
MANDI_STRONG_TERMS = ("mandi", "bhav", "agmarknet", "enam", "market price", "commodity price")
MANDI_PRICE_TERMS = ("price", "rate", "market", "today", "aaj")

ELIGIBILITY_TERMS = (
    "eligible",
    "eligibility",
    "patra",
    "benefit milega",
    "labh milega",
    "can i apply",
    "apply kar sak",
)
INSURANCE_TERMS = (
    "pmfby",
    "fasal bima",
    "crop insurance",
    "insurance claim",
    "insured crop",
)
CREDIT_TERMS = (
    "kcc",
    "kisan credit card",
    "crop loan",
    "farm loan",
    "agriculture loan",
    "agricultural loan",
    "credit limit",
    "interest subvention",
)
LEGAL_RIGHTS_TERMS = (
    "forest rights",
    "forest right act",
    "fra",
    "land acquisition",
    "larr",
    "land rights",
    "zameen adhikar",
    "compensation for land",
    "rehabilitation",
    "tenancy rights",
)
STATIC_AGRICULTURE_TERMS = (
    *PMKISAN_TERMS,
    "scheme",
    "yojana",
    "subsidy",
    "namo shetkari",
    "krishak bandhu",
    "soil health card",
    "soil test",
    "fertilizer",
    "irrigation",
    "pmksy",
    "farm pond",
    "agriculture infrastructure",
    "mgnrega",
    "mnrega",
    "crop advisory",
    "enam",
    "market linkage",
    "pest",
    "pesticide",
    "farmer",
    "kisan",
    "crop",
    "fasal",
)
OUT_OF_SCOPE_PATTERNS = (
    r"\b(write|debug|fix)\s+(my\s+)?(code|program|javascript|python)\b",
    r"\b(movie|celebrity|cricket score|football score|video game|stock tip)\b",
    r"\b(tell|write)\s+(me\s+)?a\s+(joke|poem|story)\b",
    r"\b(betting|gambling)\b.*\b(strategy|tip|match|cricket|sport)\b",
)


_SPECS = (
    IntentSpec(
        intent=IntentName.SYSTEM_INFO,
        priority=100,
        route=RouteName.SYSTEM_INFO,
        allowed_tool="system_info",
        freshness_policy=FreshnessPolicy.NOT_APPLICABLE,
        match_policy=MatchPolicy.SYSTEM_INFO,
        any_patterns=SYSTEM_INFO_PATTERNS,
        excluded_terms=AGRICULTURE_MODEL_CONTEXT,
        expected_evidence_categories=("system",),
    ),
    IntentSpec(
        intent=IntentName.PMKISAN_STATUS,
        priority=95,
        route=RouteName.DYNAMIC_ROUTER,
        allowed_tool="pmkisan_portal",
        freshness_policy=FreshnessPolicy.LIVE,
        match_policy=MatchPolicy.PMKISAN_STATUS,
        all_term_groups=(PMKISAN_TERMS, PMKISAN_DYNAMIC_TERMS),
        optional_slots=("scheme", "state"),
        expected_evidence_categories=("live_status",),
    ),
    IntentSpec(
        intent=IntentName.WEATHER,
        priority=90,
        route=RouteName.DYNAMIC_ROUTER,
        allowed_tool="weather",
        freshness_policy=FreshnessPolicy.LIVE,
        match_policy=MatchPolicy.WEATHER,
        any_terms=WEATHER_TERMS,
        excluded_terms=INSURANCE_TERMS,
        required_any=(SlotRequirement(any_of=("location", "state"), missing_label="location"),),
        optional_slots=("district",),
        expected_evidence_categories=("weather_forecast",),
        clarification_key="weather_location",
        allows_follow_up=True,
    ),
    IntentSpec(
        intent=IntentName.MANDI_PRICE,
        priority=85,
        route=RouteName.DYNAMIC_ROUTER,
        allowed_tool="mandi",
        freshness_policy=FreshnessPolicy.LIVE,
        match_policy=MatchPolicy.MANDI_PRICE,
        any_terms=MANDI_STRONG_TERMS + MANDI_PRICE_TERMS,
        required_slots=("commodity",),
        optional_slots=("state", "district", "market"),
        expected_evidence_categories=("market_prices",),
        clarification_key="mandi_commodity",
        allows_follow_up=True,
    ),
    IntentSpec(
        intent=IntentName.SCHEME_ELIGIBILITY,
        priority=80,
        route=RouteName.RAG,
        allowed_tool="rag",
        freshness_policy=FreshnessPolicy.STATIC,
        any_terms=ELIGIBILITY_TERMS,
        required_any=(
            SlotRequirement(any_of=("scheme", "state"), missing_label="scheme_or_state"),
        ),
        optional_slots=("crop", "season"),
        expected_evidence_categories=(
            "scheme",
            "income_support",
            "insurance",
            "crop_insurance",
            "credit",
        ),
        clarification_key="eligibility_scheme_or_state",
        allows_follow_up=True,
    ),
    IntentSpec(
        intent=IntentName.INSURANCE,
        priority=75,
        route=RouteName.RAG,
        allowed_tool="rag",
        freshness_policy=FreshnessPolicy.STATIC,
        any_terms=INSURANCE_TERMS,
        optional_slots=("scheme", "state", "crop", "season"),
        expected_evidence_categories=("insurance", "crop_insurance"),
    ),
    IntentSpec(
        intent=IntentName.CREDIT,
        priority=70,
        route=RouteName.RAG,
        allowed_tool="rag",
        freshness_policy=FreshnessPolicy.STATIC,
        any_terms=CREDIT_TERMS,
        optional_slots=("scheme", "state", "crop"),
        expected_evidence_categories=("credit", "scheme"),
    ),
    IntentSpec(
        intent=IntentName.LEGAL_RIGHTS,
        priority=65,
        route=RouteName.RAG,
        allowed_tool="rag",
        freshness_policy=FreshnessPolicy.STATIC,
        any_terms=LEGAL_RIGHTS_TERMS,
        optional_slots=("scheme", "state"),
        expected_evidence_categories=("legal", "legal_rights"),
    ),
    IntentSpec(
        intent=IntentName.STATIC_SCHEME,
        priority=50,
        route=RouteName.RAG,
        allowed_tool="rag",
        freshness_policy=FreshnessPolicy.STATIC,
        any_terms=STATIC_AGRICULTURE_TERMS,
        optional_slots=("scheme", "state", "crop", "season"),
        expected_evidence_categories=(
            "scheme",
            "income_support",
            "agriculture",
            "crop_advisory",
            "irrigation",
        ),
    ),
    IntentSpec(
        intent=IntentName.OUT_OF_SCOPE,
        priority=40,
        route=RouteName.WORKFLOW,
        freshness_policy=FreshnessPolicy.NOT_APPLICABLE,
        any_patterns=OUT_OF_SCOPE_PATTERNS,
        clarification_key="out_of_scope",
    ),
    IntentSpec(
        intent=IntentName.UNKNOWN,
        priority=0,
        route=RouteName.WORKFLOW,
        freshness_policy=FreshnessPolicy.NOT_APPLICABLE,
        match_policy=MatchPolicy.FALLBACK,
        clarification_key="unknown_intent",
    ),
)


INTENT_REGISTRY: Mapping[IntentName, IntentSpec] = MappingProxyType(
    {spec.intent: spec for spec in _SPECS}
)
INTENT_PRIORITY: tuple[IntentName, ...] = tuple(
    spec.intent for spec in sorted(_SPECS, key=lambda item: item.priority, reverse=True)
)


STATE_ALIASES = {
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "west bengal": "West Bengal",
    "delhi": "Delhi",
    "jammu and kashmir": "Jammu and Kashmir",
    "ladakh": "Ladakh",
    "puducherry": "Puducherry",
}

COMMODITY_ALIASES = {
    "soybean": "Soyabean",
    "soyabean": "Soyabean",
    "soya": "Soyabean",
    "wheat": "Wheat",
    "gehu": "Wheat",
    "gehun": "Wheat",
    "rice": "Rice",
    "dhan": "Paddy",
    "paddy": "Paddy",
    "cotton": "Cotton",
    "kapas": "Cotton",
    "onion": "Onion",
    "pyaz": "Onion",
    "potato": "Potato",
    "aloo": "Potato",
    "tomato": "Tomato",
    "maize": "Maize",
    "makka": "Maize",
    "mustard": "Mustard",
    "sarson": "Mustard",
    "gram": "Gram",
    "chana": "Gram",
}

LOCATION_ALIASES = {
    "ahmedabad": "Ahmedabad",
    "bhopal": "Bhopal",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "indore": "Indore",
    "jaipur": "Jaipur",
    "kolkata": "Kolkata",
    "lucknow": "Lucknow",
    "ludhiana": "Ludhiana",
    "mumbai": "Mumbai",
    "nagpur": "Nagpur",
    "nashik": "Nashik",
    "patna": "Patna",
    "pune": "Pune",
}

SCHEME_ALIASES = {
    "pm-kisan": "PM-KISAN",
    "pm kisan": "PM-KISAN",
    "pmkisan": "PM-KISAN",
    "kisan samman": "PM-KISAN",
    "pmfby": "PMFBY",
    "pradhan mantri fasal bima yojana": "PMFBY",
    "fasal bima": "PMFBY",
    "crop insurance": "PMFBY",
    "kisan credit card": "Kisan Credit Card",
    "kcc": "Kisan Credit Card",
    "namo shetkari": "Namo Shetkari",
    "krishak bandhu": "Krishak Bandhu",
    "soil health card": "Soil Health Card",
    "pmksy": "PMKSY",
    "pradhan mantri krishi sinchayee yojana": "PMKSY",
    "agriculture infrastructure fund": "Agriculture Infrastructure Fund",
    "mgnrega": "MGNREGA",
    "mnrega": "MGNREGA",
    "forest rights act": "Forest Rights Act",
    "fra": "Forest Rights Act",
    "larr": "LARR",
}

SEASON_ALIASES = {"kharif": "Kharif", "rabi": "Rabi", "zaid": "Zaid"}

CANCEL_PATTERNS = (
    r"^(cancel|cancel that|stop|stop that|never mind|nevermind)$",
    r"^(rehne do|rahne do|chhodo|chod do|band karo|bas)$",
)
FOLLOW_UP_PREFIX = re.compile(
    r"^(what\s+about|how\s+about|and|also|aur|phir|fir)\s+",
    flags=re.I,
)
FOLLOW_UP_SUFFIX = re.compile(
    r"\s+(kya|hai|hain|hoga|hogi|batao|please)$",
    flags=re.I,
)
NON_SLOT_RESPONSE_TERMS = {
    "yes",
    "no",
    "ok",
    "okay",
    "haan",
    "han",
    "nahi",
    "please",
    "thanks",
    "thank you",
}
INDEPENDENT_QUESTION_TERMS = (
    "how",
    "what",
    "why",
    "when",
    "where",
    "who",
    "claim",
    "status",
    "weather",
    "rain",
    "mandi",
    "bhav",
    "price",
    "model",
    "rag",
    "eligible",
    "eligibility",
)


def _contains_term(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.I))


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(_contains_term(text, term) for term in terms)


def _find_alias(text: str, aliases: Mapping[str, str]) -> Optional[str]:
    for marker, value in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
        if _contains_term(text, marker):
            return value
    return None


def _normalise_explicit(value: Optional[str], aliases: Mapping[str, str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    return aliases.get(cleaned.lower(), cleaned)


def get_intent_spec(intent: IntentName) -> IntentSpec:
    try:
        resolved = intent if isinstance(intent, IntentName) else IntentName(intent)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown intent: {intent!r}") from exc
    return INTENT_REGISTRY[resolved]


def extract_slots(
    question: str,
    *,
    hints: Optional[WorkflowSlots] = None,
    state: Optional[str] = None,
    location: Optional[str] = None,
    commodity: Optional[str] = None,
    district: Optional[str] = None,
    market: Optional[str] = None,
    scheme: Optional[str] = None,
    crop: Optional[str] = None,
    season: Optional[str] = None,
) -> WorkflowSlots:
    """Extract allowlisted slots from a turn and validated explicit hints.

    ``hints`` must already be a ``WorkflowSlots`` instance.  A dictionary is
    intentionally rejected so browser-controlled state cannot be merged into
    a checkpoint by accident.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if hints is not None and not isinstance(hints, WorkflowSlots):
        raise TypeError("hints must be a validated WorkflowSlots instance")
    if hints is not None and any(
        value is not None
        for value in (state, location, commodity, district, market, scheme, crop, season)
    ):
        raise ValueError("use either hints or individual slot values, not both")

    text = canonical_for_routing(question)
    explicit = hints or WorkflowSlots(
        state=state,
        location=location,
        commodity=commodity,
        district=district,
        market=market,
        scheme=scheme,
        crop=crop,
        season=season,
    )

    state_name = _normalise_explicit(explicit.state, STATE_ALIASES) or _find_alias(text, STATE_ALIASES)
    location_name = _normalise_explicit(explicit.location, LOCATION_ALIASES) or _find_alias(
        text, LOCATION_ALIASES
    )
    commodity_name = _normalise_explicit(explicit.commodity, COMMODITY_ALIASES) or _find_alias(
        text, COMMODITY_ALIASES
    )
    scheme_name = _normalise_explicit(explicit.scheme, SCHEME_ALIASES) or _find_alias(
        text, SCHEME_ALIASES
    )
    season_name = _normalise_explicit(explicit.season, SEASON_ALIASES) or _find_alias(
        text, SEASON_ALIASES
    )

    district_name = explicit.district
    if district_name is None:
        district_match = re.search(
            r"\b(?:in|at|from|near)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2})\s+district\b",
            text,
        )
        if district_match:
            candidate = district_match.group(1).strip(" .,')(")
            if 1 <= len(candidate.split()) <= 5:
                district_name = candidate.title()

    crop_name = explicit.crop
    if crop_name is None and commodity_name is not None:
        crop_name = commodity_name

    market_name = explicit.market
    if market_name is None:
        for marker, value in sorted(LOCATION_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
            if re.search(rf"(?<!\w){re.escape(marker)}\s+mandi(?!\w)", text, flags=re.I):
                market_name = value
                if explicit.location is None and location_name == value:
                    location_name = None
                break

    return WorkflowSlots(
        scheme=scheme_name,
        state=state_name,
        location=location_name,
        commodity=commodity_name,
        district=district_name,
        market=market_name,
        crop=crop_name,
        season=season_name,
    )


def _matches_declarative(spec: IntentSpec, text: str) -> bool:
    if spec.excluded_terms and _contains_any(text, spec.excluded_terms):
        return False
    if spec.any_terms and not _contains_any(text, spec.any_terms):
        return False
    if spec.any_patterns and not any(re.search(pattern, text, flags=re.I) for pattern in spec.any_patterns):
        return False
    if spec.all_term_groups and not all(_contains_any(text, group) for group in spec.all_term_groups):
        return False
    return bool(spec.any_terms or spec.any_patterns or spec.all_term_groups)


def _matches_spec(spec: IntentSpec, text: str, slots: WorkflowSlots) -> bool:
    if spec.excluded_terms and _contains_any(text, spec.excluded_terms):
        return False
    if spec.match_policy == MatchPolicy.FALLBACK:
        return True
    if spec.match_policy == MatchPolicy.SYSTEM_INFO:
        return _matches_declarative(spec, text)
    if spec.match_policy == MatchPolicy.PMKISAN_STATUS:
        if not _matches_declarative(spec, text):
            return False
        static_fact = _contains_any(text, PMKISAN_STATIC_FACT_TERMS)
        personal_live = _contains_any(text, PMKISAN_PERSONAL_LIVE_TERMS)
        return personal_live or not static_fact
    if spec.match_policy == MatchPolicy.WEATHER:
        if not _contains_any(text, WEATHER_TERMS):
            return False
        return _contains_any(text, WEATHER_TIME_TERMS) or bool(slots.location or slots.state) or _contains_any(
            text, ("weather", "temperature", "rain", "baarish", "barish", "mausam", "forecast")
        )
    if spec.match_policy == MatchPolicy.MANDI_PRICE:
        if _contains_any(text, ("bhav", "market price", "commodity price")):
            return True
        live_price_terms = ("price", "rate", "today", "aaj", "current", "latest")
        if _contains_any(text, MANDI_STRONG_TERMS):
            return _contains_any(text, live_price_terms) or bool(slots.commodity)
        return bool(slots.commodity and _contains_any(text, live_price_terms))
    return _matches_declarative(spec, text)


def classify_intent(question: str, slots: Optional[WorkflowSlots] = None) -> IntentName:
    """Classify only the current turn; pending state is deliberately ignored."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if slots is not None and not isinstance(slots, WorkflowSlots):
        raise TypeError("slots must be a validated WorkflowSlots instance")
    resolved_slots = slots or extract_slots(question)
    text = canonical_for_routing(question)
    for intent in INTENT_PRIORITY:
        spec = INTENT_REGISTRY[intent]
        if _matches_spec(spec, text, resolved_slots):
            return intent
    return IntentName.UNKNOWN


def missing_required_slots(intent: IntentName, slots: WorkflowSlots) -> list[str]:
    if not isinstance(slots, WorkflowSlots):
        raise TypeError("slots must be a validated WorkflowSlots instance")
    spec = get_intent_spec(intent)
    if spec.intent == IntentName.UNKNOWN:
        return ["question_detail"]
    missing = [name for name in spec.required_slots if getattr(slots, name) is None]
    for requirement in spec.required_any:
        if not any(getattr(slots, name) is not None for name in requirement.any_of):
            missing.append(requirement.missing_label)
    return missing


def is_cancel_request(question: str) -> bool:
    normalized = canonical_for_routing(question).strip(" ?!.,")
    return any(re.fullmatch(pattern, normalized, flags=re.I) for pattern in CANCEL_PATTERNS)


def _clean_follow_up_value(question: str) -> str:
    value = re.sub(r"\s+", " ", question.strip()).strip("?!., ")
    value = FOLLOW_UP_PREFIX.sub("", value)
    value = FOLLOW_UP_SUFFIX.sub("", value)
    return value.strip("?!., ")


def _looks_like_slot_only(question: str) -> bool:
    value = _clean_follow_up_value(question)
    normalized = canonical_for_routing(value)
    if not value or len(value.split()) > 8:
        return False
    if normalized in NON_SLOT_RESPONSE_TERMS:
        return False
    return not _contains_any(normalized, INDEPENDENT_QUESTION_TERMS)


def infer_continuation_slots(
    pending_task: PendingTask,
    question: str,
    turn_slots: Optional[WorkflowSlots] = None,
) -> WorkflowSlots:
    """Infer only a slot requested by a typed pending task.

    An arbitrary short reply such as ``yes`` is never stored as a location or
    commodity.  Independent questions are not converted into slot values.
    """

    if not isinstance(pending_task, PendingTask):
        raise TypeError("pending_task must be a validated PendingTask")
    if turn_slots is not None and not isinstance(turn_slots, WorkflowSlots):
        raise TypeError("turn_slots must be a validated WorkflowSlots instance")
    resolved = turn_slots or extract_slots(question)
    if not _looks_like_slot_only(question):
        return resolved

    value = _clean_follow_up_value(question)
    values = resolved.non_empty()
    missing = set(pending_task.missing_fields)
    spec = get_intent_spec(pending_task.intent)

    if "location" in missing and not (resolved.location or resolved.state):
        values["location"] = value
    if "commodity" in missing and not resolved.commodity:
        values["commodity"] = _find_alias(canonical_for_routing(value), COMMODITY_ALIASES) or value
    if "scheme_or_state" in missing and not (resolved.scheme or resolved.state):
        values["scheme"] = _find_alias(canonical_for_routing(value), SCHEME_ALIASES) or value
    if "market" in missing and not resolved.market:
        # Keep the farmer's full reply (e.g. "Indore APMC, Madhya Pradesh") so it
        # can be matched exactly against the official market directory. A reply
        # that only names a state is a state, not a market.
        if not resolved.state or canonical_for_routing(value).strip() != resolved.state.lower():
            values["market"] = value

    allowed = spec.allowed_slots
    return WorkflowSlots.model_validate({name: item for name, item in values.items() if name in allowed})


def merge_continuation_slots(
    pending_task: PendingTask,
    question: str,
    turn_slots: Optional[WorkflowSlots] = None,
) -> WorkflowSlots:
    """Merge only slots allowlisted by the pending intent specification."""

    inferred = infer_continuation_slots(pending_task, question, turn_slots)
    allowed = set(get_intent_spec(pending_task.intent).allowed_slots)
    return pending_task.slots.merged(inferred, allow=allowed)


def decide_task_transition(
    question: str,
    detected_intent: IntentName,
    *,
    pending_task: Optional[PendingTask] = None,
    turn_slots: Optional[WorkflowSlots] = None,
) -> TaskTransition:
    """Compare an independently classified turn with server-owned task state."""

    try:
        resolved_intent = (
            detected_intent if isinstance(detected_intent, IntentName) else IntentName(detected_intent)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown detected intent: {detected_intent!r}") from exc
    if pending_task is not None and not isinstance(pending_task, PendingTask):
        raise TypeError("pending_task must be a validated PendingTask")
    if turn_slots is not None and not isinstance(turn_slots, WorkflowSlots):
        raise TypeError("turn_slots must be a validated WorkflowSlots instance")

    if is_cancel_request(question):
        return TaskTransition.CANCEL
    if pending_task is None:
        return TaskTransition.NEW
    if resolved_intent == pending_task.intent:
        return TaskTransition.CONTINUE

    # Explicit comparison/follow-up phrasing with a changed allowlisted slot
    # continues an active task even when the short turn is not independently
    # classifiable (for example, "What about Jaipur tomorrow?").
    normalized_question = canonical_for_routing(question)
    allowed = set(get_intent_spec(pending_task.intent).allowed_slots)
    supplied_allowed_slot = any(
        getattr(turn_slots or WorkflowSlots(), name) is not None for name in allowed
    )
    if FOLLOW_UP_PREFIX.match(normalized_question) and supplied_allowed_slot:
        return TaskTransition.CONTINUE

    before = missing_required_slots(pending_task.intent, pending_task.slots)
    merged = merge_continuation_slots(pending_task, question, turn_slots)
    after = missing_required_slots(pending_task.intent, merged)
    filled_requested_slot = len(after) < len(before) or any(
        getattr(merged, name, None) and not getattr(pending_task.slots, name, None)
        for name in pending_task.missing_fields
        if name in allowed
    )
    if filled_requested_slot and _looks_like_slot_only(question):
        return TaskTransition.CONTINUE

    # Unknown or unrelated short replies do not get coerced into task slots.
    # Switching to UNKNOWN causes a safe clarification instead of executing
    # the stale task with attacker-controlled context.
    return TaskTransition.SWITCH


def build_routing_decision(
    question: str,
    *,
    pending_task: Optional[PendingTask] = None,
    hints: Optional[WorkflowSlots] = None,
) -> RoutingDecision:
    """Build the complete typed policy decision for a graph turn."""

    if pending_task is not None and not isinstance(pending_task, PendingTask):
        raise TypeError("pending_task must be a validated PendingTask")
    turn_slots = extract_slots(question, hints=hints)
    detected = classify_intent(question, turn_slots)
    transition = decide_task_transition(
        question,
        detected,
        pending_task=pending_task,
        turn_slots=turn_slots,
    )

    if transition == TaskTransition.CANCEL:
        effective = pending_task.intent if pending_task is not None else detected
        return RoutingDecision(
            detected_intent=detected,
            effective_intent=effective,
            transition=transition,
            route=RouteName.WORKFLOW,
            allowed_tool=None,
            slots=WorkflowSlots(),
            missing_fields=[],
            clarification_key=None,
            reason="cancel:clear_server_checkpoint",
        )

    if transition == TaskTransition.CONTINUE and pending_task is not None:
        effective = pending_task.intent
        slots = merge_continuation_slots(pending_task, question, turn_slots)
    else:
        effective = detected
        slots = turn_slots

    spec = get_intent_spec(effective)
    slots = WorkflowSlots.model_validate(
        {
            name: value
            for name, value in slots.non_empty().items()
            if name in spec.allowed_slots
        }
    )
    missing = missing_required_slots(effective, slots)
    route = RouteName.WORKFLOW if missing else spec.route
    allowed_tool = None if route == RouteName.WORKFLOW else spec.allowed_tool
    state_reason = "missing_input" if missing else "ready"
    return RoutingDecision(
        detected_intent=detected,
        effective_intent=effective,
        transition=transition,
        route=route,
        allowed_tool=allowed_tool,
        slots=slots,
        missing_fields=missing,
        clarification_key=spec.clarification_key if missing or route == RouteName.WORKFLOW else None,
        reason=f"{transition.value}:{effective.value}:{state_reason}",
    )


def pending_task_from_decision(
    decision: RoutingDecision,
    *,
    original_question: str,
    answer_language: str,
) -> PendingTask:
    """Create server-owned pending state only for a real missing-slot decision."""

    if not isinstance(decision, RoutingDecision):
        raise TypeError("decision must be a validated RoutingDecision")
    if not decision.missing_fields:
        raise ValueError("a pending task requires at least one missing field")
    return PendingTask(
        intent=decision.effective_intent,
        original_question=original_question,
        slots=decision.slots,
        missing_fields=decision.missing_fields,
        answer_language=answer_language,
    )


__all__ = [
    "FreshnessPolicy",
    "INTENT_PRIORITY",
    "INTENT_REGISTRY",
    "IntentSpec",
    "MatchPolicy",
    "SlotRequirement",
    "build_routing_decision",
    "classify_intent",
    "decide_task_transition",
    "extract_slots",
    "get_intent_spec",
    "infer_continuation_slots",
    "is_cancel_request",
    "merge_continuation_slots",
    "missing_required_slots",
    "pending_task_from_decision",
]
