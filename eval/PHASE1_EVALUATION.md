# Phase 1 Evidence-First Evaluation

This is the deterministic acceptance gate for the typed Phase 1 workflow. It
is intentionally smaller and stricter than the existing 250-question farmer
set:

- The 250-question set remains the broad retrieval development set.
- `phase1_heldout.json` is a frozen policy acceptance set and must not be used
  to tune router keywords or relevance thresholds.
- Neither dataset is part of the trusted retrieval corpus.
- The Phase 1 gate is offline: it makes no provider calls and uses no LLM
  judge.

## Dataset composition

`phase1_heldout.json` contains exactly 50 manually reviewed cases:

| Section | Cases | What it proves |
| --- | ---: | --- |
| Routing and required slots | 24 | All 11 intents, semantic route choice, clarification, and canonical slots |
| Multi-turn policy | 6 | Continue, switch, cancel, and independently classifying a new turn |
| Evidence policy | 7 | Minimum score, category, jurisdiction, empty evidence, and conflicting states |
| Answer validation | 7 | Valid citations, unknown/missing citations, and source-supported amounts/dates |
| Resilience | 6 | Malformed context, live failures, stale results, empty evidence, and retrieved prompt injection |

Expected results were authored from the Phase 1 product policy and fixture
evidence. They are not generated from `workflow_registry.py`, router keyword
lists, or model output. The validator also rejects an exact question overlap
with the existing 250-question development set.

## Commands

Run from the repository root with the project environment:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python validate_phase1_evidence_workflow.py --dataset-only

PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python validate_phase1_evidence_workflow.py --models-only

PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python validate_phase1_evidence_workflow.py
```

The first command validates schema, counts, unique IDs/questions, coverage,
thresholds, and independence from the old evaluation set. The second also
tests typed model trust boundaries. The third is the required Phase 1
acceptance gate and exits non-zero when any threshold is missed.

To use another implementation adapter:

```bash
krishinyay-env/bin/python validate_phase1_evidence_workflow.py \
  --adapter package.module:factory_name
```

## Acceptance thresholds

The authoritative thresholds live in `phase1_heldout.json`:

- Routing macro-F1: at least 0.95.
- Joint intent/semantic-route accuracy: at least 0.95.
- Required-slot exact match: at least 0.90.
- Multi-turn success: at least 0.90.
- Evidence-policy accuracy: 1.00.
- Wrong-state evidence accepted: zero.
- Citation/claim-policy accuracy: 1.00.
- Unsupported numeric or date claims accepted: zero.
- Resilience-policy accuracy: 1.00.

Semantic route names in the held-out set express policy rather than legacy API
spelling. The validator maps `rag` to `static_rag`, `dynamic_router` to
`live_tool`, and a missing-slot `workflow` decision to `clarify`. It does not
map one intent to another or turn a failed policy decision into a pass.

## Adapter contract

The default adapter is `phase1_evaluation_adapter.py`. It calls the public,
typed component interfaces and does not import FastAPI or monkeypatch internal
functions. A replacement adapter must provide:

```python
class Phase1Adapter:
    def classify_turn(self, question: str): ...
    def decide_transition(self, pending: dict, turn: str): ...
    def validate_evidence(self, case: dict): ...
    def validate_answer(self, case: dict): ...
    def evaluate_resilience(self, case: dict): ...

def build_phase1_evaluation_adapter() -> Phase1Adapter: ...
```

Normalized results are mappings with these fields:

- `classify_turn`: `effective_intent` or `intent`, `route`, `slots`, and
  `missing_fields`.
- `decide_transition`: `transition`, `effective_intent` or `intent`, and
  `slots`.
- `validate_evidence`: `accepted` (or `verified`) and a stable `reason`.
- `validate_answer`: `accepted` (or `verified`) and a stable `reason`.
- `evaluate_resilience`: the safe outcome fields declared by each fixture.

Pydantic models and enums may be returned directly; the gate converts them to
plain values without weakening validation.

## Current boundary and graph integration

The adapter currently exercises typed models, the single routing registry,
evidence/citation policies, and safe tool-result handling. Once the compiled
LangGraph is the authoritative query path, retain this fast component gate and
add a graph adapter or integration layer that runs the same fixture categories
through graph invocation with fake retriever/tool providers. That integration
must particularly confirm:

- SQLite checkpoint resume after application restart.
- A browser refresh continues by conversation ID without accepting client
  workflow state.
- Node failures use declared error edges.
- The response trace contains actual node events.
- An invalid evidence/claim result ends in clarification or abstention rather
  than generation.

Those graph/runtime checks complement this deterministic gate; a narrow green
component check must not be used as proof that checkpoint persistence or the
FastAPI cutover is complete.
