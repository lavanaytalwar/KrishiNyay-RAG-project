# KrishiNyay AI

A multilingual, source-grounded assistant for Indian farmers, with FastAPI, MiniLM + Chroma hybrid retrieval, live weather and mandi routing, and a browser interface.

## Run locally

The current goal is to perfect the existing RAG + workflow + local-generation system before adding any new field channels such as voice or WhatsApp.

## Project Status

Current baseline:
- Embedding backend: MiniLM (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
- Embedding dimension: 384
- Local indexed corpus: 1,748 chunks
- Retrieval validation: 15/15 passing on the current RAG + dynamic routing smoke set
- Farmer eval gate: 250 farmer-facing questions with Phase 5/9 hybrid retrieval and source-guardrail validation
- Live data: weather forecasts via Open-Meteo with IMD verification links; mandi prices via Data.gov.in Agmarknet when an API key is configured
- Workflow layer: a typed LangGraph with one routing registry, evidence and claim gates, node traces, and server-owned SQLite conversation checkpoints
- Public demo path: a native Python Render service runs the app directly with Uvicorn and Gemini

Current three-phase roadmap:

- Phase 1 — evidence-first backend foundation: implemented and covered by typed, held-out, graph/SQLite, retrieval, live-data, security, and public-demo gates.
- Phase 2 — farmer-first frontend redesign: implemented with a chat-first bilingual UI, inline evidence, mobile-first layout, and a consolidated Technical/About page.
- Phase 3 — simple Render deployment with Gemini and public-demo safeguards: implemented.

Earlier internal milestones (retained for project history; separate from the
current three-phase roadmap):
- Phase 0 — repo hygiene and truthful MiniLM baseline.
- Phase 1 — manual PDF ingestion workflow and curated official PDF ingestion.
- Phase 2 — retrieval normalization, dynamic live-data routing, health metadata, and validation upgrade.
- Phase 3 — FastAPI/frontend demo polish, CSS motion UI, better UX states, and deployment configuration.
- Phase 4 — farmer-facing eval dataset with route, source-type, language, and topic coverage.
- Phase 5 — hybrid MiniLM + lexical retrieval baseline with full eval regression gate.
- Phase 6 — OCR for scanned PDFs in manual ingestion with real image-PDF OCR validation.
- Phase 7 — live mandi/weather routing with API-backed responses and safe official-portal fallback.
- Phase 8 — workflow state, missing-field clarification, and multi-turn follow-up handling.
- Phase 9 — quality hardening with expanded eval coverage and stricter source/state/scheme guardrails.
- Phase 10 — answer and workflow reliability checks for language, evidence, citations, and follow-ups.
- Phase 11 — field UX polish with mobile layout, transparent route trace, and WhatsApp-style preview.
- Phase 12 — production-readiness baseline with structured logs, setup checks, health metadata, and regression suite.

Later work:
- Install Indic OCR language packs, add real scanned official Indic PDF fixtures, and evaluate reranking only if expanded retrieval misses justify it.
- Voice and WhatsApp should remain UX layers after the text workflow is stable.

Implemented:
- Data ingestion scripts for government scheme pages and PDFs
- Text cleaning and Hindi-aware normalization
- Character chunking with Hindi sentence separator support
- ChromaDB indexing and retrieval
- MiniLM-first embeddings with TF-IDF fallback
- FastAPI backend with `/health`, `/query`, and `/ingest`
- Hinglish-first farmer chat with an English interface toggle, inline sources/live freshness, and server-backed new-chat handling
- Single Technical/About page for architecture, validation, runtime health, limitations, and local-only ingest
- Demo UI polish with phase cards, route trace, loading states, and CSS/HTML motion UI
- Offline validation and RAGAS-style evaluation scripts
- Tracked `sample_data/` so a fresh clone has a small demo corpus
- Manifest-based manual PDF ingestion for curated official PDFs
- Hybrid MiniLM + lexical retrieval with source-aware guardrails
- Optional OCR hooks for scanned PDF pages in manual ingestion
- Local Ollama generation path and validation gate for synthesized answers
- Phase 7 live weather forecasts and optional Agmarknet mandi-price API lookup
- Phase 8 workflow planning for intent, slots, clarification, and follow-up routing
- Phase 9–12 hardening gates for expanded evals, answer quality, setup readiness, structured logs, and field UI transparency
- Public demo packaging with `demo_chroma_db/`, `demo_data/chunks/`, Gemini provider selection, and public-mode readiness validation
- Strict Pydantic workflow/evidence/tool/citation contracts and a declarative intent registry
- A compiled LangGraph with local SQLite checkpoints and pickle fallback disabled
- Evidence-before-generation and citation/numeric/date validation before completion
- Direct, deterministic rendering of live weather/mandi results without an LLM rewrite
- Content-aware index replacement, manifest v2 checksums/build IDs, and fail-closed filtered retrieval

Planned only if needed:
- Indic OCR language-pack validation on real Hindi/Marathi/Punjabi scanned official PDFs
- Cross-encoder reranking when expanded eval misses show a measurable need
- Voice, WhatsApp, or IVR interface after the text chat is stable

## Architecture

```text
Farmer question
        ↓
Typed intent/slot registry ──→ clarification / safe live tool / system info
        ↓ static question
MiniLM + lexical retrieval from Chroma
        ↓
Evidence score/category/jurisdiction gate
        ↓ only after acceptance
LLM or deterministic extract
        ↓
Citation + numeric/date claim gate
        ↓
Structured answer, evidence, citations, and node trace

Conversation state is checkpointed by the server in local SQLite. Browser
payloads cannot import a pending task, route, evidence flag, or arbitrary graph state.
```

MiniLM is the preferred retrieval backend because it handles semantic similarity across English, Hindi, and Hinglish better than keyword search. TF-IDF remains as a fallback for offline or constrained environments.

Important: the index and query backend must match. If ChromaDB was built with TF-IDF, queries must use the saved TF-IDF vectorizer. If it was built with MiniLM, queries must use MiniLM. The code records backend metadata and exposes the active backend in `/health`.

Phase 2 adds lightweight query normalization before retrieval. Common farmer phrasing such as `fasal bima`, `zameen`, `bhav`, `barbaad`, `KCC`, and `PMFBY` is expanded with retrieval hints while preserving the original question for the final answer prompt.

Live-changing questions are routed away from static RAG:

```text
PM-KISAN beneficiary/payment status → official PM-KISAN portal guidance
mandi price / bhav questions       → Data.gov.in Agmarknet API when configured, otherwise eNAM/Agmarknet guidance
weather / spraying questions       → live Open-Meteo forecast plus IMD/local advisory verification
```

## Repository Structure

```text
.
├── app.py                  # FastAPI app and static UI routes
├── rag_chain.py            # Retrieval + prompt + LLM/template answer
├── vector_store.py         # ChromaDB query interface
├── chunk_and_embed.py      # Chunking, embedding, ChromaDB indexing
├── workflow_models.py      # Strict graph/evidence/tool/citation contracts
├── workflow_registry.py    # Single declarative intent and slot policy
├── workflow_nodes.py       # Evidence-first LangGraph node implementations
├── workflow_graph.py       # Compiled graph and local SQLite runtime
├── evidence_policy.py      # Evidence, citation, amount, and date gates
├── clean_text.py           # Text cleaning and Indic normalization
├── ingest_manual_pdfs.py   # Manifest-driven manual PDF ingestion
├── scrape_schemes.py       # Government scheme scraping
├── download_pdfs.py        # PDF download and text extraction
├── validate_corpus.py      # Retrieval smoke validation
├── validate_public_demo.py # Public demo packaging/readiness validation
├── validate_phase1_graph.py # Graph topology and SQLite restart gate
├── render.yaml             # Native Python Render deployment blueprint
├── deploy_hf_space.py      # Create/update Hugging Face Space deployment
├── evaluate_rag.py         # RAGAS-style evaluation
├── sample_data/            # Small tracked demo corpus
├── demo_chroma_db/          # Packaged full public demo Chroma index
├── demo_data/chunks/        # Packaged public demo lexical chunk metadata
├── corpus/pdfs/            # Tracked templates and future curated PDF corpus
├── web/                    # Static frontend
├── web/media/              # Ignored reference media for motion design
├── eval/                   # Evaluation output
├── .env.example            # Local/deployment environment template
├── requirements.txt        # Direct runtime dependencies
└── requirements-full.txt   # Full local environment freeze
```

Ignored local artifacts:

```text
data/
chroma_db/
logs/
krishinyay-env/
```

## PDF Source Policy

Curated official PDFs may be tracked later when they are small, stable, and important for reproducible demos. Bulk download folders, staging PDFs, extracted JSON, logs, and generated vector indexes should stay ignored.

Phase 1 uses this split:

```text
corpus/pdfs/official/        tracked curated source PDFs, added deliberately
data/manual_pdfs/staging/    ignored working area for uploads and experiments
data/processed/              ignored generated extracted JSON
chroma_db/                   ignored generated vector index
```

The first demo source shortlist is tracked in `docs/first_demo_sources.md`. It separates official grounding documents from farmer-language/evaluation sources so the RAG corpus stays trustworthy.

Manual PDF ingestion now uses a local manifest:

```bash
mkdir -p data/manual_pdfs/staging
cp corpus/pdfs/manual_manifest.example.json data/manual_pdfs/manifest.json
```

Then place your PDFs in `data/manual_pdfs/staging/`, edit `data/manual_pdfs/manifest.json`, and run:

```bash
python ingest_manual_pdfs.py --manifest data/manual_pdfs/manifest.json
python clean_text.py --force
python chunk_and_embed.py --force
python validate_corpus.py
```

Manifest entries require `name`, `display`, `file`, `category`, `state`, `language`, and `priority`, plus either `url` or `source_note`. Invalid files are rejected if they are not real PDFs, are HTML/error pages saved as `.pdf`, have duplicate names, or contain too little extractable text.

For scanned or image-only official PDFs, install the optional OCR dependencies and the system Tesseract binary, then run:

```bash
python ingest_manual_pdfs.py --manifest data/manual_pdfs/manifest.json --ocr
python validate_ocr_pipeline.py
```

OCR is disabled by default. When enabled, ingestion first uses `pdfplumber` and only sends low-text pages to Tesseract. Processed JSON records include OCR metadata such as `ocr_enabled`, `ocr_engine`, `ocr_pages_attempted`, and `ocr_pages_extracted`.

The Phase 6 validator creates an image-only PDF fixture and confirms that OCR extracts known text when Tesseract is installed. The core Homebrew `tesseract` package includes English data; install `tesseract-lang` separately before validating Hindi, Marathi, Punjabi, or other Indic scanned PDFs.

## Setup

Python 3.9 or newer is supported. Phase 1 pins the compatible LangGraph and
SQLite checkpoint packages in `requirements.txt`; no Docker, Redis, or external
database is required for this college project.

```bash
python3 -m venv krishinyay-env
source krishinyay-env/bin/activate
pip install -r requirements.txt
```

For MiniLM retrieval, allow `sentence-transformers` to download:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
```

If MiniLM is unavailable, indexing falls back to TF-IDF so the pipeline can still be demonstrated offline.

## Build The Demo Index

Use the tracked sample corpus:

```bash
python chunk_and_embed.py --sample-only --force
python validate_corpus.py
```

A force rebuild writes manifest v2 metadata (deterministic build ID, corpus and
lexical checksums, embedding model/dimension, chunk parameters, counts, content
hashes, page, and section provenance). The currently packaged demo index is a
legacy v1 artifact and remains readable with strict Chroma/lexical ID-parity
validation; rebuild it before replacing the packaged artifact.

Use the full local corpus after running ingestion:

```bash
python ingest_manual_pdfs.py --manifest data/manual_pdfs/manifest.json
python scrape_schemes.py
python download_pdfs.py
python clean_text.py
python chunk_and_embed.py --force
python validate_corpus.py
```

## Run The App

```bash
uvicorn app:app --reload --port 8000
```

Open:

```text
http://localhost:8000
```

API endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Shows indexed chunks, collection, embedding backend, embedding dimension, LLM provider, retrieval paths, and public-demo readiness |
| `GET /demo-config` | Supplies evaluation results, remaining work, live API guidance, and technical-page metadata |
| `POST /query` | Answers a question using workflow routing, dynamic tools, or RAG, with route/source/workflow metadata |
| `DELETE /conversations/{conversation_id}` | Deletes one server-owned SQLite conversation checkpoint thread |
| `POST /ingest` | Adds a text document to the live vector store only when `ENABLE_LIVE_INGEST=true`; use `LIVE_INGEST_TOKEN` for admin/demo protection |

`POST /ingest` is disabled by default because it writes into the retrieval index. Enable it only for trusted local demo/admin use, not public deployments.

## Farmer-First Frontend

The default route is now the farmer chat instead of a reviewer dashboard. The
interface starts in simple Roman Hindi/Hinglish and offers a persistent English
toggle; the backend still chooses the answer language from the farmer's actual
question.

The main surface keeps the question field, common farmer tasks, direct answer,
next steps, warnings, live-data freshness, and collapsible official citations
together. Detailed intent, evidence, and node-trace metadata stays available in
a per-answer disclosure instead of occupying a permanent source panel.

Architecture, evaluation results, runtime health, API-key guidance, limitations,
the three-phase roadmap, and trusted local ingest are consolidated under
`Technical / About`. Public-demo mode hides the ingest controls entirely.

The frontend remains plain HTML, CSS, and JavaScript with no build system,
framework, external font, CDN, or runtime frontend dependency. Run its permanent
contract gate with:

```bash
python validate_phase2_frontend.py
```

## Mandi price reliability

Hosted deployments prefer the official AGMARKNET public market reports (`MANDI_PRIMARY_PROVIDER=agmarknet_public`). The configured Data.gov.in API remains a backup. Public directory/report requests never receive your Data.gov.in key. Metadata is cached for one hour and dated price reports for five minutes per instance.

A price query must identify a specific mandi. If the market is missing or ambiguous, the chat asks for it and preserves the crop across the follow-up. Reports show the actual market, variety, observation date and unit. An older report is never described as today's quote, and a failed lookup is not marked as verified price evidence. Example: ask “Aaj soybean ka mandi bhav kya hai?”, then reply “Indore APMC, Madhya Pradesh”.

## Docker and monitoring

```bash
docker compose up --build -d
```

This starts the app on http://localhost:8000, Prometheus on http://localhost:9090, and Grafana on http://localhost:3000. Grafana provisions the Prometheus datasource and the KrishiNyay AI dashboard automatically. Monitoring ports bind to localhost. Grafana and Prometheus data persist in named volumes. The Docker image includes Tesseract and Indic language packs. Optional secrets come from `.env`; never commit that file.

## Vercel

Import this repository with the FastAPI preset, or run:

```bash
vercel link
vercel env add GEMINI_API_KEY production
# Optional, for live mandi prices:
vercel env add DATA_GOV_IN_API_KEY production
vercel --prod
```

`vercel.json` enables public mode, disables ingestion, and uses the packaged Chroma index with a writable temporary copy. `pyproject.toml` selects Python 3.12 and Linux CPU-only PyTorch. The build bundles a pinned 384-dimensional MiniLM model so requests do not need to download it. The model and ML libraries may require Vercel Large Functions; enable `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` if the project requests it. See [Vercel FastAPI deployment](https://vercel.com/docs/frameworks/backend/fastapi) and [function limits](https://vercel.com/docs/functions/limitations).

Vercel runs the web app and API. Use the Docker deployment for the full Prometheus/Grafana stack and scanned-PDF ingestion with system Tesseract. In-memory query limits and metrics are per function instance on Vercel and reset on cold starts; use shared infrastructure for a global production quota or continuous metrics collection. Public ingestion stays disabled, so the packaged index is not modified by visitors.

## Deployment Notes

Copy the environment template when preparing a hosted demo:

```bash
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8000
```

For the college deployment, install the requirements, keep the packaged index
beside the app, give the process a writable checkpoint path, and run Uvicorn:

```bash
export WORKFLOW_DB_PATH=data/workflow_checkpoints.sqlite3
uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}
```

Before presenting or publishing, run:

```bash
python validate_setup_readiness.py
python run_regression_suite.py --skip-generation
```

The repository still includes its older Docker/Hugging Face packaging, but the
supported Phase 3 path is Render's native Python runtime. The Dockerfile is not
used or modified by the Render deployment.

### Public Render Demo

Vercel runs the web app and API. Use the Docker deployment for the full Prometheus/Grafana stack and scanned-PDF ingestion with system Tesseract. In-memory query limits and metrics are per function instance on Vercel and reset on cold starts; use shared infrastructure for a global production quota or continuous metrics collection. Public ingestion stays disabled, so the packaged index is not modified by visitors.

```text
demo_chroma_db/
demo_data/chunks/all_chunks.jsonl
demo_data/chunks/embed_meta.json
```

When `DEMO_PUBLIC=true`, the app copies `demo_chroma_db/` to writable temp storage before Chroma opens it. This keeps the checked-in index stable and avoids SQLite read-only errors on Render.

The tracked `render.yaml` configures the native Python service, Singapore region,
free plan, Uvicorn start command, `/health` check, packaged index paths, temporary
SQLite path, and Gemini provider. Its public environment is equivalent to:

```env
DEMO_PUBLIC=true
ENABLE_LIVE_INGEST=false
CHROMA_PATH=demo_chroma_db
CHUNKS_DIR=demo_data/chunks
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-2.5-flash-lite
```

Add `GEMINI_API_KEY` as a secret environment variable in the Render dashboard.
The Blueprint declares it with `sync: false`; never add a value to Git-tracked
files or frontend JavaScript.

Validate the packaged public demo locally:

```bash
python build_model.py
LLM_PROVIDER=template python run_regression_suite.py --skip-generation
python -m unittest discover -s tests
node --check web/app.js
docker compose config --quiet
```

Before launch, set `GEMINI_API_KEY` only in the backend process environment and run:

`GET /health` reports index, language model, API, and OCR readiness. `GET /metrics` exposes Prometheus metrics. Check a real `/query` response after every deployment. See [PUBLIC_DEMO.md](PUBLIC_DEMO.md) for Hugging Face Docker hosting and the farmer demo script.

Connect the repository as a Render Blueprint, enter the unsynced Gemini secret,
and wait for `/health` to pass. Free Render storage is temporary, so SQLite
conversations can reset after sleep or redeployment. See `PUBLIC_DEMO.md` for
the exact deployment, verification, cold-start, and local-backup steps.

### Client Layer

The application provides a lightweight web interface built using HTML, CSS, and JavaScript. Farmers can ask questions in English, Hindi, or Hinglish. Every request is sent to the FastAPI backend, which returns the generated answer along with supporting sources and workflow metadata.

---

### Backend & Workflow Engine

FastAPI acts as the central controller of the system.

For Gemini, put `GEMINI_API_KEY` in the backend environment or Render secret settings. Do not put it in frontend code, README snippets, notebooks, logs, or Git-tracked variables.

- Language Detection
- Query Normalization
- Intent Classification
- Slot Extraction
- Missing Information Detection
- Dynamic Route Selection
- Evidence Verification

Based on the detected intent, the request is routed to one of the following pipelines:

- Static RAG Retrieval
- Live API Services
- System Information
- Clarification Workflow

This routing layer prevents incorrect retrievals and unnecessary LLM calls.

---

### Knowledge Base

The knowledge base is built entirely from trusted agricultural resources, including government schemes, official PDFs, legal documents, crop insurance policies, and farmer welfare programs.

## Phase 1 Evidence-First Workflow

- PDF Extraction
- OCR for scanned documents
- Text Cleaning
- Hindi-aware Normalization
- Chunk Generation
- Metadata Creation
- Vector Embedding

```text
language detection → typed intent + slots → allowed route
→ retrieve/tool result → evidence verification
→ static generation only after acceptance → citation/claim verification → final answer
```

It keeps MiniLM + lexical retrieval for static questions and uses allowlisted live-data tools for weather, mandi, and PM-KISAN status questions. Live prices and weather are rendered directly from validated tool output; an LLM never rewrites those current numeric facts. The model cannot choose a tool or browse arbitrary sites.

### Retrieval Engine

```json
{
  "question": "delhi",
  "conversation_id": "4d1cc9b5-6d9e-4f7c-84b2-c72fb437aabc"
}
```

The first response returns the canonical UUID to reuse on later turns. The
server loads the typed pending task from SQLite. The legacy `workflow_context`
request field is accepted by the frontend compatibility model but ignored; it
cannot override intent, slots, route, tools, evidence, or checkpoint state.

Responses include `schema_version`, `conversation_id`, `turn_id`, precise
detected/effective intents, transition, structured answer, citations, evidence,
typed tool result, errors, and the actual node trace. Existing frontend fields
such as `route`, `workflow_state`, `missing_fields`, `filled_slots`,
`answer_kind`, and `evidence_verified` remain available. The `/system` page and
system-info route expose the technical retrieval/workflow details for reviewers.

- MiniLM Embeddings
- ChromaDB Vector Storage
- Hybrid Semantic + Lexical Retrieval
- Evidence Verification
- Source Ranking

Only the highest-quality evidence is forwarded to the language model.

---

Run the Phase 1 foundation, held-out/adversarial, and compiled graph gates:

```bash
python validate_phase1_foundations.py
python validate_phase1_evidence_workflow.py
python validate_phase1_graph.py
```

The held-out fixture contains 50 cases for routing/slots, multi-turn
continue/switch/cancel behavior, jurisdiction and evidence sufficiency,
citations/amounts/dates, malformed context, live failures, insufficient
evidence, and retrieved prompt injection. The graph gate uses an offline chain
double and verifies SQLite close/reopen continuation and disabled pickle
fallback without network or model calls.

Run retrieval validation:

Questions containing rapidly changing information bypass the RAG pipeline.

Instead, they are routed to trusted live services.

Supported routes include:

- Weather Forecasts (Open-Meteo)
- Mandi Prices (Data.gov.in / Agmarknet)
- PM-KISAN Beneficiary Status (Official Portal)

This ensures responses remain current instead of relying on outdated indexed documents.

---

### Answer Generation

After retrieval, the verified evidence is passed to the configured language model.

Supported providers include:

- Gemini
- Ollama (Local)
- Template-based Fallback

Every generated response includes:

- Final Answer
- Supporting Sources
- Retrieval Metadata
- Workflow Information
- Route Details

This keeps responses transparent and source-grounded.

---

### Monitoring & Observability

The application integrates Prometheus and Grafana to monitor backend performance in real time.

Collected metrics include:

- API Requests
- Farmer Queries
- Query Latency
- Gemini API Usage
- RAG vs Live API Requests
- Backend Health Metrics

- The local PMFBY PDF copy may be an HTML/error page saved with a `.pdf` extension; crop-insurance coverage should be repaired with a valid official document or sample source.
- Live beneficiary status and payment status remain portal-guided because they are farmer-specific. Mandi prices require a Data.gov.in API key for live lookup; weather works without a key but should still be verified with IMD/local advisories before spraying.
- OCR requires local system Tesseract plus Python OCR packages; core English OCR is validated, while Indic OCR requires extra Tesseract language data.
- `data/` and `chroma_db/` are ignored intentionally for local/generated work. Public demos use checked-in `demo_data/chunks/` and `demo_chroma_db/`.
- The checked-in demo index still has the legacy v1 manifest. Runtime verifies vector/lexical ID parity; the next deliberate `chunk_and_embed.py --force` rebuild upgrades the artifact to manifest v2.

---

Built an India-focused, evidence-first farmer assistant using government/PDF ingestion, MiniLM + lexical Chroma retrieval, a typed LangGraph with server-owned SQLite state, deterministic live-data tools, citation/claim gates, FastAPI, and held-out adversarial evaluation.
