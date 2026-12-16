# KrishiNyay AI on Render

This is the supported public-demo deployment path. It uses Render's native
Python runtime, the packaged retrieval index, and Gemini for grounded answer
generation. Docker is not required for this path.

## Deployment Configuration

`render.yaml` creates one free web service in the Singapore region with these
runtime settings:

```env
DEMO_PUBLIC=true
ENABLE_LIVE_INGEST=false
CHROMA_PATH=demo_chroma_db
CHROMA_RUNTIME_PATH=/tmp/krishinyay-chroma
CHUNKS_DIR=demo_data/chunks
WORKFLOW_DB_PATH=/tmp/krishinyay-workflow.sqlite3
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
```

`GEMINI_API_KEY` is declared with `sync: false`. Enter it in Render's secret
environment-variable prompt or service dashboard. Never put the value in
`render.yaml`, `.env.example`, frontend code, logs, or Git.

Optional live mandi prices use `DATA_GOV_IN_API_KEY` or `AGMARKNET_API_KEY`.
Weather uses Open-Meteo without a key and links to IMD/Mausam for verification.

## Deploy

1. Push the repository to the Git provider connected to Render.
2. In Render, create a new Blueprint and select this repository.
3. Confirm the `krishinyay-ai` free service in the Singapore region.
4. Enter `GEMINI_API_KEY` when Render asks for the unsynced secret.
5. Apply the Blueprint and wait for the `/health` check to pass.
6. Open the generated `onrender.com` URL.

Render runs:

```text
Build: pip install -r requirements.txt
Start: uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1
```

The packaged retrieval artifacts must remain in the deployed repository:

```text
demo_chroma_db/
demo_data/chunks/all_chunks.jsonl
demo_data/chunks/embed_meta.json
```

Public mode copies Chroma to `/tmp` before opening it, so the checked-in index
is not modified. The SQLite conversation file also lives under `/tmp`.

## Validate Before Deployment

Run the local-safe public configuration test:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python validate_public_demo.py
```

When `GEMINI_API_KEY` is present only in the backend shell, run the launch gate:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python validate_public_demo.py --require-gemini
```

Then run the full offline-compatible regression suite:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/krishinyay_pycache \
  krishinyay-env/bin/python run_regression_suite.py --skip-generation
```

## Verify the Deployed URL

- `/health` reports `demo_public=true`, `public_demo_ready=true`, and
  `llm_provider=gemini`.
- A PM-KISAN question returns a cited static RAG answer.
- A weather question asks for location and continues on the next turn.
- A mandi question returns live data when a key is configured, or safe official
  portal guidance when it is not.
- New Chat clears the current server-side conversation.
- `POST /ingest` returns HTTP 403.
- The Gemini key does not appear in HTML, JavaScript, logs, or JSON responses.

## Free-Service Limitations

Render's free filesystem is temporary. Conversations can reset after the
service sleeps, restarts, or redeploys; this is acceptable for this college
demo and no external database is required. Free services can also cold-start
after being idle, so open the URL a few minutes before demonstrating it.

The frontend warns users not to enter Aadhaar, bank, phone, or other personal
details. Important scheme decisions should still be checked on the linked
official portal.

## Local Backup

If the hosted service is unavailable, run the same app locally:

```bash
export WORKFLOW_DB_PATH=data/workflow_checkpoints.sqlite3
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. Without Gemini or Ollama, the evidence-grounded
template fallback remains available.
