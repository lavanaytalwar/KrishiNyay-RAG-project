"""
KrishiNyay — rag_chain.py
The full RAG chain: retrieve context → build prompt → generate answer.

LLM STRATEGY:
  Local demo  : Ollama (Llama 3.1 8B running locally — free, private)
  Hosted demo : Gemini or OpenRouter via API key
  Dev/fallback: Anthropic API (claude-haiku — fast, cheap, great Hindi)
  Offline test: Template answer (no LLM needed — proves retrieval works)

Usage:
    from rag_chain import RAGChain
    chain = RAGChain()
    answer = chain.ask("PM-KISAN ke liye kaun eligible hai?")
    print(answer)
"""

import os, logging, re, time
from pathlib import Path
from typing import Optional

from language_policy import detect_answer_language, prompt_language_instruction, requires_english_answer
from query_utils import normalize_query

log = logging.getLogger("krishinyay.rag_chain")
GENERIC_GENERATION_ERROR = "Answer generation is temporarily unavailable; showing a source-grounded fallback."

# ── Prompt templates ───────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are KrishiNyay AI — a helpful assistant for Indian farmers.
You answer questions about government schemes, crop management, legal rights, and financial inclusion.
Always follow REQUIRED ANSWER LANGUAGE.
If REQUIRED ANSWER LANGUAGE says English, answer in English only. Do not use Hindi or Devanagari except official scheme names.
If REQUIRED ANSWER LANGUAGE says Hindi/Hinglish, answer in simple Roman Hindi/Hinglish, not formal English.
Base your answer ONLY on the provided context. If the context doesn't have enough information, say so clearly.
Keep answers concise, practical, and easy for a farmer to understand.
When mentioning amounts or deadlines, be specific.
Do not invent eligibility, prices, weather, status, or application outcomes.
Prefer 2-5 short bullets or short paragraphs.
If the question needs live farmer-specific data, say it must be checked on the official/live source."""

RAG_PROMPT_TEMPLATE = """{system}

CONTEXT (retrieved from KrishiNyay knowledge base):
{context}

USER QUESTION: {question}
REQUIRED ANSWER LANGUAGE: {answer_language}

ANSWER:"""

EVIDENCE_SYNTHESIS_PROMPT_TEMPLATE = """{system}

VERIFIED EVIDENCE:
{evidence}

USER QUESTION: {question}
REQUIRED ANSWER LANGUAGE: {answer_language}

Write the final farmer-facing answer using only the verified evidence.
Preserve official URLs exactly when they appear in the evidence.
Do not add new facts beyond the verified evidence.

ANSWER:"""


def format_context(results: list[dict]) -> str:
    """Format retrieved chunks into a clean context block."""
    parts = []
    for i, r in enumerate(results, 1):
        source_label = r.get("display") or r.get("source", "Unknown")
        location = ""
        if r.get("page") not in (None, ""):
            location = f", page {r['page']}"
        elif r.get("section"):
            location = f", section {r['section']}"
        parts.append(
            f"[Evidence ev_{i}: {source_label}{location}]\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)


def _answer_looks_english(answer: str) -> bool:
    devanagari_chars = sum(1 for char in answer if "\u0900" <= char <= "\u097F")
    return devanagari_chars <= max(4, len(answer) // 20)


def _sanitize_llm_error(exc: Exception) -> str:
    """Return a short, user-safe generation error message."""
    message = str(exc).strip()
    if not message:
        return "The local model did not return a usable response."
    message = re.sub(r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1[redacted]", message, flags=re.IGNORECASE)
    for secret_name in ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]:
        secret_value = os.environ.get(secret_name, "").strip()
        if secret_value:
            message = message.replace(secret_value, "[redacted]")
    if len(message) > 220:
        message = message[:217].rstrip() + "..."
    return message


def _gemini_api_key_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


# ── LLM backends ───────────────────────────────────────────────────────────

def _call_anthropic(prompt: str) -> str:
    """Call Anthropic API — fast and reliable for Hindi."""
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()

def _call_gemini(prompt: str) -> str:
    """Call Gemini REST using the existing requests runtime dependency."""
    import requests

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Gemini API key is not configured.")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise RuntimeError("Invalid Gemini model name.")
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": api_key},
        json={
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
        },
        timeout=60,
    )
    if not response.ok:
        try:
            status = str(response.json().get("error", {}).get("status", "unknown"))
        except ValueError:
            status = "unknown"
        log.warning("Gemini API rejected request: HTTP %s, status=%s", response.status_code, status if re.fullmatch(r"[A-Z_]+", status) else "unknown")
    response.raise_for_status()
    candidates = response.json().get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
    answer = "\n".join(part["text"] for part in parts if part.get("text") and not part.get("thought")).strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")
    return answer


def _call_openrouter(prompt: str) -> str:
    """Call OpenRouter's OpenAI-compatible chat API."""
    import requests

    model = os.environ.get("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get("APP_URL", "http://localhost:8000"),
            "X-Title": "KrishiNyay AI",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_ollama(prompt: str, model: str = "llama3.1:8b") -> str:
    """Call local Ollama instance — free, runs on your machine."""
    import requests
    timeout = int(os.environ.get("OLLAMA_TIMEOUT", "180"))
    num_predict = int(os.environ.get("OLLAMA_NUM_PREDICT", "450"))
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "10m",
                "options": {
                    "temperature": 0.1,
                    "num_predict": num_predict,
                },
            },
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Ollama timed out after {timeout}s. The model may still be loading; retry the request."
        ) from exc
    except requests.ConnectionError as exc:
        raise RuntimeError(
            "Ollama is not reachable at http://localhost:11434. Start it with: brew services start ollama"
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("error", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {detail[:180]}")

    try:
        payload = resp.json()
    except ValueError as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc

    if payload.get("error"):
        raise RuntimeError(f"Ollama error: {payload['error']}")

    answer = str(payload.get("response", "")).strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")
    return answer


def _clip_excerpt(text: str, limit: int) -> str:
    """Shorten an extract at a sentence or word boundary instead of mid-word."""
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    sentence_end = max(clipped.rfind(". "), clipped.rfind(".\n"))
    if sentence_end >= limit * 0.6:
        return clipped[: sentence_end + 1]
    word_end = clipped.rfind(" ")
    if word_end > 0:
        clipped = clipped[:word_end]
    return clipped.rstrip(" ,;:") + "…"


def _template_answer(
    question: str,
    results: list[dict],
    answer_language: Optional[str] = None,
) -> str:
    """
    No-LLM fallback: construct answer directly from top chunk.
    Proves retrieval works even without a running LLM.
    """
    if not results:
        return "Maafi kijiye, is sawaal ka jawab hamari knowledge base mein nahi mila."
    top     = results[0]
    source  = top.get("display") or top.get("source", "")
    excerpt = _clip_excerpt(top["text"], 400)
    resolved_language = detect_answer_language(question, fallback=answer_language)
    if resolved_language == "hinglish":
        return (
            f"Official source {source} mein yeh jankari mili:\n\n"
            f"{excerpt}\n\n"
            "Is extract ko official source se verify karein. [ev_1]"
        )
    return (
        f"Official source: {source}\n\n"
        f"{excerpt}\n\n"
        "Verify this extract against the linked official source. [ev_1]"
    )


def _source_payload(results: list[dict]) -> list[dict]:
    """Return stable evidence metadata used by the API and citation validator."""
    payload = []
    for index, result in enumerate(results, 1):
        chunk_id = str(result.get("id") or f"retrieved_chunk_{index}")
        build_id = str(result.get("index_build_id") or result.get("build_id") or "legacy_v1")
        combined_score = result.get("hybrid_score", result.get("similarity", 0.0))
        payload.append({
            "evidence_id": f"ev_{index}",
            "id": chunk_id,
            "chunk_id": chunk_id,
            "doc_id": result.get("doc_id") or result.get("source") or chunk_id,
            "display": result.get("display", ""),
            "url": result.get("url", ""),
            "similarity": result.get("similarity"),
            "vector_score": result.get("vector_score", result.get("similarity", 0.0)),
            "lexical_score": result.get("lexical_score", 0.0),
            "hybrid_score": combined_score,
            "combined_score": combined_score,
            "retrieval_method": result.get("retrieval_method", "vector"),
            "category": result.get("category", ""),
            "state": result.get("state", ""),
            "source": result.get("source", ""),
            "doc_type": result.get("doc_type", ""),
            "page": result.get("page") or None,
            "section": result.get("section") or None,
            "index_build_id": build_id,
            "text": result.get("text", ""),
        })
    return payload


def _choose_llm():
    """
    Pick the best available LLM backend:
    1. Ollama (local Llama 3.1, preferred for private generation)
    2. Gemini API (hosted demo)
    3. OpenRouter API (hosted model router)
    4. Anthropic API (dev fallback)
    5. Template fallback (always works, no LLM needed)
    """
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower() or "auto"
    configured_ollama = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")

    if provider == "gemini":
        if not _gemini_api_key_configured():
            raise RuntimeError("LLM_PROVIDER=gemini requires GEMINI_API_KEY.")
        log.info("Using Gemini API")
        return "gemini", _call_gemini

    if provider == "openrouter":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY.")
        log.info("Using OpenRouter API")
        return "openrouter", _call_openrouter

    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY.")
        log.info("Using Anthropic API")
        return "anthropic", _call_anthropic

    if provider == "template":
        log.warning("LLM_PROVIDER=template — using template fallback")
        return "template", None

    if provider not in {"auto", "ollama"}:
        raise RuntimeError(
            "Unsupported LLM_PROVIDER. Use auto, ollama, gemini, openrouter, anthropic, or template."
        )

    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            if configured_ollama in models:
                log.info(f"✓ Using Ollama: {configured_ollama}")
                return (
                    f"ollama:{configured_ollama}",
                    lambda prompt: _call_ollama(prompt, configured_ollama),
                )
            log.warning(
                "Ollama is running, but required model '%s' is not installed. "
                "Run: ollama pull %s",
                configured_ollama,
                configured_ollama,
            )
    except Exception:
        pass

    if provider == "ollama":
        raise RuntimeError(
            f"LLM_PROVIDER=ollama requires Ollama running with model '{configured_ollama}'. "
            f"Run: ollama pull {configured_ollama}"
        )

    if _gemini_api_key_configured():
        log.info("Using Gemini API")
        return "gemini", _call_gemini

    if os.environ.get("OPENROUTER_API_KEY"):
        log.info("Using OpenRouter API")
        return "openrouter", _call_openrouter

    # Try Anthropic
    if os.environ.get("ANTHROPIC_API_KEY"):
        log.info("✓ Using Anthropic API (claude-haiku)")
        return "anthropic", _call_anthropic

    # Template fallback
    log.warning("No LLM backend found — using template fallback")
    log.warning("  For Gemini : set GEMINI_API_KEY in the backend environment")
    log.warning("  For OpenRouter: set OPENROUTER_API_KEY in the backend environment")
    log.warning("  For Ollama : install ollama.com → ollama pull %s", configured_ollama)
    log.warning("  For Anthropic: set ANTHROPIC_API_KEY in the backend environment")
    return "template", None


# ── RAG Chain ──────────────────────────────────────────────────────────────

class RAGChain:
    def __init__(self, n_results: int = 4):
        from vector_store import VectorStore
        self.store     = VectorStore()
        self.n_results = n_results
        self.llm_provider, self.llm_fn = _choose_llm()
        log.info(f"RAGChain ready (n_results={n_results})")

    def retrieve(
        self,
        question: str,
        *,
        n_results: Optional[int] = None,
        category: Optional[str] = None,
        state: Optional[str] = None,
    ) -> dict:
        """Retrieve evidence without generating an answer.

        Phase 1 calls this as a dedicated graph node so an evidence gate can
        accept, clarify, or abstain before any LLM invocation.
        """
        normalized_question = normalize_query(question)
        results = self.store.query(
            normalized_question,
            n=n_results or self.n_results,
            category=category,
            state=state,
        )
        return {
            "question": question,
            "normalized_question": normalized_question,
            "results": results,
            "sources": _source_payload(results),
            "context": format_context(results),
            "n_chunks": len(results),
        }

    def generate_from_results(
        self,
        *,
        question: str,
        results: list[dict],
        answer_language: Optional[str] = None,
    ) -> dict:
        """Generate from evidence that has already passed the graph gate."""
        context = format_context(results)
        sources = _source_payload(results)
        resolved_answer_language = detect_answer_language(question, fallback=answer_language)
        answer_language_instruction = prompt_language_instruction(resolved_answer_language)
        prompt = RAG_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            context=context,
            question=question,
            answer_language=answer_language_instruction,
        )

        generation_status = "template_fallback"
        generation_error = None
        if self.llm_fn:
            try:
                answer = self.llm_fn(prompt)
                generation_status = "generated"
                if requires_english_answer(resolved_answer_language) and not _answer_looks_english(answer):
                    answer = _template_answer(question, results, resolved_answer_language)
                    generation_status = "language_validation_fallback"
                    generation_error = "Generated answer failed deterministic language validation."
            except Exception as exc:
                generation_error = GENERIC_GENERATION_ERROR
                log.warning(
                    "LLM call failed for provider %s (%s) — using evidence extract",
                    self.llm_provider,
                    exc.__class__.__name__,
                )
                answer = _template_answer(question, results, resolved_answer_language)
        else:
            generation_error = "No LLM backend configured."
            answer = _template_answer(question, results, resolved_answer_language)

        citations = [
            {
                "citation_id": f"cite_{index}",
                "evidence_id": source["evidence_id"],
                "label": source.get("display") or source.get("source") or "Official source",
                "source_url": source.get("url", ""),
                "page": source.get("page"),
                "section": source.get("section") or None,
            }
            for index, source in enumerate(sources, 1)
        ]
        citation_ids = [citation["citation_id"] for citation in citations]
        return {
            "question": question,
            "answer_language": resolved_answer_language,
            "answer": answer,
            "sources": sources,
            "context": context,
            "n_chunks": len(results),
            "mode": "rag",
            "route": "rag",
            "llm_provider": self.llm_provider,
            "generation_status": generation_status,
            "generation_error": generation_error,
            "structured_answer": {
                "summary": answer,
                "summary_citation_ids": citation_ids,
                "steps": [],
                "eligibility": [],
                "documents": [],
                "warnings": [],
                "next_action": {
                    "text": "Verify the cited official sources before acting.",
                    "citation_ids": citation_ids[:1],
                } if citation_ids else None,
                "citations": citations,
                "answer_language": resolved_answer_language,
                "answer_kind": "generated",
            },
            "citations": citations,
        }

    def ask(
        self,
        question: str,
        category: Optional[str] = None,
        state: Optional[str] = None,
        answer_language: Optional[str] = None,
        verbose: bool = False,
    ) -> dict:
        """
        Full RAG pipeline: retrieve → build prompt → generate.
        Returns dict with: answer, sources, context, question
        """
        retrieval = self.retrieve(
            question,
            category=category,
            state=state,
        )
        results = retrieval["results"]

        if verbose:
            log.info(f"\nQuery: {question}")
            for i, r in enumerate(results, 1):
                log.info(f"  [{i}] {r['display']} (sim={r['similarity']}) — {r['text'][:80]}...")

        response = self.generate_from_results(
            question=question,
            results=results,
            answer_language=answer_language,
        )
        response["normalized_question"] = retrieval["normalized_question"]
        return response

    def synthesize_from_evidence(
        self,
        *,
        question: str,
        evidence: str,
        sources: list[dict],
        answer_language: Optional[str] = None,
    ) -> dict:
        """Generate a final answer from already-verified tool evidence."""
        resolved_answer_language = detect_answer_language(question, fallback=answer_language)
        answer_language_instruction = prompt_language_instruction(resolved_answer_language)
        prompt = EVIDENCE_SYNTHESIS_PROMPT_TEMPLATE.format(
            system=SYSTEM_PROMPT,
            evidence=evidence,
            question=question,
            answer_language=answer_language_instruction,
        )

        generation_status = "tool_answer_fallback"
        generation_error = None
        answer = evidence

        if self.llm_fn:
            try:
                answer = self.llm_fn(prompt)
                generation_status = "generated_from_verified_evidence"
                if requires_english_answer(resolved_answer_language) and not _answer_looks_english(answer):
                    retry_prompt = (
                        f"{prompt}\n\n"
                        "IMPORTANT: Answer in English only. Do not use Hindi or Devanagari. "
                        "Give the final answer now in concise farmer-facing English."
                    )
                    answer = self.llm_fn(retry_prompt)
                    generation_status = "generated_from_verified_evidence_after_language_retry"
            except Exception as exc:
                generation_error = GENERIC_GENERATION_ERROR
                log.warning(
                    "Evidence synthesis failed for provider %s (%s) — using verified tool answer",
                    self.llm_provider,
                    exc.__class__.__name__,
                )

        return {
            "answer": answer,
            "sources": sources,
            "llm_provider": self.llm_provider,
            "generation_status": generation_status,
            "generation_error": generation_error,
            "answer_language": resolved_answer_language,
        }

    def ask_simple(self, question: str) -> str:
        """Convenience: returns just the answer string."""
        return self.ask(question)["answer"]
