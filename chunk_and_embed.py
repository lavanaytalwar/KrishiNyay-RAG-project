"""
KrishiNyay — chunk_and_embed.py
Reads clean docs → splits into chunks → embeds → stores in ChromaDB.

EMBEDDING:
  Default      : paraphrase-multilingual-MiniLM-L12-v2 (Hindi+English, 384-dim)
  Fallback     : TF-IDF sklearn fallback (up to 1024 dimensions)

Run:
  python chunk_and_embed.py
  python chunk_and_embed.py --source pmkisan
  python chunk_and_embed.py --sample-only --force
  python chunk_and_embed.py --force
"""

import argparse, hashlib, json, logging, os, pickle, re, sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from typing import Optional

ROOT       = Path(__file__).resolve().parent
CLEAN_DIR  = ROOT / "data" / "processed" / "clean"
CHUNKS_DIR = ROOT / "data" / "chunks"
CHROMA_DIR = ROOT / "chroma_db"
LOGS_DIR   = ROOT / "logs"
for d in [CHUNKS_DIR, CHROMA_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / f"embed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("krishinyay.embedder")

CHUNK_SIZE    = 500
CHUNK_OVERLAP = 60
COLLECTION    = "krishinyay_v1"
MINILM_MODEL  = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TFIDF_MODEL   = "sklearn.feature_extraction.text.TfidfVectorizer"
MANIFEST_VERSION = 2
SEPARATORS    = ["\n\n", "\n", "।", ".", "?", "!", " ", ""]


# ── Text splitter ──────────────────────────────────────────────────────────
def split_text(text: str) -> list:
    if len(text) <= CHUNK_SIZE:
        return [text.strip()] if text.strip() else []
    for sep in SEPARATORS:
        if sep and sep in text:
            parts, chunks, current = text.split(sep), [], ""
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= CHUNK_SIZE:
                    current = candidate
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    overlap_start = max(0, len(current) - CHUNK_OVERLAP)
                    current = current[overlap_start:] + (sep if current else "") + part
            if current.strip():
                chunks.append(current.strip())
            return [c for c in chunks if len(c) > 30]
    return [text[i:i+CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]


# ── Embedders — deferred imports inside functions ──────────────────────────
def try_sentence_transformer():
    """Try loading multilingual SentenceTransformer. Returns (fn, dim) or (None, None)."""
    try:
        # Import inside function to avoid module-level torch crash
        from sentence_transformers import SentenceTransformer  # noqa
        model = SentenceTransformer(MINILM_MODEL)
        dim = model.get_sentence_embedding_dimension()
        log.info(f"✓ Multilingual SentenceTransformer loaded (dim={dim})")
        def embed(texts):
            return model.encode(texts, normalize_embeddings=True).tolist()
        return embed, dim
    except Exception as e:
        log.warning(f"SentenceTransformer unavailable: {type(e).__name__}: {str(e)[:80]}")
        return None, None


def build_tfidf(all_texts: list):
    """TF-IDF fallback — works in any environment, no GPU needed."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(
        max_features=1024,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[\w\-]+\b",
    )
    vec.fit(all_texts)
    dim = len(vec.get_feature_names_out())
    log.info(f"✓ TF-IDF fallback fitted (dim={dim}, docs={len(all_texts)})")
    log.info("  On your machine: pip install sentence-transformers for Hindi embeddings")

    def embed(texts):
        import numpy as np
        mat   = vec.transform(texts).toarray().astype(float)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (mat / norms).tolist()

    # Persist vectorizer for vector_store.py to reuse
    vec_path = CHROMA_DIR / "tfidf_vectorizer.pkl"
    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    log.info(f"  TF-IDF vectorizer saved → {vec_path}")
    return embed, dim


def load_tfidf():
    """Load the existing TF-IDF space for safe incremental updates."""
    import numpy as np

    vec_path = CHROMA_DIR / "tfidf_vectorizer.pkl"
    if not vec_path.exists():
        raise RuntimeError("Existing TF-IDF index is missing tfidf_vectorizer.pkl")
    with open(vec_path, "rb") as f:
        vec = pickle.load(f)

    def embed(texts):
        mat = vec.transform(texts).toarray().astype(float)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (mat / norms).tolist()

    return embed, len(vec.get_feature_names_out())


# ── Doc helpers ────────────────────────────────────────────────────────────
def doc_to_text(doc: dict) -> str:
    if "pages" in doc and doc["pages"]:
        return "\n\n".join(p["text"] for p in doc["pages"] if p.get("text","").strip())
    return doc.get("text", "").strip()


def safe_str(v) -> str:
    if isinstance(v, list):
        return ",".join(str(x) for x in v)
    return str(v) if v is not None else ""


def canonical_hash(value) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def document_content_hash(doc: dict) -> str:
    """Hash source content and metadata so edited documents are re-indexed."""
    return canonical_hash(doc)


def chunk_document(doc: dict, source_file: Path) -> tuple:
    """Return ``(document_info, chunks)`` while retaining page/section provenance."""
    source = doc.get("name", source_file.stem)
    doc_id = safe_str(doc.get("id") or source_file.stem)
    content_hash = document_content_hash(doc)
    base_meta = {
        "doc_id": doc_id,
        "source": safe_str(source),
        "display": safe_str(doc.get("display", "")),
        "url": safe_str(doc.get("url", "")),
        "category": safe_str(doc.get("category", "scheme")),
        "state": safe_str(doc.get("state", "central")),
        "priority": safe_str(doc.get("priority", "medium")),
        "language": safe_str(doc.get("language", "english")),
        "source_file": source_file.name,
        "content_hash": content_hash,
        "embedding_backend": "pending",
        "embedding_model": "pending",
        "build_id": "pending",
    }

    segments = []
    pages = doc.get("pages")
    if isinstance(pages, list) and pages:
        for page_index, page in enumerate(pages, 1):
            if not isinstance(page, dict):
                continue
            text = safe_str(page.get("text", "")).strip()
            if not text:
                continue
            page_number = page.get("page", page.get("page_number", page_index))
            section = page.get(
                "section",
                page.get("heading", page.get("title", doc.get("section", ""))),
            )
            segments.append((text, safe_str(page_number), safe_str(section)))
    else:
        sections = doc.get("sections")
        if isinstance(sections, list) and sections:
            for section_index, section in enumerate(sections, 1):
                if isinstance(section, dict):
                    text = safe_str(section.get("text", "")).strip()
                    section_name = section.get(
                        "section", section.get("heading", section.get("title", section_index))
                    )
                else:
                    text = safe_str(section).strip()
                    section_name = section_index
                if text:
                    segments.append((text, "", safe_str(section_name)))
        else:
            text = safe_str(doc.get("text", "")).strip()
            if text:
                segments.append((text, safe_str(doc.get("page", "")), safe_str(doc.get("section", ""))))

    records = []
    chunk_index = 0
    for text, page, section in segments:
        for chunk in split_text(text):
            meta = dict(base_meta)
            meta.update({
                "page": page,
                "section": section,
                "chunk_idx": str(chunk_index),
            })
            records.append({
                "id": f"{doc_id}_c{chunk_index}",
                "text": chunk,
                "meta": meta,
            })
            chunk_index += 1

    return {
        "doc_id": doc_id,
        "source": safe_str(source),
        "content_hash": content_hash,
        "source_file": source_file.name,
    }, records


# ── ChromaDB ───────────────────────────────────────────────────────────────
def get_collection(force=False):
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if force:
        try:
            client.delete_collection(COLLECTION)
            log.info(f"Deleted existing collection '{COLLECTION}'")
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def collection_dimension(col) -> Optional[int]:
    try:
        sample = col.peek(1)
        embeddings = sample.get("embeddings")
        if embeddings is not None and len(embeddings):
            return len(embeddings[0])
    except Exception:
        pass
    return None


def collection_snapshot(col) -> list:
    """Read one complete, aligned Chroma snapshot or fail the build."""
    try:
        raw = col.get(include=["documents", "metadatas"])
    except Exception as exc:
        raise RuntimeError("Could not read Chroma collection for index validation") from exc

    ids = list(raw.get("ids") or [])
    documents = list(raw.get("documents") or [])
    metadatas = list(raw.get("metadatas") or [])
    if not (len(ids) == len(documents) == len(metadatas)):
        raise RuntimeError("Chroma returned misaligned IDs, documents, and metadata")
    if len(ids) != len(set(ids)):
        raise RuntimeError("Chroma collection contains duplicate chunk IDs")
    return [
        {"id": str(chunk_id), "text": text or "", "meta": meta or {}}
        for chunk_id, text, meta in zip(ids, documents, metadatas)
    ]


def indexed_doc_records(col, doc_id: str) -> list:
    try:
        raw = col.get(
            where={"doc_id": doc_id},
            include=["metadatas"],
        )
    except Exception as exc:
        raise RuntimeError(f"Could not inspect indexed document {doc_id}") from exc
    ids = list(raw.get("ids") or [])
    metadatas = list(raw.get("metadatas") or [])
    if len(ids) != len(metadatas):
        raise RuntimeError(f"Chroma returned incomplete metadata for document {doc_id}")
    return [
        {"id": str(chunk_id), "meta": meta or {}}
        for chunk_id, meta in zip(ids, metadatas)
    ]


def already_indexed(col, doc_id: str) -> bool:
    """Compatibility helper; build skipping additionally validates content hashes."""
    return bool(indexed_doc_records(col, doc_id))


def indexed_doc_is_current(
    existing: list,
    expected: list,
    content_hash: str,
    backend: str,
    dim: int,
) -> bool:
    if not existing:
        return False
    if {item["id"] for item in existing} != {item["id"] for item in expected}:
        return False
    return all(
        str(item["meta"].get("content_hash", "")) == content_hash
        and str(item["meta"].get("embedding_backend", "")) == backend
        and str(item["meta"].get("embedding_dim", "")) == str(dim)
        for item in existing
    )


def delete_ids(col, ids: list) -> None:
    for start in range(0, len(ids), 500):
        col.delete(ids=ids[start:start + 500])


def corpus_checksum(records: list) -> str:
    """Checksum the logical source-document versions represented by the index."""
    by_doc = defaultdict(list)
    for record in records:
        doc_id = safe_str(record["meta"].get("doc_id", ""))
        by_doc[doc_id].append(record)

    document_versions = {}
    for doc_id, doc_records in sorted(by_doc.items()):
        hashes = {
            safe_str(record["meta"].get("content_hash", ""))
            for record in doc_records
            if record["meta"].get("content_hash")
        }
        if len(hashes) == 1:
            document_versions[doc_id] = next(iter(hashes))
        else:
            document_versions[doc_id] = canonical_hash([
                {
                    "id": record["id"],
                    "text": record["text"],
                    "source": safe_str(record["meta"].get("source", "")),
                    "url": safe_str(record["meta"].get("url", "")),
                }
                for record in sorted(doc_records, key=lambda item: item["id"])
            ])
    return canonical_hash(document_versions)


def ensure_content_hashes(records: list) -> None:
    """Backfill deterministic hashes when upgrading untouched legacy chunks."""
    by_doc = defaultdict(list)
    for record in records:
        by_doc[safe_str(record["meta"].get("doc_id", ""))].append(record)

    for doc_records in by_doc.values():
        hashes = {
            safe_str(record["meta"].get("content_hash", ""))
            for record in doc_records
            if record["meta"].get("content_hash")
        }
        if len(hashes) == 1:
            content_hash = next(iter(hashes))
        else:
            content_hash = canonical_hash([
                {
                    "id": record["id"],
                    "text": record["text"],
                    "source": safe_str(record["meta"].get("source", "")),
                    "url": safe_str(record["meta"].get("url", "")),
                }
                for record in sorted(doc_records, key=lambda item: item["id"])
            ])
        for record in doc_records:
            record["meta"]["content_hash"] = content_hash


def make_build_id(corpus_hash: str, backend: str, model: str, dim: int) -> str:
    fingerprint = {
        "collection": COLLECTION,
        "corpus_checksum": corpus_hash,
        "embedding_backend": backend,
        "embedding_model": model,
        "embedding_dim": dim,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    return canonical_hash(fingerprint)[:20]


def write_index_artifacts(col, backend: str, model: str, dim: int, build_stats: dict) -> dict:
    """Stamp, export, and verify one coherent Chroma + lexical build."""
    records = collection_snapshot(col)
    ensure_content_hashes(records)
    corpus_hash = corpus_checksum(records)
    build_id = make_build_id(corpus_hash, backend, model, dim)

    BATCH = 500
    for start in range(0, len(records), BATCH):
        batch = records[start:start + BATCH]
        updated_metadatas = []
        for record in batch:
            metadata = dict(record["meta"])
            metadata["build_id"] = build_id
            updated_metadatas.append(metadata)
            record["meta"] = metadata
        col.update(
            ids=[record["id"] for record in batch],
            metadatas=updated_metadatas,
        )

    records.sort(key=lambda item: item["id"])
    lines = []
    for record in records:
        payload = {"id": record["id"], "text": record["text"], **record["meta"]}
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    jsonl_payload = "".join(f"{line}\n" for line in lines)
    lexical_checksum = hashlib.sha256(jsonl_payload.encode("utf-8")).hexdigest()

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = CHUNKS_DIR / "all_chunks.jsonl"
    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    jsonl_tmp.write_text(jsonl_payload, encoding="utf-8")
    os.replace(str(jsonl_tmp), str(jsonl_path))

    verified_records = collection_snapshot(col)
    chroma_ids = {record["id"] for record in verified_records}
    lexical_ids = {record["id"] for record in records}
    if chroma_ids != lexical_ids or len(chroma_ids) != len(records):
        raise RuntimeError("Chroma and lexical chunk IDs differ after export")
    if any(record["meta"].get("build_id") != build_id for record in verified_records):
        raise RuntimeError("Chroma build ID stamping did not complete")

    document_ids = {
        safe_str(record["meta"].get("doc_id", ""))
        for record in records
    }
    source_names = {
        safe_str(record["meta"].get("source", ""))
        for record in records
    }
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "collection": COLLECTION,
        "build_id": build_id,
        "corpus_checksum": corpus_hash,
        "lexical_checksum": lexical_checksum,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_chunks": len(records),
        "document_count": len(document_ids),
        "source_count": len(source_names),
        "upserted": int(build_stats.get("upserted", 0)),
        "skipped": int(build_stats.get("skipped", 0)),
        "removed": int(build_stats.get("removed", 0)),
        "embedding_backend": backend,
        "embedding_model": model,
        "embedding_dimension": dim,
        "embedding_dim": dim,
        "embedded_at": datetime.now().isoformat(),
    }
    manifest_path = CHUNKS_DIR / "embed_meta.json"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(str(manifest_tmp), str(manifest_path))
    return manifest


# ── Main ───────────────────────────────────────────────────────────────────
def run(source_filter=None, force=False, sample_only=False):
    log.info("=" * 60)
    log.info("  CHUNK & EMBED  —  KrishiNyay Phase 2")
    log.info("=" * 60)

    # 1. Discover clean docs
    sample_dir = ROOT / "sample_data"
    if sample_only:
        search_dirs = [sample_dir]
    else:
        search_dirs = [
            CLEAN_DIR,
            ROOT / "data" / "raw" / "schemes",        # fallback to raw if clean not yet run
            ROOT / "data" / "raw" / "state_schemes",
            sample_dir,                                # tracked demo corpus for fresh clones
        ]
    all_files = []
    for d in search_dirs:
        if d.exists():
            all_files.extend(sorted(d.glob("*.json")))

    if source_filter:
        all_files = [f for f in all_files if source_filter in f.stem]

    # Deduplicate by stem while preserving source-directory precedence.
    seen, unique = set(), []
    for f in all_files:
        if f.stem not in seen:
            seen.add(f.stem)
            unique.append(f)

    if not unique:
        log.error("No docs found. Run Phase 1 or use tracked sample_data/*.json")
        return

    log.info(f"Found {len(unique)} doc(s)")

    # 2. Load + chunk all docs. Page boundaries remain explicit so citations
    # can point back to the originating page instead of a flattened document.
    all_records = []
    documents = []
    seen_doc_ids = set()
    load_errors = []
    for f in unique:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
            document, chunks = chunk_document(doc, f)
            doc_id = document["doc_id"]
            if doc_id in seen_doc_ids:
                raise RuntimeError(f"Duplicate document ID discovered: {doc_id}")
            seen_doc_ids.add(doc_id)
            documents.append(document)
            all_records.extend(chunks)
            log.info(f"  Chunked: {document['source']:40s} → {len(chunks)} chunks")
        except Exception as e:
            load_errors.append(f"{f.name}: {e}")
            log.error(f"  Could not prepare {f.name}: {e}")

    if load_errors:
        raise RuntimeError(
            "Corpus preparation failed; the serving index was not modified: "
            + "; ".join(load_errors)
        )

    log.info(f"  Total chunks: {len(all_records)}")
    if not all_records:
        raise RuntimeError("Discovered documents did not produce any indexable chunks")

    # 3. Open the collection, then load an embedding backend compatible with
    # any vectors already present. A backend/dimension mismatch requires an
    # explicit full rebuild instead of producing a mixed, unusable index.
    col = get_collection(force=False)
    existing_count = 0 if force else col.count()
    existing_dim = None if force else collection_dimension(col)
    prior_manifest_path = CHUNKS_DIR / "embed_meta.json"
    try:
        prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    except Exception:
        prior_manifest = {}

    all_texts = [r["text"] for r in all_records]
    existing_backend = safe_str(prior_manifest.get("embedding_backend", "")).upper()
    existing_tfidf = existing_count and (
        existing_backend == "TF-IDF"
        or (existing_dim == 1024 and (CHROMA_DIR / "tfidf_vectorizer.pkl").exists())
    )
    if existing_tfidf:
        embed_fn, dim = load_tfidf()
        backend = "TF-IDF"
        model_name = TFIDF_MODEL
        log.info("✓ Existing TF-IDF embedding space loaded for incremental update")
    else:
        embed_fn, dim = try_sentence_transformer()
        backend = "MiniLM"
        model_name = MINILM_MODEL
        if embed_fn is None:
            backend = "TF-IDF"
            model_name = TFIDF_MODEL
            if existing_count:
                raise RuntimeError(
                    "The existing index requires MiniLM, but MiniLM is unavailable. "
                    "Install/cache sentence-transformers; do not mix TF-IDF vectors into this index."
                )
            embed_fn, dim = build_tfidf(all_texts)

    if existing_count and existing_dim and existing_dim != dim:
        raise RuntimeError(
            f"Existing collection dimension is {existing_dim}, but {backend} produces {dim}. "
            "Re-run with --force only when intentionally rebuilding the whole index."
        )

    if force:
        col = get_collection(force=True)
    for record in all_records:
        record["meta"]["embedding_backend"] = backend
        record["meta"]["embedding_model"] = model_name
        record["meta"]["embedding_dim"] = str(dim)

    # 4. Embed changed documents only. Incremental skipping requires the same
    # content hash, chunk IDs, backend, and dimension; doc_id alone is not proof
    # that the stored text is current.
    records_by_doc = defaultdict(list)
    for record in all_records:
        records_by_doc[record["meta"]["doc_id"]].append(record)

    upserted = skipped = removed = 0
    BATCH = 64

    for document in documents:
        doc_id = document["doc_id"]
        records = records_by_doc.get(doc_id, [])
        existing = indexed_doc_records(col, doc_id)
        if indexed_doc_is_current(
            existing,
            records,
            document["content_hash"],
            backend,
            dim,
        ):
            log.info(f"  ↩  Skip (content unchanged): {doc_id:40s} ({len(records)} chunks)")
            skipped += len(records)
            continue

        if existing:
            old_ids = [item["id"] for item in existing]
            delete_ids(col, old_ids)
            removed += len(old_ids)
            log.info(f"  ↻  Replacing changed document: {doc_id} ({len(old_ids)} old chunks)")

        for i in range(0, len(records), BATCH):
            batch = records[i:i+BATCH]
            texts = [r["text"] for r in batch]
            embs  = embed_fn(texts)
            col.upsert(
                ids        = [r["id"]   for r in batch],
                embeddings = embs,
                documents  = texts,
                metadatas  = [r["meta"] for r in batch],
            )
            upserted += len(batch)
        log.info(
            f"  ✓ Embedded: {doc_id:40s} "
            f"({len(records)} chunks, source={document['source']})"
        )

    # A full-corpus run owns the complete serving index, so remove chunks for
    # documents that no longer exist. A --source incremental update leaves
    # unrelated documents untouched.
    if source_filter is None:
        desired_ids = {record["id"] for record in all_records}
        current_ids = {record["id"] for record in collection_snapshot(col)}
        stale_ids = sorted(current_ids - desired_ids)
        if stale_ids:
            delete_ids(col, stale_ids)
            removed += len(stale_ids)
            log.info(f"  Removed stale chunks: {len(stale_ids)}")

    # 5. Export JSONL from Chroma itself, stamp a deterministic build ID, and
    # verify both retrieval views contain exactly the same chunk IDs.
    manifest = write_index_artifacts(
        col,
        backend=backend,
        model=model_name,
        dim=dim,
        build_stats={
            "upserted": upserted,
            "skipped": skipped,
            "removed": removed,
        },
    )
    jsonl_path = CHUNKS_DIR / "all_chunks.jsonl"

    log.info(f"\n  Upserted : {upserted}")
    log.info(f"  Skipped  : {skipped}")
    log.info(f"  Removed  : {removed}")
    log.info(f"  Build ID : {manifest['build_id']}")
    log.info(f"  Corpus   : {manifest['corpus_checksum']}")
    log.info(f"  JSONL    → {jsonl_path}")
    log.info(f"  ChromaDB → {CHROMA_DIR}")
    log.info(f"\n  Done. Run: python validate_corpus.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=None)
    p.add_argument("--force",  action="store_true")
    p.add_argument("--sample-only", action="store_true",
                   help="Index only tracked sample_data/*.json for a portable demo")
    args = p.parse_args()
    run(source_filter=args.source, force=args.force, sample_only=args.sample_only)
