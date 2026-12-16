"""
KrishiNyay — vector_store.py
Clean interface for querying ChromaDB.
Used by rag_chain.py and validate_corpus.py.

Usage:
    from vector_store import VectorStore
    vs = VectorStore()
    results = vs.query("PM-KISAN ke liye kaun eligible hai", n=3)
"""

import hashlib, json, pickle, logging, math, os, re, shutil, sqlite3, tempfile
from collections import Counter
from pathlib import Path
from typing import Optional
import chromadb

log = logging.getLogger("krishinyay.vector_store")

ROOT       = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = ROOT / ("chroma_db" if (ROOT / "chroma_db" / "chroma.sqlite3").exists() else "demo_chroma_db")
DEFAULT_CHUNKS_DIR = ROOT / ("data" if (ROOT / "data" / "chunks" / "all_chunks.jsonl").exists() else "demo_data") / "chunks"
COLLECTION = "krishinyay_v1"

LEXICAL_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "from", "how", "i",
    "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "which",
    "who", "with", "ka", "ke", "ki", "ko", "kya", "hai", "hain", "mein", "par",
    "se", "ho", "hota", "hoti", "liye", "batao", "karna", "karein", "karu",
}


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot safely honor the requested query policy."""

    def __init__(self, message: str, filters: Optional[dict] = None):
        super().__init__(message)
        self.filters = filters or {}


class VectorStore:
    def __init__(self):
        self.configured_chroma_dir = self._configured_path("CHROMA_PATH", DEFAULT_CHROMA_DIR)
        self.chunks_dir = self._configured_path("CHUNKS_DIR", DEFAULT_CHUNKS_DIR)
        self.chunks_file = self.chunks_dir / "all_chunks.jsonl"
        self.index_manifest = self._index_meta()
        self.chroma_dir = self._runtime_chroma_dir(self.configured_chroma_dir)
        self.client     = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_collection(COLLECTION)
        self.embedding_backend = "unknown"
        self.index_dim = self._collection_dim()
        self.chunk_records = self._load_chunk_records()
        self.index_validated = self._validate_index_consistency()
        self.embed_fn   = self._load_embedder()
        count = self.collection.count()
        log.info(f"VectorStore ready — {count} chunks indexed")
        if self.chunk_records:
            log.info(f"Hybrid lexical index ready — {len(self.chunk_records)} chunks loaded")

    @staticmethod
    def _configured_path(env_name: str, default: Path) -> Path:
        value = os.environ.get(env_name, "").strip()
        if not value:
            return default
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        return path

    @staticmethod
    def _path_label(path: Path) -> str:
        return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)

    @staticmethod
    def _env_flag(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}

    def _runtime_chroma_dir(self, source_dir: Path) -> Path:
        """Copy packaged public demo Chroma files to writable temp storage.

        Chroma opens SQLite/HNSW files with write expectations even for normal
        queries. Keeping the checked-in demo index read-only-safe avoids dirtying
        repository files locally and works on hosts where the app bundle is not
        writable.
        """
        if not self._chroma_collection_exists(source_dir):
            raise RuntimeError(
                f"Chroma source at {source_dir} does not contain collection {COLLECTION}. "
                "Rebuild or redeploy the packaged demo_chroma_db index."
            )

        force_runtime_copy = (
            self._env_flag("DEMO_PUBLIC")
            or self._env_flag("CHROMA_RUNTIME_COPY")
            or bool(os.environ.get("CHROMA_RUNTIME_PATH", "").strip())
        )
        if not force_runtime_copy:
            return source_dir

        runtime_value = os.environ.get("CHROMA_RUNTIME_PATH", "").strip()
        runtime_dir = (
            Path(runtime_value).expanduser()
            if runtime_value
            else Path(tempfile.gettempdir()) / "krishinyay_demo_chroma_db"
        )
        if not runtime_dir.is_absolute():
            runtime_dir = ROOT / runtime_dir

        if runtime_dir.resolve() == source_dir.resolve():
            return source_dir

        source_signature = self._directory_signature(source_dir)
        marker_path = runtime_dir / ".krishinyay_source_index.json"
        marker_signature = ""
        if marker_path.exists():
            try:
                marker_signature = str(
                    json.loads(marker_path.read_text(encoding="utf-8")).get("source_signature", "")
                )
            except Exception:
                marker_signature = ""

        runtime_is_stale = runtime_dir.exists() and marker_signature != source_signature
        if runtime_is_stale and not marker_path.exists() and self._chroma_collection_exists(runtime_dir):
            runtime_is_stale = self._directory_signature(runtime_dir) != source_signature
            if not runtime_is_stale:
                marker_path.write_text(
                    json.dumps(
                        {
                            "source": str(source_dir),
                            "source_signature": source_signature,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        if runtime_is_stale and runtime_value and not marker_path.exists():
            raise RuntimeError(
                f"Configured CHROMA_RUNTIME_PATH {runtime_dir} does not match the source index. "
                "Choose an empty disposable runtime path instead of overwriting this directory."
            )
        if runtime_dir.exists() and (
            not self._chroma_collection_exists(runtime_dir) or runtime_is_stale
        ):
            log.warning(
                "Runtime Chroma path %s is missing or stale; refreshing %s from %s",
                runtime_dir,
                COLLECTION,
                source_dir,
            )
            shutil.rmtree(runtime_dir)

        if not runtime_dir.exists():
            log.info("Copying public demo Chroma index from %s to %s", source_dir, runtime_dir)
            shutil.copytree(source_dir, runtime_dir)
            marker_path.write_text(
                json.dumps(
                    {
                        "source": str(source_dir),
                        "source_signature": source_signature,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return runtime_dir

    @staticmethod
    def _directory_signature(path: Path) -> str:
        """Return a cheap source-index signature used to invalidate temp copies."""
        digest = hashlib.sha256()
        for item in sorted(p for p in path.rglob("*") if p.is_file()):
            if item.name == ".krishinyay_source_index.json":
                continue
            stat = item.stat()
            digest.update(str(item.relative_to(path)).encode("utf-8"))
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
        return digest.hexdigest()

    @staticmethod
    def _chroma_collection_exists(chroma_dir: Path) -> bool:
        sqlite_path = chroma_dir / "chroma.sqlite3"
        if not sqlite_path.exists():
            return False

        try:
            conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
            try:
                row = conn.execute(
                    "select 1 from collections where name = ? limit 1",
                    (COLLECTION,),
                ).fetchone()
            finally:
                conn.close()
            return row is not None
        except sqlite3.Error:
            return False

    def _collection_dim(self) -> Optional[int]:
        """Return stored embedding dimension for non-empty Chroma collections."""
        try:
            sample = self.collection.peek(1)
            embeddings = sample.get("embeddings")
            if embeddings is not None and len(embeddings):
                return len(embeddings[0])
        except Exception:
            pass
        return None

    def _index_meta(self) -> dict:
        meta_path = self.chunks_dir / "embed_meta.json"
        if not meta_path.exists():
            return {}
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _load_chunk_records(self) -> list[dict]:
        """Load flat chunk metadata for lightweight lexical reranking."""
        if not self.chunks_file.exists():
            log.warning("No chunk JSONL found — using vector-only retrieval")
            return []

        records = []
        for line in self.chunks_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(item.get("text", ""))
            searchable = " ".join(
                str(item.get(key, ""))
                for key in [
                    "text", "display", "source", "category", "state", "language", "section"
                ]
            )
            records.append({
                "id": item.get("id", ""),
                "doc_id": item.get("doc_id", ""),
                "text": text,
                "source": item.get("source", ""),
                "display": item.get("display", ""),
                "url": item.get("url", ""),
                "category": item.get("category", ""),
                "state": item.get("state", ""),
                "priority": item.get("priority", ""),
                "language": item.get("language", ""),
                "page": item.get("page", ""),
                "section": item.get("section", ""),
                "content_hash": item.get("content_hash", ""),
                "build_id": item.get("build_id", ""),
                "tokens": self._tokenize(searchable),
            })
        return records

    def _validate_index_consistency(self) -> bool:
        """Fail closed when the vector and lexical views describe different indexes."""
        if not self.chunks_file.exists():
            if int(self.index_manifest.get("manifest_version", 1) or 1) >= 2:
                raise RuntimeError(
                    f"Index manifest requires lexical chunks, but {self.chunks_file} is missing"
                )
            return False

        lexical_ids = [str(record.get("id", "")) for record in self.chunk_records]
        if not lexical_ids or any(not chunk_id for chunk_id in lexical_ids):
            raise RuntimeError(
                f"Lexical index {self.chunks_file} is empty or contains a missing chunk ID. "
                "Re-run chunk_and_embed.py --force."
            )
        if len(lexical_ids) != len(set(lexical_ids)):
            raise RuntimeError(
                f"Lexical index {self.chunks_file} contains duplicate chunk IDs. "
                "Re-run chunk_and_embed.py --force."
            )

        try:
            raw = self.collection.get(include=["metadatas"])
        except Exception as exc:
            raise RuntimeError("Could not validate Chroma/lexical index consistency") from exc

        chroma_ids = [str(chunk_id) for chunk_id in (raw.get("ids") or [])]
        lexical_set = set(lexical_ids)
        chroma_set = set(chroma_ids)
        if lexical_set != chroma_set:
            only_lexical = sorted(lexical_set - chroma_set)[:5]
            only_chroma = sorted(chroma_set - lexical_set)[:5]
            raise RuntimeError(
                "Chroma and lexical chunk IDs differ "
                f"(lexical_only={only_lexical}, chroma_only={only_chroma}). "
                "Rebuild the index so both retrieval paths use the same corpus."
            )

        manifest_version = int(self.index_manifest.get("manifest_version", 1) or 1)
        if manifest_version < 2:
            log.warning("Legacy index manifest detected; rebuild to add content/build verification")
            return True

        expected_count = int(self.index_manifest.get("total_chunks", -1))
        if expected_count != len(chroma_ids):
            raise RuntimeError(
                f"Index manifest declares {expected_count} chunks, but Chroma has {len(chroma_ids)}. "
                "Re-run chunk_and_embed.py --force."
            )

        if self.index_manifest.get("collection") != COLLECTION:
            raise RuntimeError("Index manifest collection does not match the serving collection")
        corpus_checksum = str(self.index_manifest.get("corpus_checksum", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", corpus_checksum):
            raise RuntimeError("Index manifest is missing a valid corpus_checksum")
        if not self.index_manifest.get("embedding_model"):
            raise RuntimeError("Index manifest is missing embedding_model")
        manifest_dim = int(
            self.index_manifest.get(
                "embedding_dimension",
                self.index_manifest.get("embedding_dim", -1),
            )
        )
        if self.index_dim and manifest_dim != self.index_dim:
            raise RuntimeError(
                f"Index manifest dimension is {manifest_dim}, but Chroma stores {self.index_dim}"
            )

        expected_lexical_checksum = str(self.index_manifest.get("lexical_checksum", ""))
        if not expected_lexical_checksum:
            raise RuntimeError("Index manifest is missing lexical_checksum")
        actual_lexical_checksum = hashlib.sha256(self.chunks_file.read_bytes()).hexdigest()
        if actual_lexical_checksum != expected_lexical_checksum:
            raise RuntimeError(
                "Lexical chunk checksum does not match the index manifest. "
                "Re-run chunk_and_embed.py --force."
            )

        expected_build_id = str(self.index_manifest.get("build_id", ""))
        if not expected_build_id:
            raise RuntimeError("Index manifest is missing build_id")
        lexical_build_ids = {record.get("build_id", "") for record in self.chunk_records}
        chroma_build_ids = {
            str((meta or {}).get("build_id", ""))
            for meta in (raw.get("metadatas") or [])
        }
        if lexical_build_ids != {expected_build_id} or chroma_build_ids != {expected_build_id}:
            raise RuntimeError(
                "Index build IDs differ across the manifest, Chroma, and lexical chunks. "
                "Re-run chunk_and_embed.py --force."
            )
        if any(not record.get("content_hash") for record in self.chunk_records):
            raise RuntimeError("Lexical chunks are missing content hashes required by manifest v2")
        if any(not (meta or {}).get("content_hash") for meta in (raw.get("metadatas") or [])):
            raise RuntimeError("Chroma chunks are missing content hashes required by manifest v2")
        return True

    def _load_embedder(self):
        """Load an embedder compatible with the stored Chroma index."""
        meta = self.index_manifest
        saved_backend = str(meta.get("embedding_backend", "")).upper()
        saved_dim = meta.get("embedding_dim")

        if saved_backend == "TF-IDF" or saved_dim == 1024 or self.index_dim == 1024:
            return self._load_tfidf_embedder()

        try:
            from sentence_transformers import SentenceTransformer
            local_files_only = self._env_flag("HF_HUB_OFFLINE") or self._env_flag("TRANSFORMERS_OFFLINE")
            model = SentenceTransformer(
                str(ROOT / "models" / "minilm") if (ROOT / "models" / "minilm").exists() else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                local_files_only=local_files_only,
            )
            model_dim = model.get_sentence_embedding_dimension()
            if self.index_dim and model_dim != self.index_dim:
                raise RuntimeError(
                    f"Stored index dim is {self.index_dim}, but MiniLM dim is {model_dim}. "
                    "Re-run chunk_and_embed.py --force to rebuild the index."
                )
            def embed(text: str) -> list[float]:
                return model.encode([text], normalize_embeddings=True)[0].tolist()
            self.embedding_backend = "MiniLM"
            log.info("Using multilingual SentenceTransformer for queries")
            return embed
        except Exception as exc:
            if self.index_dim and self.index_dim != 1024:
                raise RuntimeError(
                    "MiniLM index is present, but MiniLM could not be loaded for querying. "
                    "Install/cache sentence-transformers model or rebuild the index with TF-IDF."
                ) from exc
            return self._load_tfidf_embedder()

    def _load_tfidf_embedder(self):
        """Load the saved TF-IDF vectorizer used at indexing time."""
        vec_path = self.chroma_dir / "tfidf_vectorizer.pkl"
        if not vec_path.exists():
            raise RuntimeError(
                "No compatible embedding backend available. "
                "Run chunk_and_embed.py first."
            )
        import numpy as np
        with open(vec_path, "rb") as f:
            vec = pickle.load(f)
        vectorizer_dim = len(vec.get_feature_names_out())
        if self.index_dim and self.index_dim != vectorizer_dim:
            raise RuntimeError(
                f"Stored index dim is {self.index_dim}, but TF-IDF query dim is {vectorizer_dim}. "
                "Rebuild the index and saved vectorizer together."
            )

        def embed(text: str) -> list[float]:
            mat  = vec.transform([text]).toarray().astype(float)
            norm = float(np.linalg.norm(mat))
            if norm > 0:
                mat = mat / norm
            return mat[0].tolist()

        self.embedding_backend = "TF-IDF"
        log.info("Using TF-IDF query embeddings to match the stored index")
        return embed

    def query(
        self,
        question: str,
        n: int = 4,
        category: Optional[str] = None,
        state: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> list[dict]:
        """
        Query the vector store. Returns result dicts with source metadata and
        hybrid retrieval scores. Vector search remains primary, with lexical
        scoring used as a lightweight reranker for short farmer questions.
        """
        vector_n = max(n * 5, 20)
        vector_results = self._vector_query(
            question,
            n=vector_n,
            category=category,
            state=state,
            priority=priority,
        )
        if not self.chunk_records:
            return vector_results[:n]

        lexical_results = self._lexical_query(
            question,
            n=vector_n,
            category=category,
            state=state,
            priority=priority,
        )
        return self._fuse_results(question, vector_results, lexical_results, n)

    def vector_query(
        self,
        question: str,
        n: int = 4,
        category: Optional[str] = None,
        state: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> list[dict]:
        return self._vector_query(
            question,
            n=n,
            category=category,
            state=state,
            priority=priority,
        )

    def _vector_query(
        self,
        question: str,
        n: int,
        category: Optional[str],
        state: Optional[str],
        priority: Optional[str],
    ) -> list[dict]:
        embedding = self.embed_fn(question)
        where     = self._build_filter(category, state, priority)

        kwargs = dict(
            query_embeddings=[embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        try:
            raw = self.collection.query(**kwargs)
        except Exception as exc:
            filter_description = where or {}
            log.error(
                "Chroma query failed; refusing to relax requested filters %s: %s",
                filter_description,
                exc,
            )
            raise RetrievalError(
                "Vector retrieval failed while enforcing the requested filters",
                filters=filter_description,
            ) from exc

        results = []
        ids       = raw.get("ids", [[]])[0]
        docs      = raw["documents"][0]
        metas     = raw["metadatas"][0]
        distances = raw["distances"][0]

        for doc_id, doc, meta, dist in zip(ids, docs, metas, distances):
            similarity = round(1 - (dist / 2), 4)
            results.append({
                "id":         doc_id,
                "doc_id":     meta.get("doc_id", ""),
                "text":       doc,
                "source":     meta.get("source", ""),
                "display":    meta.get("display", ""),
                "url":        meta.get("url", ""),
                "category":   meta.get("category", ""),
                "state":      meta.get("state", ""),
                "priority":   meta.get("priority", ""),
                "language":   meta.get("language", ""),
                "page":       meta.get("page", ""),
                "section":    meta.get("section", ""),
                "content_hash": meta.get("content_hash", ""),
                "build_id":   meta.get("build_id", ""),
                "similarity": similarity,
                "vector_score": similarity,
                "lexical_score": 0.0,
                "hybrid_score": similarity,
                "retrieval_method": "vector",
            })

        return results

    def _lexical_query(
        self,
        question: str,
        n: int,
        category: Optional[str],
        state: Optional[str],
        priority: Optional[str],
    ) -> list[dict]:
        query_tokens = self._tokenize(question)
        if not query_tokens:
            return []

        query_counts = Counter(query_tokens)
        scored = []
        for record in self.chunk_records:
            if not self._record_matches_filter(record, category, state, priority):
                continue
            score = self._lexical_score(query_counts, record["tokens"])
            if score <= 0:
                continue
            scored.append((score, record))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, record in scored[:n]:
            results.append({
                "id": record["id"],
                "doc_id": record.get("doc_id", ""),
                "text": record["text"],
                "source": record["source"],
                "display": record["display"],
                "url": record["url"],
                "category": record["category"],
                "state": record["state"],
                "priority": record["priority"],
                "language": record["language"],
                "page": record["page"],
                "section": record["section"],
                "content_hash": record["content_hash"],
                "build_id": record["build_id"],
                "similarity": 0.0,
                "vector_score": 0.0,
                "lexical_score": score,
                "hybrid_score": score,
                "retrieval_method": "lexical",
            })
        return results

    def _fuse_results(self, question: str, vector_results: list[dict], lexical_results: list[dict], n: int) -> list[dict]:
        merged = {}

        for rank, result in enumerate(vector_results, 1):
            key = self._result_key(result)
            item = dict(result)
            item["vector_rank_score"] = 1 / math.sqrt(rank)
            item["lexical_rank_score"] = 0.0
            merged[key] = item

        max_lexical = max((result.get("lexical_score", 0.0) for result in lexical_results), default=0.0)
        for rank, result in enumerate(lexical_results, 1):
            key = self._result_key(result)
            item = merged.get(key, dict(result))
            normalized_lexical = result["lexical_score"] / max_lexical if max_lexical else 0.0
            item["lexical_score"] = round(normalized_lexical, 4)
            item["lexical_rank_score"] = 1 / math.sqrt(rank)
            item["retrieval_method"] = "hybrid" if item.get("vector_score", 0.0) else "lexical"
            merged[key] = item

        for item in merged.values():
            vector_component = item.get("vector_rank_score", 0.0)
            lexical_component = item.get("lexical_rank_score", 0.0)
            score_component = item.get("vector_score", 0.0)
            lexical_score = item.get("lexical_score", 0.0)
            source_signal = self._source_signal(question, item)
            lexical_weight = 0.32 if source_signal > 0 and lexical_component else 0.22
            if source_signal < 0 and lexical_component:
                lexical_weight = 0.14
            item["hybrid_score"] = round(
                (0.52 * vector_component)
                + (lexical_weight * lexical_component)
                + (0.08 * score_component)
                + (0.06 * lexical_score)
                + source_signal,
                4,
            )
            item["source_signal"] = round(source_signal, 4)
            item["similarity"] = item.get("vector_score", item.get("similarity", 0.0))
            item.pop("vector_rank_score", None)
            item.pop("lexical_rank_score", None)

        return sorted(
            merged.values(),
            key=lambda item: (item["hybrid_score"], item.get("vector_score", 0.0)),
            reverse=True,
        )[:n]

    def _source_signal(self, question: str, result: dict) -> float:
        """Conservative source/category guardrails for known farmer eval intents."""
        query = str(question).lower()
        blob = self._metadata_blob(result)
        category = str(result.get("category", "")).lower()
        state = self._normalise_state(result.get("state", ""))
        signal = 0.0

        query_state = self._query_state(query)
        if query_state:
            if state == query_state:
                signal += 0.55
            elif state and state not in {"central", "india"}:
                signal -= 0.18
            elif any(marker in blob for marker in ["pm-kisan", "pmkisan", "pradhan mantri kisan"]):
                signal -= 0.28

        pmkisan_intent = any(marker in query for marker in ["pm-kisan", "pm kisan", "pmkisan"])
        if pmkisan_intent and not query_state:
            if category == "income_support" or any(marker in blob for marker in ["pm-kisan", "pmkisan", "pm kisan", "kisan samman nidhi"]):
                signal += 0.42
            if category == "aggregator":
                signal -= 0.10
            if state and state not in {"central", "india"}:
                signal -= 0.18

        pmfby_intent = any(marker in query for marker in ["pmfby", "fasal bima", "crop insurance"])
        if pmfby_intent:
            if category in {"insurance", "crop_insurance"} or any(marker in blob for marker in ["pmfby", "fasal bima", "crop insurance"]):
                signal += 0.44
            if category == "aggregator":
                signal -= 0.18
            if state and state not in {"central", "india"}:
                signal -= 0.16

        if self._has_legal_intent(query):
            if category in {"legal_rights", "legal"} or any(marker in blob for marker in ["land acquisition", "larr", "forest rights", "fra"]):
                signal += 0.48
            elif any(marker in blob for marker in ["pm-kisan", "pmkisan", "pmfby", "fasal bima"]):
                signal -= 0.22

        if self._has_soil_intent(query):
            if category == "soil" or "soil health" in blob:
                signal += 0.55
            elif state and state not in {"central", "india"}:
                signal -= 0.12

        if self._has_irrigation_intent(query):
            if any(marker in blob for marker in ["pmksy", "micro irrigation", "drip", "per drop", "sinchayee"]):
                signal += 0.42
            elif state and state not in {"central", "india"}:
                signal -= 0.12

        if self._has_infrastructure_intent(query):
            if category == "infrastructure" or any(marker in blob for marker in ["agriculture infrastructure", "agri_infra", "post harvest", "farm pond"]):
                signal += 0.50
            elif state and state not in {"central", "india"}:
                signal -= 0.10

        if self._has_labour_intent(query):
            if category == "labour_rights" or any(marker in blob for marker in ["mnrega", "mgnrega", "labour rights"]):
                signal += 0.48
            elif state and state not in {"central", "india"}:
                signal -= 0.10

        if self._has_pest_advisory_intent(query) and not pmfby_intent:
            if category == "aggregator" and any(marker in blob for marker in ["pest", "pesticide", "insecticide", "pmksk", "advisory"]):
                signal += 0.36
            if category in {"insurance", "crop_insurance"}:
                signal -= 0.24

        return max(min(signal, 0.65), -0.35)

    @staticmethod
    def _metadata_blob(result: dict) -> str:
        return " ".join(
            str(result.get(key, ""))
            for key in ["display", "source", "url", "category", "state", "text"]
        ).lower()

    @staticmethod
    def _query_state(query: str) -> Optional[str]:
        state_patterns = [
            ("andhra_pradesh", r"\bandhra(?:\s+pradesh)?\b|\bap\b"),
            ("bihar", r"\bbihar\b"),
            ("gujarat", r"\bgujarat\b"),
            ("karnataka", r"\bkarnataka\b"),
            ("madhya_pradesh", r"\bmadhya\s+pradesh\b|\bmp\b"),
            ("maharashtra", r"\bmaharashtra\b|\bnamo\s+shetkari\b|\bshetkari\b"),
            ("punjab", r"\bpunjab\b"),
            ("rajasthan", r"\brajasthan\b|\brajkisan\b"),
            ("tamil_nadu", r"\btamil\s+nadu\b"),
            ("telangana", r"\btelangana\b|\brythu\s+bandhu\b"),
            ("uttar_pradesh", r"\buttar\s+pradesh\b|\bup\b"),
            ("west_bengal", r"\bwest\s+bengal\b|\bkrishak\s+bandhu\b"),
        ]
        for state, pattern in state_patterns:
            if re.search(pattern, query, flags=re.I):
                return state
        return None

    @staticmethod
    def _normalise_state(value: str) -> str:
        normalized = re.sub(r"[\s-]+", "_", str(value or "").strip().lower())
        aliases = {
            "mp": "madhya_pradesh",
            "madhya_pradesh": "madhya_pradesh",
            "west_bengal": "west_bengal",
            "andhra_pradesh": "andhra_pradesh",
            "tamil_nadu": "tamil_nadu",
            "uttar_pradesh": "uttar_pradesh",
        }
        return aliases.get(normalized, normalized)

    @staticmethod
    def _has_legal_intent(query: str) -> bool:
        return bool(re.search(r"\b(land acquisition|zameen|jameen|bhoomi|forest rights|fra|gram sabha|compensation|muavza|rehabilitation|consent|title|adhikar|khareed)", query, flags=re.I))

    @staticmethod
    def _has_soil_intent(query: str) -> bool:
        return bool(re.search(r"\b(soil health|soil test|mitti|nutrient|fertilizer)", query, flags=re.I))

    @staticmethod
    def _has_irrigation_intent(query: str) -> bool:
        return bool(re.search(r"\b(pmksy|drip|micro[\s-]?irrigation|per drop|pani bachane|water-use|water saving|sinchayee)", query, flags=re.I))

    @staticmethod
    def _has_infrastructure_intent(query: str) -> bool:
        return bool(re.search(r"\b(agriculture infrastructure|infrastructure fund|farm pond|storage infrastructure|post harvest)", query, flags=re.I))

    @staticmethod
    def _has_labour_intent(query: str) -> bool:
        return bool(re.search(r"\b(mnrega|mgnrega|farm labour|labour rights|employment rights)", query, flags=re.I))

    @staticmethod
    def _has_pest_advisory_intent(query: str) -> bool:
        return bool(re.search(r"\b(pest|pesticide|insecticide|field photo|diagnosis|crop advisory)", query, flags=re.I))

    def _build_filter(self, category, state, priority) -> Optional[dict]:
        filters = []
        if category:
            filters.append({"category": {"$eq": category}})
        if state:
            filters.append({"state": {"$eq": state}})
        if priority:
            filters.append({"priority": {"$eq": priority}})
        if not filters:
            return None
        if len(filters) == 1:
            return filters[0]
        return {"$and": filters}

    def _record_matches_filter(self, record: dict, category, state, priority) -> bool:
        if category and record.get("category") != category:
            return False
        if state and record.get("state") != state:
            return False
        if priority and record.get("priority") != priority:
            return False
        return True

    @staticmethod
    def _result_key(result: dict) -> str:
        return result.get("id") or f"{result.get('source', '')}:{result.get('text', '')[:80]}"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = re.findall(r"[\w]+", str(text).lower(), flags=re.UNICODE)
        return [token for token in tokens if len(token) > 1 and token not in LEXICAL_STOPWORDS]

    @staticmethod
    def _lexical_score(query_counts: Counter, doc_tokens: list[str]) -> float:
        doc_counts = Counter(doc_tokens)
        if not doc_counts:
            return 0.0
        score = 0.0
        doc_len = sum(doc_counts.values())
        length_norm = 1.0 + (doc_len / 700.0)
        for term, query_tf in query_counts.items():
            term_tf = doc_counts.get(term, 0)
            if not term_tf:
                continue
            score += query_tf * (1.0 + math.log1p(term_tf))
        return score / length_norm

    def stats(self) -> dict:
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection": COLLECTION,
            "embedding_backend": self.embedding_backend,
            "embedding_dim": self.index_dim,
            "build_id": self.index_manifest.get("build_id", ""),
            "corpus_checksum": self.index_manifest.get("corpus_checksum", ""),
            "index_validated": self.index_validated,
            "retrieval_mode": "hybrid_vector_lexical" if self.chunk_records else "vector_only",
            "lexical_chunks": len(self.chunk_records),
            "chroma_path": self._path_label(self.configured_chroma_dir),
            "chroma_runtime_path": self._path_label(self.chroma_dir),
            "chunks_dir": self._path_label(self.chunks_dir),
        }
