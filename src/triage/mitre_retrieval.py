"""Evidence-grounded MITRE ATT&CK technique retrieval.

Ranking is delegated to :mod:`src.retrieval.ranking`, the same code used by the
procedure-retrieval benchmark (``scripts/evaluate_attack_procedure_retrieval_v1.py``).
Retrieval settings come from ``configs/retrieval_v1.json``. The previous
application-only score fusion is kept as ``legacy_score_hybrid`` solely so that
the before/after comparison remains reproducible.
"""

import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path

import faiss
import numpy as np

from src.retrieval import ranking
from src.retrieval.attack_examples import ExampleIndex, atomic_commands, build_queries, sigma_questions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MITRE_FILE = PROJECT_ROOT / "mitre" / "enterprise-attack.json"
DEFAULT_MITRE_FILE = MITRE_FILE  # the file whose SHA-256 the search settings record
RETRIEVAL_CONFIG_FILE = PROJECT_ROOT / "configs" / "retrieval_v1.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXAMPLE_CONFIG_FILE = PROJECT_ROOT / "configs" / "attack_example_search_v2.json"
EMBEDDING_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "attack_embeddings"

METHODS = {"keyword", "bm25", "semantic", "hybrid", "rrf", "examples", "legacy_score_hybrid"}


def load_retrieval_config(path: Path | None = None) -> dict:
    """Load the shared retrieval configuration."""
    config_path = Path(path) if path is not None else RETRIEVAL_CONFIG_FILE
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    ranking.validate_alpha(config["hybrid_alpha"])
    if config.get("default_method") not in METHODS:
        raise ValueError("Unsupported default retrieval method in configuration.")
    return config


def _embedding_cache_path(documents: list[str], model_name: str, revision: str | None) -> Path:
    """File for the encoded ATT&CK corpus. The name covers everything the vectors depend on."""
    digest = hashlib.sha256()
    versions = [importlib.metadata.version(name) for name in ("sentence-transformers", "transformers", "torch")]
    for part in (model_name, str(revision), *versions, *documents):
        digest.update(part.encode("utf-8") + b"\0")
    return EMBEDDING_CACHE_DIR / f"{digest.hexdigest()}.npy"


def _encode_corpus(encoder, documents: list[str], cache: Path | None) -> np.ndarray:
    """Encode the corpus, or reuse the vectors saved for exactly this corpus, model and software."""
    if cache is not None and cache.is_file():
        try:
            saved = np.load(cache, allow_pickle=False)
            if (saved.dtype == np.float32 and saved.ndim == 2 and len(saved) == len(documents)
                    and np.allclose(np.linalg.norm(saved, axis=1), 1.0, atol=1e-3)):
                return saved
        except (OSError, ValueError):
            pass  # damaged file: encode again and replace it
    embeddings = encoder.encode(
        documents,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=64,
    ).astype("float32")
    if cache is not None:
        temporary = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npy")
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(temporary, embeddings)
            os.replace(temporary, cache)
        except OSError:
            temporary.unlink(missing_ok=True)  # the cache only saves time
    return embeddings


def incident_query(title: str, logs: str) -> str:
    """Search text of a typed incident, written as in the test on detection rules."""
    return f"{title}\n{logs}"


def _verified(config: dict, name: str) -> Path | None:
    """An optional example file named in the search settings, if it is there and is exactly the tested version."""
    if f"{name}_file" not in config:
        return None
    path = PROJECT_ROOT / config[f"{name}_file"]
    return path if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == config[f"{name}_sha256"] else None


def check_corpus(config: dict) -> None:
    """Refuse an ATT&CK file that is not the recorded one (a changed or poisoned knowledge base). Added 22 Dec 2026."""
    expected = str(config.get("corpus_expected_sha256", "")).lower()
    if expected and MITRE_FILE == DEFAULT_MITRE_FILE and MITRE_FILE.is_file():
        actual = hashlib.sha256(MITRE_FILE.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"The ATT&CK file {MITRE_FILE.name} is not the recorded version (SHA-256 {actual[:12]}..., "
                             f"expected {expected[:12]}...). Restore it, or record the new file's SHA-256 in the search settings.")


class MitreRetriever:
    """Retrieve relevant MITRE ATT&CK techniques from the local corpus."""

    example_config_file = EXAMPLE_CONFIG_FILE

    def __init__(self, model_name: str | None = None, config: dict | None = None):
        self.config = config if config is not None else load_retrieval_config()
        check_corpus(self.config)
        self.techniques, self.corpus_version = self._load_corpus()
        model_name = model_name or self.config.get("embedding_model", MODEL_NAME)
        encoder_kwargs = {"device": self.config.get("model_device", "cpu")}
        if model_name == self.config.get("embedding_model"):
            encoder_kwargs["revision"] = self.config.get("embedding_model_revision")
            encoder_kwargs["local_files_only"] = bool(self.config.get("local_files_only", True))
        from sentence_transformers import SentenceTransformer  # slow to import; needed only here

        self.encoder = SentenceTransformer(model_name, **encoder_kwargs)
        self.embedding_model = model_name

        documents = [
            technique["text"] for technique in self.techniques
        ]

        # Only a pinned model revision identifies the weights well enough to reuse saved vectors.
        revision = encoder_kwargs.get("revision")
        self._revision = revision
        embeddings = self._encode_documents(documents)

        self.embeddings = embeddings
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self._prepare_lexical_index()

        self.technique_ids = {
            technique["id"]: technique
            for technique in self.techniques
        }

    def _encode_documents(self, documents: list[str]) -> np.ndarray:
        cache = _embedding_cache_path(documents, self.embedding_model, self._revision) if self._revision else None
        return _encode_corpus(self.encoder, documents, cache)

    @staticmethod
    def _load_corpus() -> tuple[list[dict], str]:
        """Load Enterprise techniques and their collection version."""

        if not MITRE_FILE.exists():
            raise FileNotFoundError(
                f"MITRE ATT&CK file not found: {MITRE_FILE}"
            )

        with MITRE_FILE.open(encoding="utf-8") as file:
            bundle = json.load(file)

        unique = {}
        corpus_version = "unknown"

        for obj in bundle.get("objects", []):
            if (
                obj.get("type") == "x-mitre-collection"
                and obj.get("name") == "Enterprise ATT&CK"
            ):
                corpus_version = obj.get("x_mitre_version", "unknown")

            if obj.get("type") != "attack-pattern":
                continue

            if obj.get("revoked") or obj.get("x_mitre_deprecated"):
                continue

            external_ids = [
                ref.get("external_id")
                for ref in obj.get("external_references", [])
                if ref.get("source_name") == "mitre-attack"
                and ref.get("external_id", "").startswith("T")
            ]

            if not external_ids:
                continue

            technique_id = external_ids[0]
            name = obj.get("name", "")
            description = obj.get("description", "")
            platforms = obj.get("x_mitre_platforms", [])
            tactics = sorted(
                {
                    phase.get("phase_name", "")
                    for phase in obj.get("kill_chain_phases", [])
                    if phase.get("kill_chain_name") == "mitre-attack"
                    and phase.get("phase_name")
                }
            )
            data_sources = sorted(set(obj.get("x_mitre_data_sources", [])))
            reference_url = next(
                (
                    ref.get("url", "")
                    for ref in obj.get("external_references", [])
                    if ref.get("source_name") == "mitre-attack"
                    and ref.get("external_id") == technique_id
                ),
                "",
            )

            text = (
                f"Technique: {name}. "
                f"Description: {description}. "
                f"Platforms: {', '.join(platforms)}"
            )

            unique.setdefault(
                technique_id,
                {
                    "id": technique_id,
                    "name": name,
                    "description": description,
                    "platforms": platforms,
                    "tactics": tactics,
                    "data_sources": data_sources,
                    "reference_url": reference_url,
                    "text": text,
                },
            )

        techniques = list(unique.values())

        if not techniques:
            raise ValueError(
                "No valid MITRE ATT&CK Enterprise techniques found."
            )

        return techniques, corpus_version

    # ------------------------------------------------------------------
    # Lexical and semantic component scores
    # ------------------------------------------------------------------
    def _prepare_lexical_index(self) -> None:
        docs = [technique["text"] for technique in self.techniques]
        config = getattr(self, "config", None) or {}
        self._bm25 = ranking.make_bm25(docs, float(config.get("bm25_k1", 1.5)), float(config.get("bm25_b", 0.75)))
        self._doc_token_sets = [set(ranking.tokenize(doc)) for doc in docs]
        self._doc_ids = [technique["id"] for technique in self.techniques]

    def _ensure_lexical_index(self) -> None:
        if getattr(self, "_doc_token_sets", None) is None or len(self._doc_token_sets) != len(self.techniques):
            self._prepare_lexical_index()

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def _keyword_scores(self, query: str) -> np.ndarray:
        self._ensure_lexical_index()
        return ranking.keyword_score(query, self._doc_token_sets)

    def _bm25_scores(self, query: str) -> np.ndarray:
        self._ensure_lexical_index()
        return self._bm25(query)

    def forget_last_query(self) -> None:
        self._last_semantic = None

    def _encode_query(self, query: str) -> np.ndarray:
        return self.encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")[0]

    def _semantic_scores(self, query: str) -> np.ndarray:
        """Cosine similarity with every technique. The last query's scores are kept (read-only), because the
        mapping-confidence step asks for the same query right after retrieval."""
        last = getattr(self, "_last_semantic", None)
        if last is not None and last[0] == query:
            return last[1]
        scores = self.embeddings @ self._encode_query(query)
        scores.flags.writeable = False
        self._last_semantic = (query, scores)
        return scores

    @staticmethod
    def _order_to_results(order: np.ndarray, scores: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        return [(int(index), float(scores[index])) for index in order[:top_k]]

    def _keyword_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Legacy baseline: fraction of query tokens present (zero-overlap documents excluded)."""
        scores = self._keyword_scores(query)
        ranks = ranking.ranks_from_scores(scores, positive_only=True)
        order = np.argsort(ranks, kind="stable")
        order = order[ranks[order] < len(scores)]
        return self._order_to_results(order, scores, top_k)

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self._bm25_scores(query)
        ranks = ranking.ranks_from_scores(scores, positive_only=True)
        order = np.argsort(ranks, kind="stable")
        order = order[ranks[order] < len(scores)]
        return self._order_to_results(order, scores, top_k)

    def _semantic_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self._semantic_scores(query)
        ranks = ranking.ranks_from_scores(scores)
        order = np.argsort(ranks, kind="stable")
        return self._order_to_results(order, scores, top_k)

    def _component_ranks(self, query: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        semantic = self._semantic_scores(query)
        lexical = self._bm25_scores(query)
        return (
            semantic,
            lexical,
            ranking.ranks_from_scores(semantic),
            ranking.ranks_from_scores(lexical, positive_only=True),
        )

    def _hybrid_search(self, query: str, top_k: int, alpha: float) -> list[tuple[int, float]]:
        """Benchmark-evaluated hybrid: rank-normalised semantic + BM25, weight alpha on semantic."""
        self._ensure_lexical_index()
        _, _, semantic_ranks, lexical_ranks = self._component_ranks(query)
        fused = ranking.hybrid_scores(semantic_ranks, lexical_ranks, alpha)
        order = ranking.hybrid_order(semantic_ranks, lexical_ranks, alpha, self._doc_ids)
        return self._order_to_results(order, fused, top_k)

    def _rrf_search(self, query: str, top_k: int, rrf_constant: int | None = None) -> list[tuple[int, float]]:
        """Reciprocal-rank fusion of the full semantic and BM25 rankings."""
        self._ensure_lexical_index()
        constant = int(rrf_constant if rrf_constant is not None else (getattr(self, "config", None) or {}).get("rrf_constant", 60))
        _, _, semantic_ranks, lexical_ranks = self._component_ranks(query)
        fused = ranking.rrf_scores(semantic_ranks, lexical_ranks, constant)
        order = ranking.rrf_order(semantic_ranks, lexical_ranks, constant, self._doc_ids)
        return self._order_to_results(order, fused, top_k)

    def prepare_examples(self) -> None:
        """Build the index of real attack examples. The first run encodes about 14,000 texts; later runs reuse the saved vectors."""
        if getattr(self, "_examples", None) is not None:
            return
        self._example_config = json.loads(Path(self.example_config_file).read_text(encoding="utf-8"))
        with MITRE_FILE.open(encoding="utf-8") as file:
            records, _ = build_queries(json.load(file)["objects"], self.techniques)
        self._ensure_lexical_index()
        position = {technique_id: i for i, technique_id in enumerate(self._doc_ids)}
        commands, rules = (_verified(self._example_config, name) for name in ("commands", "rules"))
        self.has_attack_commands, self.has_detection_rules = commands is not None, rules is not None
        batches = [[record["query"] for record in records]]
        if self.has_attack_commands:
            found = atomic_commands(commands, set(position))
            batches.append([text for _, text in found])
            records = records + [{"query": text, "target_id": technique, "source_name": "Atomic Red Team test"} for technique, text in found]
        if self.has_detection_rules:
            found = sigma_questions(rules, set(position))
            batches.append([rule["form"] for rule in found])
            records = records + [{"query": rule["form"], "target_ids": rule["techniques"], "source_name": f"Sigma rule by {rule['author']}"} for rule in found]
        self._example_records = records
        texts = [record["query"] for record in records]
        techniques = [[position[t] for t in record.get("target_ids") or [record["target_id"]]] for record in records]
        techniques += [[i] for i in range(len(self.techniques))]
        vectors = np.vstack([*map(self._encode_documents, batches), self.embeddings])  # descriptions count as one more example each
        self._examples = ExampleIndex(texts + [t["text"] for t in self.techniques], techniques, vectors, len(self.techniques),
                                      float(self.config.get("bm25_k1", 1.5)), float(self.config.get("bm25_b", 0.75)))

    def _example_search(self, query: str, top_k: int) -> list[tuple[int, float, dict | None]]:
        """Descriptions plus real examples. Each result carries the technique's most similar example, if it has one."""
        self.prepare_examples()
        weights = self._example_config
        embedding = self._encode_query(query)
        meaning, words = self.embeddings @ embedding, self._bm25_scores(query)
        semantic, lexical, nearest, similarity = self._examples.search(query, embedding)
        if weights.get("simple_sum"):
            scores = ranking.example_search_sum(meaning, words, semantic, lexical, weights["semantic_weight"], weights["example_weight"])
        else:
            order = ranking.hybrid_order(ranking.ranks_from_scores(meaning), ranking.ranks_from_scores(words, positive_only=True),
                                         weights["semantic_weight"], self._doc_ids)
            description_ranks = np.empty(len(order), dtype=np.uint16)
            description_ranks[order] = np.arange(len(order), dtype=np.uint16)
            scores = ranking.example_search_scores(description_ranks, semantic, lexical, weights["semantic_weight"], weights["example_weight"], self._doc_ids)
        best = np.lexsort((np.asarray(self._doc_ids), -scores))[:top_k]
        real = nearest < len(self._example_records)
        results = []
        for index in best:
            found = np.flatnonzero(np.isin(nearest, self._examples.examples_of(index)) & real)
            record = self._example_records[nearest[found[0]]] if len(found) else None
            results.append((int(index), float(scores[index]), record and {
                "text": record["query"], "source": record["source_name"], "similarity": round(float(similarity[found[0]]), 4)}))
        return results

    def _legacy_score_hybrid_search(self, query: str, top_k: int, alpha: float) -> list[tuple[int, float]]:
        """Pre-2026-12-11 application fusion, kept only for the comparison report.

        ``alpha*(cos+1)/2 + (1-alpha)*token_overlap``. It was never evaluated
        in the benchmark and is not used by the application or pipeline.
        """
        keyword_scores = dict(self._keyword_search(query, len(self.techniques)))
        semantic_scores = dict(self._semantic_search(query, len(self.techniques)))
        fused_scores = {
            index: (
                alpha * max(0.0, min(1.0, (semantic_scores[index] + 1.0) / 2.0))
                + (1.0 - alpha) * keyword_scores.get(index, 0.0)
            )
            for index in range(len(self.techniques))
        }
        ranked = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))
        return [(index, score) for index, score in ranked[:top_k]]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        method: str | None = None,
        alpha: float | None = None,
    ) -> list[dict]:
        """
        Retrieve ATT&CK techniques relevant to a security query.

        Args:
            query: Observed behaviour (log text or a flow evidence card).
            top_k: Maximum number of techniques to return.
            method: 'hybrid' (default, from config), 'examples' (descriptions plus
                real attack examples, for typed incidents), 'semantic', 'bm25', 'rrf',
                'keyword' (legacy baseline) or 'legacy_score_hybrid'.
            alpha: Semantic weight for the hybrid; defaults to the
                development-selected value in ``configs/retrieval_v1.json``.

        Returns:
            Technique dictionaries with IDs, descriptions, scores and the
            retrieval settings that produced them.
        """

        config = getattr(self, "config", None) or {}
        if method is None:
            method = config.get("default_method", "hybrid")
        if alpha is None:
            alpha = config.get("hybrid_alpha", 0.7)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("The MITRE retrieval query cannot be empty.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer.")

        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        if method not in METHODS:
            raise ValueError(
                "method must be one of: " + ", ".join(sorted(METHODS)) + "."
            )

        ranking.validate_alpha(alpha)

        top_k = min(top_k, len(self.techniques))
        # Search a little deeper so duplicate IDs cannot shorten the list.
        depth = min(len(self.techniques), top_k + 10)

        if method == "keyword":
            results = self._keyword_search(query, depth)
        elif method == "bm25":
            results = self._bm25_search(query, depth)
        elif method == "hybrid":
            results = self._hybrid_search(query, depth, float(alpha))
        elif method == "rrf":
            results = self._rrf_search(query, depth)
        elif method == "examples":
            found = self._example_search(query, depth)
            results, similar = [item[:2] for item in found], {item[0]: item[2] for item in found}
        elif method == "legacy_score_hybrid":
            results = self._legacy_score_hybrid_search(query, depth, float(alpha))
        else:
            results = self._semantic_search(query, depth)

        retrieved = []
        seen_ids = set()

        for rank, (index, score) in enumerate(results, start=1):
            technique = self.techniques[index]
            if technique["id"] in seen_ids:
                continue
            seen_ids.add(technique["id"])

            retrieved.append(
                {
                    "id": technique["id"],
                    "name": technique["name"],
                    "description": technique["description"],
                    "platforms": technique["platforms"],
                    "tactics": technique.get("tactics", []),
                    "data_sources": technique.get("data_sources", []),
                    "reference_url": technique.get("reference_url", ""),
                    "score": round(float(score), 6),
                    "rank": len(retrieved) + 1,
                    "retrieval_method": method,
                    "corpus_version": self.corpus_version,
                    **({"alpha": float(alpha)} if method in {"hybrid", "legacy_score_hybrid"} else {}),
                    **({"similar_example": similar[index]} if method == "examples" else {}),
                }
            )
            if len(retrieved) >= top_k:
                break

        return retrieved

    def format_evidence(
        self,
        query: str,
        top_k: int = 5,
        method: str | None = None,
        alpha: float | None = None,
    ) -> str:
        """Format retrieved techniques for use as LLM evidence."""

        results = self.retrieve(
            query=query,
            top_k=top_k,
            method=method,
            alpha=alpha,
        )

        if not results:
            return "No relevant MITRE ATT&CK techniques were retrieved."

        sections = []

        for item in results:
            sections.append(
                f"Technique ID: {item['id']}\n"
                f"Name: {item['name']}\n"
                f"Description: {item['description']}\n"
                f"Tactics: {', '.join(item['tactics']) or 'Not specified'}\n"
                f"Platforms: {', '.join(item['platforms']) or 'Not specified'}\n"
                f"Retrieval score: {item['score']}"
            )

        return "\n\n".join(sections)

    def verify_technique_id(self, technique_id: str) -> bool:
        """Check whether an ATT&CK ID exists in the loaded corpus."""

        return technique_id in self.technique_ids
