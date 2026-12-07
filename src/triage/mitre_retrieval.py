"""Evidence-grounded MITRE ATT&CK technique retrieval."""

import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MITRE_FILE = PROJECT_ROOT / "mitre" / "enterprise-attack.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class MitreRetriever:
    """Retrieve relevant MITRE ATT&CK techniques from the local corpus."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.techniques, self.corpus_version = self._load_corpus()
        self.encoder = SentenceTransformer(model_name)

        documents = [
            technique["text"] for technique in self.techniques
        ]

        embeddings = self.encoder.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        self.technique_ids = {
            technique["id"]: technique
            for technique in self.techniques
        }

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

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def _keyword_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Rank techniques by query-token overlap."""

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = []

        for technique in self.techniques:
            document_tokens = self._tokenize(technique["text"])

            score = (
                len(query_tokens & document_tokens)
                / len(query_tokens)
            )

            scores.append(score)

        # A zero-overlap document is not lexical evidence. Keep its absence
        # explicit so an unrelated query does not return arbitrary IDs.
        ranked_indices = sorted(
            (index for index, score in enumerate(scores) if score > 0.0),
            key=lambda index: (-scores[index], index),
        )[:top_k]

        return [(int(index), float(scores[index])) for index in ranked_indices]

    def _semantic_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[int, float]]:
        """Retrieve techniques using Sentence-BERT and FAISS."""

        query_embedding = self.encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, len(self.techniques)),
        )

        return [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0])
            if index >= 0
        ]

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        alpha: float,
    ) -> list[tuple[int, float]]:
        """Fuse normalized semantic and lexical scores as in the synopsis."""

        keyword_results = self._keyword_search(query, len(self.techniques))
        semantic_results = self._semantic_search(query, len(self.techniques))
        keyword_scores = dict(keyword_results)
        semantic_scores = dict(semantic_results)

        fused_scores = {
            index: (
                alpha * max(0.0, min(1.0, (semantic_scores[index] + 1.0) / 2.0))
                + (1.0 - alpha) * keyword_scores.get(index, 0.0)
            )
            for index in range(len(self.techniques))
        }

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        return [(index, score) for index, score in ranked[:top_k]]

    def _rrf_search(
        self,
        query: str,
        top_k: int,
        rrf_constant: int = 60,
    ) -> list[tuple[int, float]]:
        """Combine keyword and semantic rankings with reciprocal-rank fusion."""

        keyword_results = self._keyword_search(query, top_k)
        semantic_results = self._semantic_search(query, top_k)

        fused_scores = {}

        for rank, (index, _) in enumerate(
            keyword_results, start=1
        ):
            fused_scores[index] = fused_scores.get(index, 0.0) + (
                1.0 / (rrf_constant + rank)
            )

        for rank, (index, _) in enumerate(
            semantic_results, start=1
        ):
            fused_scores[index] = fused_scores.get(index, 0.0) + (
                1.0 / (rrf_constant + rank)
            )

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        return [
            (index, score)
            for index, score in ranked[:top_k]
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        method: str = "semantic",
        alpha: float = 0.5,
    ) -> list[dict]:
        """
        Retrieve ATT&CK techniques relevant to a security query.

        Args:
            query: Incident logs or a description of observed behavior.
            top_k: Maximum number of techniques to return.
            method: 'keyword', 'semantic', 'hybrid', or 'rrf'.
            alpha: Semantic weight used by the synopsis's weighted hybrid.

        Returns:
            Technique dictionaries with IDs, descriptions, and scores.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("The MITRE retrieval query cannot be empty.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer.")

        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        if method not in {"keyword", "semantic", "hybrid", "rrf"}:
            raise ValueError(
                "method must be 'keyword', 'semantic', 'hybrid', or 'rrf'."
            )

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not np.isfinite(alpha)
            or not 0.0 <= alpha <= 1.0
        ):
            raise ValueError("alpha must be a finite value between 0 and 1.")

        top_k = min(top_k, len(self.techniques))

        if method == "keyword":
            results = self._keyword_search(query, top_k)
        elif method == "hybrid":
            results = self._hybrid_search(query, top_k, float(alpha))
        elif method == "rrf":
            results = self._rrf_search(query, top_k)
        else:
            results = self._semantic_search(query, top_k)

        retrieved = []
        seen_ids = set()

        for index, score in results:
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
                    "retrieval_method": method,
                    "corpus_version": self.corpus_version,
                    **({"alpha": float(alpha)} if method == "hybrid" else {}),
                }
            )
            if len(retrieved) >= top_k:
                break

        return retrieved

    def format_evidence(
        self,
        query: str,
        top_k: int = 5,
        method: str = "semantic",
        alpha: float = 0.5,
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
