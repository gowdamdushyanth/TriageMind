"""Mapping-confidence features and estimator for synopsis section 22: C(x) = max_j P(T_j | x).

Two estimators exist, one per ranking method; each describes the top-1 of its own ranking:
- hybrid (models/attack_mapping_confidence_v1): fitted on MITRE procedure-text queries
  (``scripts/fit_mapping_confidence_v1.py``), features ``FEATURE_NAMES``;
- semantic (models/flow_mapping_confidence_v3, v2 for pipeline v4, v1 for v2 and v3): fitted on the human-rated network
  flows (``scripts/fit_flow_mapping_confidence_v2.py``), features ``SEMANTIC_FEATURE_NAMES``.
The same feature functions are used when fitting and at inference time, so the two cannot drift apart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.model_file import load_recorded_model
from src.retrieval import ranking

FEATURE_NAMES = ["cos_top1", "cos_margin", "agree_top1", "bm25_top1_rel"]
SEMANTIC_FEATURE_NAMES = ["cos_top1", "cos_margin"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = PROJECT_ROOT / "models" / "attack_mapping_confidence_v1"


def mapping_features(semantic: np.ndarray, bm25: np.ndarray, alpha: float, doc_ids: list[str]) -> tuple[list[float], int]:
    """Return (features, hybrid top-1 index) for one query."""
    sem_r = ranking.ranks_from_scores(semantic)
    bm_r = ranking.ranks_from_scores(bm25, positive_only=True)
    order = ranking.hybrid_order(sem_r, bm_r, alpha, doc_ids)
    top1, top2 = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
    sem_top = int(np.argmin(sem_r))
    bm_top = int(np.argmin(bm_r)) if bm_r.min() < len(bm_r) else -1
    max_bm = float(bm25.max())
    features = [
        float(semantic[top1]),
        float(semantic[top1] - semantic[top2]),
        float(sem_top == top1 and bm_top == top1),
        float(bm25[top1] / max_bm) if max_bm > 0 else 0.0,
    ]
    return features, top1


def semantic_mapping_features(semantic: np.ndarray) -> tuple[list[float], int]:
    """Return (features, semantic top-1 index) for one query, using the retriever's own tie order."""
    order = np.argsort(ranking.ranks_from_scores(semantic), kind="stable")
    top1 = int(order[0])
    top2 = int(order[1]) if len(order) > 1 else top1
    return [float(semantic[top1]), float(semantic[top1] - semantic[top2])], top1


def features_for(retriever: Any, query: str, method: str) -> tuple[list[float], str]:
    """Features describing the top-1 of ``method``'s ranking, and that technique's ID."""
    doc_ids = [tech["id"] for tech in retriever.techniques]
    semantic = retriever._semantic_scores(query)
    if method == "semantic":
        features, top1 = semantic_mapping_features(semantic)
    elif method == "hybrid":
        features, top1 = mapping_features(semantic, retriever._bm25_scores(query), retriever.config["hybrid_alpha"], doc_ids)
    else:
        raise ValueError(f"No mapping-confidence features are defined for {method!r} rankings.")
    return features, doc_ids[top1]


class MappingConfidenceEstimator:
    """Load the fitted calibrator and its development-selected threshold."""

    def __init__(self, directory: Path | None = None):
        directory = Path(directory) if directory is not None else DEFAULT_DIR
        self.metadata: dict[str, Any] = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.model = load_recorded_model(directory / "calibrator.joblib", self.metadata)
        self.tau_map = float(self.metadata["tau_map"])
        self.retrieval_method = self.metadata.get("retrieval_method", "hybrid")
        expected = {"hybrid": FEATURE_NAMES, "semantic": SEMANTIC_FEATURE_NAMES}.get(self.retrieval_method)
        if expected is None or self.metadata.get("feature_names") != expected:
            raise ValueError("Mapping-confidence feature contract mismatch")
        self.feature_names = list(expected)

    def confidence(self, features: list[float]) -> float:
        if len(features) != len(self.feature_names) or any(not math.isfinite(v) for v in features):
            raise ValueError("Invalid mapping-confidence features")
        return float(self.model.predict_proba(np.asarray([features], dtype=float))[0, 1])
