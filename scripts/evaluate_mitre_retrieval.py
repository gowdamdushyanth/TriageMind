"""Evaluate reviewed queries against the pinned local Enterprise ATT&CK corpus.

The normal research path uses adjudicated labels, selects weighted-hybrid alpha
on development queries only, and evaluates the locked alpha on a held-out test
set. The legacy ten-query pilot is available only with ``--allow-unreviewed``
and is written under an exploratory scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
MITRE_FILE = ROOT / "mitre" / "enterprise-attack.json"
DEFAULT_RESULT_DIR = ROOT / "results" / "mitre_retrieval_study_v2"
DEFAULT_QUERY_FILE = ROOT / "data" / "grounding" / "retrieval_evaluation_template.csv"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_VALUES = (1, 3, 5, 10)
ALPHA_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_RESEARCH_QUERIES = 50


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_techniques() -> tuple[list[dict], str]:
    """Load active Enterprise techniques from the fixed local STIX bundle."""
    if not MITRE_FILE.is_file():
        raise FileNotFoundError(f"MITRE file not found: {MITRE_FILE}")
    with MITRE_FILE.open(encoding="utf-8") as stream:
        bundle = json.load(stream)

    version = "unknown"
    for obj in bundle.get("objects", []):
        if obj.get("type") == "x-mitre-collection" and obj.get("name") == "Enterprise ATT&CK":
            version = obj.get("x_mitre_version", "unknown")

    unique: dict[str, dict] = {}
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        if "enterprise-attack" not in obj.get("x_mitre_domains", []):
            continue
        external_ids = [
            ref.get("external_id")
            for ref in obj.get("external_references", [])
            if ref.get("source_name") == "mitre-attack"
            and str(ref.get("external_id", "")).startswith("T")
        ]
        if not external_ids:
            continue
        technique_id = external_ids[0]
        name = obj.get("name", "")
        description = obj.get("description", "")
        platforms = obj.get("x_mitre_platforms", [])
        text = (
            f"Technique: {name}. Description: {description}. "
            f"Platforms: {', '.join(platforms)}"
        )
        unique.setdefault(
            technique_id,
            {
                "id": technique_id,
                "name": name,
                "description": description,
                "platforms": platforms,
                "text": text,
            },
        )
    if not unique:
        raise ValueError("No active Enterprise ATT&CK techniques were found.")
    return list(unique.values()), version


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def keyword_search(query: str, techniques: list[dict]) -> list[tuple[int, float]]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return [(index, 0.0) for index in range(len(techniques))]
    scores = []
    for technique in techniques:
        overlap = query_tokens & tokenize(technique["text"])
        scores.append(len(overlap) / len(query_tokens))
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [(int(i), float(scores[i])) for i in order]


def fuse_rrf(
    keyword: list[tuple[int, float]],
    semantic: list[tuple[int, float]],
    top_n: int = 10,
    constant: int = 60,
) -> list[tuple[int, float]]:
    """Fuse the top-N lexical and semantic rankings using reciprocal ranks."""
    fused: dict[int, float] = {}
    for ranking in (keyword[:top_n], semantic[:top_n]):
        for rank, (index, _) in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (constant + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def fuse_weighted(
    keyword: list[tuple[int, float]],
    semantic: list[tuple[int, float]],
    alpha: float,
    top_n: int = 10,
) -> list[tuple[int, float]]:
    """Fuse lexical overlap and normalized semantic cosine scores."""
    lexical = dict(keyword)
    semantic_scores = dict(semantic)
    combined = {
        index: alpha * max(0.0, min(1.0, (semantic_scores[index] + 1.0) / 2.0))
        + (1.0 - alpha) * lexical.get(index, 0.0)
        for index in range(len(semantic))
    }
    order = sorted(combined, key=lambda index: (-combined[index], index))[:top_n]
    return [(index, combined[index]) for index in order]


def ranking_metrics(
    ranking: list[tuple[int, float]], relevant_ids: set[str], techniques: list[dict]
) -> dict[str, float]:
    ranked_ids = [techniques[index]["id"] for index, _ in ranking]
    first_rank = next(
        (rank for rank, technique_id in enumerate(ranked_ids, start=1)
         if technique_id in relevant_ids),
        None,
    )
    metrics = {"mrr": 1.0 / first_rank if first_rank else 0.0}
    for k in TOP_K_VALUES:
        found = len(set(ranked_ids[:k]) & relevant_ids)
        metrics[f"precision_at_{k}"] = found / k
        metrics[f"recall_at_{k}"] = found / len(relevant_ids)
        metrics[f"hit_at_{k}"] = float(found > 0)
    return metrics


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_queries(
    query_path: Path,
    known_ids: set[str],
    allow_unreviewed: bool,
    allow_small: bool,
) -> tuple[list[dict], dict]:
    frame = pd.read_csv(query_path, dtype=str, keep_default_na=False)
    query_column = "query_or_behavior" if "query_or_behavior" in frame else "query"
    if query_column not in frame:
        raise ValueError("Query CSV needs a query_or_behavior or query column.")
    id_column = "scenario_id" if "scenario_id" in frame else "query_id"
    if id_column not in frame:
        raise ValueError("Query CSV needs scenario_id or query_id.")

    rows: list[dict] = []
    excluded_insufficient = 0
    excluded_unreviewed = 0
    for record in frame.to_dict(orient="records"):
        query = str(record.get(query_column, "")).strip()
        status = str(record.get("annotation_status", "")).strip().lower()
        if _truthy(record.get("insufficient_context", "")):
            excluded_insufficient += 1
            continue
        if not query:
            continue
        if status not in {"reviewed", "adjudicated"} and not allow_unreviewed:
            excluded_unreviewed += 1
            continue

        id_text = (
            str(record.get("adjudicated_acceptable_ids", "")).strip()
            or str(record.get("expected_id", "")).strip()
        )
        relevant = sorted({part.strip() for part in id_text.split(";") if part.strip()})
        if not relevant:
            continue
        unknown = set(relevant) - known_ids
        if unknown:
            raise ValueError(
                f"Unknown ATT&CK IDs on {record.get(id_column)}: {sorted(unknown)}"
            )
        split = str(record.get("split", "")).strip().lower()
        split = {"dev": "development", "validation": "development"}.get(split, split)
        rows.append(
            {
                "scenario_id": str(record[id_column]).strip(),
                "category": str(record.get("category", "uncategorized")).strip()
                or "uncategorized",
                "family_id": str(record.get("scenario_family_id", "")).strip(),
                "query": query,
                "relevant_ids": relevant,
                "split": split or "unpartitioned",
                "annotation_status": status or "unreviewed",
            }
        )

    if not rows:
        raise ValueError("No query rows have both query text and acceptable IDs.")
    scenario_ids = [row["scenario_id"] for row in rows]
    if any(not scenario_id for scenario_id in scenario_ids):
        raise ValueError("Every eligible query must have a non-empty scenario ID.")
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Eligible query scenario IDs must be unique.")
    if allow_unreviewed:
        return rows, {
            "evaluation_mode": "exploratory_unreviewed_or_mixed",
            "excluded_insufficient_context": excluded_insufficient,
            "excluded_unreviewed": excluded_unreviewed,
        }

    if len(rows) < MIN_RESEARCH_QUERIES and not allow_small:
        raise ValueError(
            f"Research evaluation requires at least {MIN_RESEARCH_QUERIES} "
            f"labelled queries; found {len(rows)}. Use --allow-small-reviewed-set "
            "only for a clearly labelled pilot."
        )
    if any(row["annotation_status"] != "adjudicated" for row in rows if row["split"] == "test"):
        raise ValueError("Every test query must have adjudicated acceptable IDs.")
    development = [row for row in rows if row["split"] == "development"]
    test = [row for row in rows if row["split"] == "test"]
    if not development or not test:
        raise ValueError("Reviewed research queries need development and test splits.")
    family_splits: dict[str, set[str]] = {}
    for row in rows:
        if not row["family_id"]:
            raise ValueError(f"Missing scenario_family_id for {row['scenario_id']}.")
        family_splits.setdefault(row["family_id"], set()).add(row["split"])
    crossing = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Scenario families cross development/test: {crossing[:10]}")
    if any(row["split"] not in {"development", "test"} for row in rows):
        raise ValueError("Reviewed research rows must use only development or test splits.")
    return rows, {
        "evaluation_mode": "adjudicated_development_test",
        "excluded_insufficient_context": excluded_insufficient,
        "excluded_unreviewed": excluded_unreviewed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries-csv", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--allow-small-reviewed-set", action="store_true")
    args = parser.parse_args()

    query_path = args.queries_csv if args.queries_csv.is_absolute() else ROOT / args.queries_csv
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")

    started = time.perf_counter()
    techniques, corpus_version = load_techniques()
    rows, query_audit = load_queries(
        query_path, {item["id"] for item in techniques},
        args.allow_unreviewed, args.allow_small_reviewed_set,
    )
    query_frame = pd.read_csv(query_path, dtype=str, keep_default_na=False)
    declared_versions = {
        value for value in query_frame.get("corpus_version", pd.Series(dtype=str)).astype(str)
        if value.strip()
    }
    if declared_versions and declared_versions != {f"Enterprise-ATT&CK-{corpus_version}"}:
        raise ValueError(
            f"Query corpus version(s) {sorted(declared_versions)} do not match local "
            f"Enterprise-ATT&CK-{corpus_version}."
        )

    encoder = SentenceTransformer(MODEL_NAME)
    document_embeddings = encoder.encode(
        [item["text"] for item in techniques],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(document_embeddings.shape[1])
    index.add(document_embeddings)

    detailed: list[dict] = []
    development_rows = [row for row in rows if row["split"] == "development"]
    is_research = query_audit["evaluation_mode"] == "adjudicated_development_test"
    evaluation_rows = development_rows if is_research else rows

    for item in evaluation_rows:
        embedding = encoder.encode(
            [item["query"]], normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype("float32")
        scores, indices = index.search(embedding, len(techniques))
        semantic = [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
        keyword = keyword_search(item["query"], techniques)
        rankings: list[tuple[str, list[tuple[int, float]], float | None]] = [
            ("keyword", keyword, None),
            ("semantic", semantic, None),
            ("rrf", fuse_rrf(keyword, semantic), None),
        ]
        for alpha in ALPHA_VALUES:
            rankings.append((
                f"hybrid_alpha_{alpha:.2f}",
                fuse_weighted(keyword, semantic, alpha), alpha,
            ))
        for method, ranking, alpha in rankings:
            detailed.append(_detail_row(item, method, alpha, ranking, techniques))

    selected_alpha = None
    alpha_scores = {}
    if is_research:
        alpha_scores = {
            alpha: float(np.mean([
                row["mrr"] for row in detailed
                if row["split"] == "development" and row["method"] == f"hybrid_alpha_{alpha:.2f}"
            ]))
            for alpha in ALPHA_VALUES
        }
        selected_alpha = min(
            ALPHA_VALUES,
            key=lambda alpha: (-alpha_scores[alpha], abs(alpha - 0.5), alpha),
        )

        for item in (row for row in rows if row["split"] == "test"):
            embedding = encoder.encode(
                [item["query"]], normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            ).astype("float32")
            scores, indices = index.search(embedding, len(techniques))
            semantic = [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
            keyword = keyword_search(item["query"], techniques)
            rankings = [
                ("keyword", keyword, None),
                ("semantic", semantic, None),
                ("rrf", fuse_rrf(keyword, semantic), None),
                (
                    f"hybrid_selected_alpha_{selected_alpha:.2f}",
                    fuse_weighted(keyword, semantic, selected_alpha), selected_alpha,
                ),
            ]
            for method, ranking, alpha in rankings:
                detailed.append(_detail_row(item, method, alpha, ranking, techniques))

    details = pd.DataFrame(detailed)
    output_dir.mkdir(parents=True, exist_ok=True)
    details.to_csv(output_dir / "retrieval_query_results.csv", index=False)
    metric_columns = [
        "mrr",
        *[f"precision_at_{k}" for k in TOP_K_VALUES],
        *[f"recall_at_{k}" for k in TOP_K_VALUES],
        *[f"hit_at_{k}" for k in TOP_K_VALUES],
    ]
    summary = (
        details.groupby(["split", "method"], dropna=False)
        .agg(query_count=("scenario_id", "nunique"), **{
            column: (column, "mean") for column in metric_columns
        })
        .reset_index()
    )
    summary.to_csv(output_dir / "retrieval_summary.csv", index=False)
    category_summary = (
        details.groupby(["split", "category", "method"], dropna=False)
        .agg(query_count=("scenario_id", "nunique"), **{
            column: (column, "mean") for column in metric_columns
        })
        .reset_index()
    )
    category_summary.to_csv(output_dir / "retrieval_summary_by_category.csv", index=False)

    report = {
        **query_audit,
        "query_file": str(query_path),
        "query_file_sha256": sha256_file(query_path),
        "corpus_file": str(MITRE_FILE),
        "corpus_sha256": sha256_file(MITRE_FILE),
        "corpus_version": corpus_version,
        "active_enterprise_technique_count": len(techniques),
        "embedding_model": MODEL_NAME,
        "development_mrr_by_alpha": {f"{key:.2f}": value for key, value in alpha_scores.items()},
        "selected_alpha_by_development_mrr": selected_alpha,
        "primary_metric": "exact-ID MRR; any adjudicated acceptable ID counts as relevant",
        "metric_definitions": {
            "precision_at_k": "relevant retrieved IDs divided by k",
            "recall_at_k": "relevant retrieved IDs divided by number of adjudicated acceptable IDs",
            "hit_at_k": "1 if any acceptable ID appears in top-k, otherwise 0",
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "test_alpha_policy": "Only the alpha selected by development MRR is evaluated on test; no test alpha sweep is performed." if is_research else "No held-out test estimate; exploratory output only.",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved new retrieval artifacts under: {output_dir}")


def _detail_row(
    item: dict, method: str, alpha: float | None,
    ranking: list[tuple[int, float]], techniques: list[dict],
) -> dict:
    metrics = ranking_metrics(ranking[:10], set(item["relevant_ids"]), techniques)
    top_ids = [techniques[index]["id"] for index, _ in ranking[:10]]
    return {
        "scenario_id": item["scenario_id"],
        "scenario_family_id": item["family_id"],
        "category": item["category"],
        "query": item["query"],
        "relevant_ids": ";".join(item["relevant_ids"]),
        "split": item["split"],
        "annotation_status": item["annotation_status"],
        "method": method,
        "alpha": alpha,
        "top10_ids": ";".join(top_ids),
        **metrics,
    }


if __name__ == "__main__":
    main()
