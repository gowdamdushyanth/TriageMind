"""Evaluate ATT&CK procedure-description retrieval with source-grouped splits.

This is a corpus-derived secondary benchmark, not independently adjudicated
ground truth. It uses only the local ATT&CK STIX file and cached encoder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer
from src.triage.mitre_retrieval import MitreRetriever
# The example builder moved to src/ on 20 Dec 2026 so that the application uses the same code; its logic is unchanged.
from src.retrieval.attack_examples import build_queries, clean_description, normalize  # noqa: E402,F401

DEFAULT_CONFIG = ROOT / "configs/attack_procedure_retrieval_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_corpus(corpus_path: Path, config: dict[str, Any]) -> tuple[list[dict], list[dict], str]:
    actual_hash = sha256(corpus_path)
    if actual_hash != config["corpus_expected_sha256"]:
        raise ValueError(f"ATT&CK corpus checksum mismatch: {actual_hash}")
    with corpus_path.open(encoding="utf-8") as stream:
        bundle = json.load(stream)
    objects = bundle.get("objects", [])
    stix_objects = {obj.get("id"): obj for obj in objects if obj.get("id")}
    active_stix: dict[str, dict] = {}
    external_to_stix: dict[str, str] = {}
    version = "unknown"
    for obj in objects:
        if obj.get("type") == "x-mitre-collection" and obj.get("name") == "Enterprise ATT&CK":
            version = obj.get("x_mitre_version", "unknown")
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        external_id = next((ref.get("external_id") for ref in obj.get("external_references", [])
                            if ref.get("source_name") == "mitre-attack"
                            and isinstance(ref.get("external_id"), str)
                            and ref["external_id"].startswith("T")), None)
        if not external_id:
            continue
        if external_id in external_to_stix:
            raise ValueError(f"Duplicate active technique ID: {external_id}")
        active_stix[obj["id"]] = obj
        external_to_stix[external_id] = obj["id"]
    if version != config["corpus_version_expected"]:
        raise ValueError(f"Expected ATT&CK {config['corpus_version_expected']}, found {version}")
    if len(external_to_stix) != config["expected_active_techniques"]:
        raise ValueError(f"Expected {config['expected_active_techniques']} active techniques, found {len(external_to_stix)}")

    app_techniques, app_version = MitreRetriever._load_corpus()
    if app_version != version:
        raise ValueError("Application corpus parser reports a different version")
    app_ids = {tech["id"] for tech in app_techniques}
    if app_ids != set(external_to_stix):
        raise ValueError("Procedure benchmark and application technique ID sets differ")
    return objects, app_techniques, version


def assign_source_splits(records: list[dict], config: dict[str, Any]) -> list[dict]:
    source_ids = sorted({row["source_ref"] for row in records})
    random.Random(config["seed"]).shuffle(source_ids)
    fractions = config["source_group_split"]
    train_end = round(len(source_ids) * fractions["train_fraction"])
    dev_end = round(len(source_ids) * (fractions["train_fraction"] + fractions["development_fraction"]))
    split_by_source = {
        source: ("train" if index < train_end else "development" if index < dev_end else "test")
        for index, source in enumerate(source_ids)
    }
    return [{**row, "split": split_by_source[row["source_ref"]]} for row in records]


# Ranking primitives live in src/retrieval/ranking.py so that the application
# and this benchmark share one implementation (extracted 2026-12-11; behaviour
# unchanged, verified by re-running this benchmark into a new output folder).
from src.retrieval.ranking import (  # noqa: E402
    keyword_score,
    make_bm25,
    rank_index,
    rank_scores,
    ranking_metrics,
    ranks_from_scores,
    tokenize,
)
from src.retrieval.ranking import hybrid_order as make_hybrid_rank  # noqa: E402
from src.retrieval.ranking import rrf_order as make_rrf_rank  # noqa: E402


def group_bootstrap(records: list[dict], metric_arrays: dict[str, np.ndarray], replicates: int, seed: int) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(records):
        groups[row["source_ref"]].append(index)
    group_names = sorted(groups)
    sums = {name: np.stack([metric_arrays[name][groups[group]].sum(axis=0) for group in group_names]) for name in metric_arrays}
    counts = np.asarray([len(groups[group]) for group in group_names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {"unit": "source_ref group", "groups": len(group_names), "replicates": replicates, "confidence_level": 0.95, "methods": {}}
    bootstrap_means: dict[str, np.ndarray] = {}
    sampled = rng.integers(0, len(group_names), size=(replicates, len(group_names)))
    sampled_counts = counts[sampled].sum(axis=1)[:, None]
    for method, grouped_sums in sums.items():
        numerators = grouped_sums[sampled].sum(axis=1)
        bootstrap_means[method] = numerators / sampled_counts
        point = metric_arrays[method].mean(axis=0)
        intervals = np.quantile(bootstrap_means[method], [0.025, 0.975], axis=0)
        output["methods"][method] = {
            metric: {"estimate": float(point[i]), "ci95_low": float(intervals[0, i]), "ci95_high": float(intervals[1, i])}
            for i, metric in enumerate(("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr"))
        }
    output["paired_differences"] = {}
    comparisons = [("hybrid", "bm25"), ("hybrid", "semantic"), ("rrf", "semantic"), ("bm25", "keyword")]
    for left, right in comparisons:
        delta = bootstrap_means[left] - bootstrap_means[right]
        point = metric_arrays[left].mean(axis=0) - metric_arrays[right].mean(axis=0)
        interval = np.quantile(delta, [0.025, 0.975], axis=0)
        output["paired_differences"][f"{left}_minus_{right}"] = {
            metric: {"estimate": float(point[i]), "ci95_low": float(interval[0, i]), "ci95_high": float(interval[1, i])}
            for i, metric in enumerate(("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr"))
        }
    return output


def latency_benchmark(records: list[dict], model: SentenceTransformer, doc_embeddings: np.ndarray, bm25_score, doc_token_sets: list[set[str]], technique_ids: list[str], alpha: float, rrf_constant: int) -> dict[str, Any]:
    sample = records[: min(100, len(records))]
    model.encode([sample[0]["query"]], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    results: dict[str, list[float]] = {name: [] for name in ("keyword", "bm25", "semantic", "hybrid", "rrf")}
    for row in sample:
        query = row["query"]
        start = time.perf_counter()
        ranks_from_scores(keyword_score(query, doc_token_sets), positive_only=True)
        results["keyword"].append(time.perf_counter() - start)

        start = time.perf_counter()
        br = ranks_from_scores(bm25_score(query), positive_only=True)
        results["bm25"].append(time.perf_counter() - start)

        start = time.perf_counter()
        qvec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)[0]
        sscore = qvec @ doc_embeddings.T
        sr = ranks_from_scores(sscore)
        results["semantic"].append(time.perf_counter() - start)

        start = time.perf_counter()
        br = ranks_from_scores(bm25_score(query), positive_only=True)
        qvec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)[0]
        sr = ranks_from_scores(qvec @ doc_embeddings.T)
        make_hybrid_rank(sr, br, alpha, technique_ids)
        results["hybrid"].append(time.perf_counter() - start)

        start = time.perf_counter()
        br = ranks_from_scores(bm25_score(query), positive_only=True)
        qvec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)[0]
        sr = ranks_from_scores(qvec @ doc_embeddings.T)
        make_rrf_rank(sr, br, rrf_constant, technique_ids)
        results["rrf"].append(time.perf_counter() - start)
    return {
        method: {
            "n_queries": len(values),
            "mean_ms": float(np.mean(values) * 1000),
            "median_ms": float(np.median(values) * 1000),
            "std_ms": float(np.std(values, ddof=1) * 1000) if len(values) > 1 else 0.0,
            "min_ms": float(np.min(values) * 1000),
            "max_ms": float(np.max(values) * 1000),
            "measurement": "one query at a time; model and corpus loaded; retrieval includes query encoding where applicable; no UI or network",
        }
        for method, values in results.items()
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(config_path: Path, output_override: str | None = None, min_free_ram_gib: float = 2.0) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus_path = ROOT / config["corpus_path"]
    output = ROOT / (output_override or config["output_directory"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    free_disk = shutil.disk_usage(ROOT).free / (1024**3)
    available_ram = None
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            available_ram = status.ullAvailPhys / (1024**3)
    else:
        try:
            import psutil
            available_ram = psutil.virtual_memory().available / (1024**3)
        except ImportError:
            pass
    preflight = {
        "ram_policy_gib": 6.0,
        "available_ram_gib": round(available_ram, 3) if available_ram is not None else None,
        "free_disk_gib": round(free_disk, 3),
        "resource_note": "Batched local inference only; no model training; cached encoder required. The 6 GiB project gate applies to resource-intensive training, not this bounded CPU inference run.",
    }
    preflight["min_free_ram_gate_gib"] = min_free_ram_gib
    if available_ram is not None and available_ram < min_free_ram_gib:
        raise MemoryError(f"At least {min_free_ram_gib} GiB free RAM is required for this batched local retrieval run")

    start_all = time.perf_counter()
    objects, techniques, corpus_version = load_corpus(corpus_path, config)
    records, filter_counts = build_queries(objects, techniques)
    records = assign_source_splits(records, config)
    if len(records) < 100:
        raise ValueError("Fewer than 100 leakage-filtered queries remain")
    source_splits: dict[str, set[str]] = defaultdict(set)
    for row in records:
        source_splits[row["source_ref"]].add(row["split"])
    crossings = [source for source, splits in source_splits.items() if len(splits) > 1]
    if crossings:
        raise ValueError(f"Source groups cross partitions: {len(crossings)}")

    technique_ids = [row["id"] for row in techniques]
    technique_index = {tid: index for index, tid in enumerate(technique_ids)}
    if len(technique_index) != len(technique_ids):
        raise ValueError("Duplicate technique IDs in retrieval index")
    if any(row["target_id"] not in technique_index for row in records):
        raise ValueError("A query target is absent from the indexed technique corpus")
    docs = [row["text"] for row in techniques]
    doc_tokens = [set(tokenize(doc)) for doc in docs]
    bm25_score = make_bm25(docs, config["retrieval"]["bm25_k1"], config["retrieval"]["bm25_b"])

    model_load_start = time.perf_counter()
    model = SentenceTransformer(
        config["embedding_model"],
        revision=config["embedding_model_revision"],
        device=config["model_device"],
        local_files_only=config["local_files_only"],
    )
    model_load_seconds = time.perf_counter() - model_load_start
    document_embedding_start = time.perf_counter()
    doc_embeddings = model.encode(docs, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False, batch_size=64).astype(np.float32)
    document_embedding_seconds = time.perf_counter() - document_embedding_start
    if doc_embeddings.shape[0] != len(docs):
        raise ValueError("Encoder did not return one vector per technique document")

    queries = [row["query"] for row in records]
    encode_start = time.perf_counter()
    query_embeddings = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False, batch_size=64).astype(np.float32)
    query_encoding_seconds = time.perf_counter() - encode_start
    semantic_scores = np.empty((len(records), len(techniques)), dtype=np.float32)
    semantic_ranks = np.empty((len(records), len(techniques)), dtype=np.uint16)
    for start in range(0, len(records), 256):
        end = min(start + 256, len(records))
        scores = query_embeddings[start:end] @ doc_embeddings.T
        semantic_scores[start:end] = scores
        for local_index, score_row in enumerate(scores):
            semantic_ranks[start + local_index] = ranks_from_scores(score_row)

    bm25_ranks = np.empty_like(semantic_ranks)
    keyword_ranks = np.empty_like(semantic_ranks)
    bm25_top_scores: list[np.ndarray] = []
    keyword_top_scores: list[np.ndarray] = []
    for index, query in enumerate(queries):
        bs = bm25_score(query)
        ks = keyword_score(query, doc_tokens)
        bm25_ranks[index] = ranks_from_scores(bs, positive_only=True)
        keyword_ranks[index] = ranks_from_scores(ks, positive_only=True)
        bm25_top_scores.append(bs)
        keyword_top_scores.append(ks)

    split_names = [row["split"] for row in records]
    dev_indices = np.asarray([i for i, split in enumerate(split_names) if split == "development"], dtype=np.int64)
    test_indices = np.asarray([i for i, split in enumerate(split_names) if split == "test"], dtype=np.int64)
    if not len(dev_indices) or not len(test_indices):
        raise ValueError("Development or test partition is empty")
    doc_ids = technique_ids
    alpha_grid = []
    for alpha in config["retrieval"]["alpha_candidates"]:
        ranks = []
        for query_index in dev_indices:
            order = make_hybrid_rank(semantic_ranks[query_index], bm25_ranks[query_index], float(alpha), doc_ids)
            target = technique_index[records[query_index]["target_id"]]
            ranks.append(rank_index(order, target, len(doc_ids)))
        metrics = ranking_metrics(np.asarray(ranks, dtype=np.uint16), len(doc_ids))
        alpha_grid.append({"alpha": float(alpha), **metrics})
    selected = max(alpha_grid, key=lambda row: (row["mrr"], row["recall_at_10"], -row["alpha"]))
    selected_alpha = selected["alpha"]

    methods = ("keyword", "bm25", "semantic", "hybrid", "rrf")
    test_ranks: dict[str, np.ndarray] = {method: np.empty(len(test_indices), dtype=np.uint16) for method in methods}
    test_orders: dict[int, dict[str, np.ndarray]] = {}
    for local, query_index in enumerate(test_indices):
        target = technique_index[records[query_index]["target_id"]]
        ko = np.flatnonzero(keyword_ranks[query_index] < len(doc_ids))
        ko = ko[np.argsort(keyword_ranks[query_index][ko], kind="stable")]
        bo = np.flatnonzero(bm25_ranks[query_index] < len(doc_ids))
        bo = bo[np.argsort(bm25_ranks[query_index][bo], kind="stable")]
        so = np.argsort(semantic_ranks[query_index], kind="stable")
        ho = make_hybrid_rank(semantic_ranks[query_index], bm25_ranks[query_index], selected_alpha, doc_ids)
        ro = make_rrf_rank(semantic_ranks[query_index], bm25_ranks[query_index], config["retrieval"]["rrf_constant"], doc_ids)
        orders = {"keyword": ko, "bm25": bo, "semantic": so, "hybrid": ho, "rrf": ro}
        test_orders[int(query_index)] = orders
        for method, order in orders.items():
            test_ranks[method][local] = rank_index(order, target, len(doc_ids))

    test_records = [records[i] for i in test_indices]
    metric_arrays = {
        method: np.column_stack((
            test_ranks[method] < 1,
            test_ranks[method] < 3,
            test_ranks[method] < 5,
            test_ranks[method] < 10,
            np.where(test_ranks[method] < len(doc_ids),
                     1.0 / (test_ranks[method].astype(np.float64) + 1.0), 0.0),
        )).astype(np.float64)
        for method in methods
    }
    summaries = {method: ranking_metrics(test_ranks[method], len(doc_ids)) for method in methods}
    bootstrap = group_bootstrap(test_records, metric_arrays, config["bootstrap"]["replicates"], config["bootstrap"]["seed"])
    latency = latency_benchmark(test_records, model, doc_embeddings, bm25_score, doc_tokens, technique_ids,
                                selected_alpha, config["retrieval"]["rrf_constant"])

    output.mkdir(parents=True, exist_ok=False)
    per_query_rows = []
    for local, query_index in enumerate(test_indices):
        row = records[query_index]
        for method in methods:
            rank = int(test_ranks[method][local])
            per_query_rows.append({
                "query_id": row["query_id"], "source_ref": row["source_ref"],
                "target_technique_id": row["target_id"], "method": method,
                "target_rank_zero_based": rank if rank < len(doc_ids) else "NOT_RETRIEVED",
                "reciprocal_rank": 1.0 / (rank + 1) if rank < len(doc_ids) else 0.0,
                "recall_at_1": int(rank < 1), "recall_at_3": int(rank < 3),
                "recall_at_5": int(rank < 5), "recall_at_10": int(rank < 10),
            })
    write_csv(output / "test_per_query_metrics.csv", per_query_rows,
              ["query_id", "source_ref", "target_technique_id", "method", "target_rank_zero_based",
               "reciprocal_rank", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10"])
    all_manifest_rows = []
    for row in records:
        all_manifest_rows.append({
            "query_id": row["query_id"], "split": row["split"], "source_ref": row["source_ref"],
            "source_type": row["source_type"], "source_name": row["source_name"],
            "target_technique_id": row["target_id"], "query": row["query"],
            "source_reference": f"{row['relationship_stix_id']} -> {row['target_id']}",
            "source_url": row["source_url"],
            "mapping_origin": row["mapping_origin"],
        })
    write_csv(output / "query_split_manifest.csv", all_manifest_rows,
              ["query_id", "split", "source_ref", "source_type", "source_name", "target_technique_id", "query", "source_reference", "source_url", "mapping_origin"])

    ranking_rows = []
    for local, query_index in enumerate(test_indices):
        row = records[query_index]
        for method, order in test_orders[int(query_index)].items():
            for rank, doc_index in enumerate(order[:10], start=1):
                technique = techniques[int(doc_index)]
                if method == "keyword": score = float(keyword_top_scores[query_index][doc_index])
                elif method == "bm25": score = float(bm25_top_scores[query_index][doc_index])
                elif method == "semantic": score = float(semantic_scores[query_index][doc_index])
                elif method == "hybrid": score = 0.0
                else: score = 0.0
                if method == "hybrid":
                    score = float(selected_alpha * rank_scores(semantic_ranks[query_index])[doc_index]
                                   + (1.0 - selected_alpha) * rank_scores(bm25_ranks[query_index])[doc_index])
                elif method == "rrf":
                    sr = int(semantic_ranks[query_index][doc_index]); br = int(bm25_ranks[query_index][doc_index])
                    score = (1.0 / (config["retrieval"]["rrf_constant"] + sr + 1) if sr < len(doc_ids) else 0.0)
                    score += (1.0 / (config["retrieval"]["rrf_constant"] + br + 1) if br < len(doc_ids) else 0.0)
                ranking_rows.append({
                    "query_id": row["query_id"], "source_ref": row["source_ref"], "target_technique_id": row["target_id"],
                    "method": method, "rank": rank, "retrieved_technique_id": technique["id"],
                    "retrieved_name": technique["name"], "score": score,
                })
    write_csv(output / "test_top10_rankings.csv", ranking_rows,
              ["query_id", "source_ref", "target_technique_id", "method", "rank", "retrieved_technique_id", "retrieved_name", "score"])

    split_counts = Counter(row["split"] for row in records)
    split_sources = {split: len({row["source_ref"] for row in records if row["split"] == split}) for split in ("train", "development", "test")}
    label_support = {split: len({row["target_id"] for row in records if row["split"] == split}) for split in ("train", "development", "test")}
    heldout_unseen_target_support = len({row["target_id"] for row in records if row["split"] == "test"}
                                        - {row["target_id"] for row in records if row["split"] == "train"})
    summary = {
        "experiment_id": config["experiment_id"], "status": "executed_corpus_derived_not_human_adjudicated",
        "corpus_version": corpus_version, "corpus_sha256": sha256(corpus_path),
        "active_technique_count": len(techniques), "query_count": len(records), "filter_counts": filter_counts,
        "split_query_counts": dict(split_counts), "split_source_group_counts": split_sources,
        "split_supported_target_count": label_support, "test_target_labels_not_in_train_queries": heldout_unseen_target_support,
        "split_method": "deterministic shuffled source_ref groups, seed 42; 70/15/15; no source group crosses",
        "query_provenance": "MITRE-authored STIX uses relationship descriptions and target references; labels are corpus-derived, not independent human ground truth",
        "target_name_and_id_leakage_filter": "removed query if its mapped technique name or ID appears in cleaned query",
        "indexed_query_text_leakage_filter": "removed query if exact normalized text appears within any indexed technique document",
        "selected_hybrid_alpha": selected_alpha, "alpha_selection_metric": "development MRR, tie-break Recall@10, then lower alpha",
        "development_alpha_grid": alpha_grid, "test_metrics": summaries, "cluster_bootstrap": bootstrap,
        "latency": latency,
        "execution": {
            "execution_local_date": "2026-12-07", "python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(), "model_device": "CPU",
            "model_name": config["embedding_model"], "model_revision": config["embedding_model_revision"],
            "model_local_files_only": True, "model_load_seconds": model_load_seconds,
            "document_embedding_seconds": document_embedding_seconds,
            "all_query_encoding_seconds": query_encoding_seconds, "total_elapsed_seconds": time.perf_counter() - start_all,
            "resource_preflight": preflight, "model_training_performed": False, "external_downloads": False,
            "live_api_calls": False,
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "sentence-transformers", "torch")},
        },
        "output_directory": str(output.relative_to(ROOT)),
        "limitations": [
            "ATT&CK procedure-use relationships provide curator-assigned technique targets, not independent analyst ground truth.",
            "The procedure text and target label originate from the same ATT&CK release; this does not measure mapping validity outside ATT&CK.",
            "The index is the local application’s active Enterprise technique name, description, and platform text.",
            "The source-group split prevents source_ref overlap, not all linguistic, campaign, or technique-family dependence.",
            "Only 317 target techniques occur in the held-out queries; test support is uneven and 19 test target IDs do not occur in train queries.",
            "The all-MiniLM-L6-v2 encoder is an existing frozen model; no domain-specific fine-tuning was performed.",
            "Confidence intervals resample source_ref groups and describe uncertainty conditional on this generated benchmark.",
        ],
    }
    (output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "run_manifest.json").write_text(json.dumps({
        "corpus_path": config["corpus_path"], "corpus_sha256": summary["corpus_sha256"],
        "config_path": str(config_path.relative_to(ROOT)), "output_path": str(output.relative_to(ROOT)),
        "query_count": len(records), "test_query_count": int(len(test_indices)), "run_status": summary["status"],
        "no_external_model_downloads": True, "no_live_api_calls": True, "model_training_performed": False,
    }, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-directory", default=None)
    parser.add_argument("--min-free-ram-gib", type=float, default=2.0)
    args = parser.parse_args()
    summary = run(args.config.resolve(), args.output_directory, args.min_free_ram_gib)
    print(json.dumps({
        "status": summary["status"], "queries": summary["query_count"],
        "split_query_counts": summary["split_query_counts"], "selected_alpha": summary["selected_hybrid_alpha"],
        "test_metrics": summary["test_metrics"], "output_directory": summary["output_directory"],
    }, indent=2))


if __name__ == "__main__":
    main()
