"""Prepare and evaluate a 50-case family-disjoint ATT&CK retrieval benchmark.

The expected mappings are researcher-proposed and remain provisional until
independently reviewed. Model loading is local-only; this script cannot fetch
an embedding model or call Gemini.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_attack_retrieval_v2 import QUERIES as HISTORICAL_QUERIES, top_metrics
from src.triage.mitre_retrieval import MitreRetriever

CONFIG_PATH = ROOT / "configs/attack_retrieval_v3.json"
QUERY_PATH = ROOT / "data/grounding/attack_retrieval_v3/queries.jsonl"
PACKAGE_DIR = ROOT / "data/grounding/attack_retrieval_v3"
PRIVATE_DIR = ROOT / "data/grounding/private/attack_retrieval_v3"
DEFAULT_OUTPUT = ROOT / "results/attack_retrieval_v3/run_001"

# New mappings and behavior wording were proposed by the researcher for this
# exploratory benchmark. The mapping source is each canonical local STIX
# technique object; these cases are not human-adjudicated ground truth.
NEW_CASES = [
    ("T1133", "development", "initial-access", "A connection through an organization's remote-access service is used to enter its internal environment; no application exploit or phishing delivery is described.", "The access path is a remote service exposed by the target organization.", "The query does not specify the remote protocol or whether valid credentials were stolen."),
    ("T1110.001", "development", "credential-access", "A source repeatedly tries candidate passwords against one user account until a guess succeeds.", "The behavior is repeated password guessing against an account.", "The query does not give a tool, rate, or whether the account lockout threshold was reached."),
    ("T1078", "development", "defense-evasion", "An operator uses an existing legitimate account to access systems, avoiding creation of a new account or exploitation of a software flaw.", "The access is through a legitimate account rather than a newly created identity or exploit.", "The specific account type and how its credentials were obtained are unknown."),
    ("T1055", "development", "defense-evasion", "Code is inserted into another running process so that subsequent execution occurs within that process context.", "The described behavior is code injection into a separate process.", "The specific injection method and resulting process behavior are unspecified."),
    ("T1046", "development", "discovery", "A host probes reachable machines to identify which network services are accepting connections.", "The target information is listening network services on other hosts.", "No protocol, scan tool, or network range is specified."),
    ("T1033", "development", "discovery", "A command checks which local user owns or is currently operating the running session.", "The queried fact is the current system owner or user.", "It is not a query of all local or domain accounts."),
    ("T1083", "development", "discovery", "The activity walks accessible directories and lists filenames to find documents matching an operator's interests.", "The behavior enumerates files and directories.", "The query does not name file extensions or a specific search utility."),
    ("T1134.001", "development", "privilege-escalation", "A process copies a security token from another logged-on user and uses it to act as that user.", "The mechanism is token impersonation or theft from another process/session.", "The target token's privileges and whether elevation occurs are unspecified."),
    ("T1685", "development", "stealth (legacy defense evasion)", "Before carrying out additional activity, an operator changes endpoint security settings so a monitoring tool stops collecting or reporting events.", "The behavior disables or alters a security tool, without claiming a specific Windows event-log, cloud-log, or firewall method.", "No particular product or tampering method is identified."),
    ("T1498.001", "development", "impact", "A flood of traffic is directed at a network link to consume its bandwidth and prevent ordinary communications.", "The disruption targets network bandwidth through a direct flood.", "The query does not indicate a reflection/amplification technique."),
    ("T1529", "development", "impact", "A system is made to shut down or reboot unexpectedly, interrupting users' access to its services.", "The described impact is system shutdown or reboot.", "The cause and duration of the outage are not provided."),
    ("T1203", "development", "execution", "A flaw in a client-side application is exploited so attacker-controlled instructions run on the user's computer.", "The exploit results in code execution through a client application.", "The vulnerable product and initial delivery vector are not specified."),
    ("T1552.001", "development", "credential-access", "Local scripts search configuration and text files for stored passwords, keys, or other authentication material.", "The credential source is files on an accessible system.", "No particular file, token format, or account is named."),
    ("T1543.003", "evaluation", "persistence", "A program is installed or modified as a Windows service so it can run in the background and start with the system.", "The persistence mechanism is a Windows service.", "The service name, account, and installation method are unspecified."),
    ("T1546.003", "evaluation", "persistence", "A permanent event subscription is configured through Windows Management Instrumentation to launch a consumer when a chosen system event occurs.", "The mechanism is a WMI event subscription with a consumer.", "The specific event filter and consumer action are not stated."),
    ("T1569.002", "evaluation", "execution", "A remote service is started on a Windows host to run a program under the service execution mechanism.", "The behavior is execution through a service, rather than only installing a persistent service.", "The exact remote administration utility and service lifetime are unspecified."),
    ("T1499.001", "evaluation", "impact", "Requests are crafted to exhaust operating-system resources on a target machine until legitimate users cannot obtain service.", "The target is the host operating system's resources.", "The query does not state whether the resource is CPU, memory, or another subsystem."),
    ("T1098.001", "evaluation", "persistence", "An additional credential is attached to an existing cloud account so the operator retains another way to authenticate.", "The behavior adds a credential to an already-existing cloud account.", "The credential type and provider are not identified."),
    ("T1558.003", "evaluation", "credential-access", "Service-account ticket material is requested and its encrypted portion is later attacked offline to recover the account secret.", "The behavior is Kerberos service-ticket cracking associated with service accounts.", "No domain, encryption type, or recovered password is specified."),
    ("T1082", "evaluation", "discovery", "Commands collect basic operating-system and hardware details, such as version, build, and machine type.", "The target is host system information rather than user or process listings.", "The query does not name the commands or platform-specific fields."),
    ("T1049", "evaluation", "discovery", "The host enumerates its current network connections and the remote endpoints associated with them.", "The observed information is system network connections.", "The query does not say whether connections are active or historical."),
    ("T1007", "evaluation", "discovery", "A command lists services installed on the host to learn which background processes are available.", "The target is the host's service inventory.", "The query does not name the operating system or service manager."),
    ("T1567.002", "evaluation", "exfiltration", "Collected files are uploaded to a cloud-storage provider's hosting service rather than sent through the command channel.", "The destination is a cloud storage service used to transfer collected data.", "The query does not identify a provider or establish the sensitivity of the files."),
    ("T1560.001", "evaluation", "collection", "Files gathered from a host are compressed into an archive before they are transferred elsewhere.", "The behavior is archiving collected data with a utility.", "The archive format and transfer technique are unspecified."),
    ("T1056.001", "evaluation", "credential-access", "Software records the keys typed by a user and stores or forwards the captured sequence.", "The input captured is keyboard input.", "The query does not specify whether the logger is hardware or software beyond the stated software context."),
    ("T1090.003", "evaluation", "command-and-control", "Traffic is relayed through multiple intermediate proxy hosts so the final destination is not contacted directly.", "The connection uses multiple proxy hops.", "The query does not identify proxy protocol or infrastructure ownership."),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def prepare_package(config: dict[str, Any], technique_by_id: dict[str, dict]) -> list[dict[str, Any]]:
    existing_ids = {item["family_id"] for item in HISTORICAL_QUERIES}
    records: list[dict[str, Any]] = []
    combined = list(HISTORICAL_QUERIES)
    if len(NEW_CASES) != 26:
        raise ValueError(f"Expected 26 new cases, got {len(NEW_CASES)}")
    for technique_id, split, category, query, rationale, ambiguity in NEW_CASES:
        family_id = technique_id.split(".", 1)[0]
        if family_id in existing_ids:
            raise ValueError(f"New benchmark family overlaps v2 history: {family_id}")
        existing_ids.add(family_id)
        combined.append({
            "query_id": f"NEW-{technique_id}-{split.upper()}",
            "split": split,
            "category": category,
            "family_id": family_id,
            "expected_id": technique_id,
            "query": query,
            "rationale": rationale,
            "ambiguity": ambiguity,
        })

    if len(combined) != 50:
        raise ValueError(f"Expected 50 total scenarios, got {len(combined)}")
    family_split: dict[str, set[str]] = defaultdict(set)
    for item in combined:
        family_split[item["family_id"]].add(item["split"])
    crossing = sorted(family for family, splits in family_split.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Technique family leakage: {crossing}")

    if sum(item["split"] == "development" for item in combined) != 25:
        raise ValueError("Expected 25 development cases")
    if sum(item["split"] == "evaluation" for item in combined) != 25:
        raise ValueError("Expected 25 evaluation cases")

    id_to_case: dict[str, str] = {}
    for index, item in enumerate(combined, start=1):
        technique = technique_by_id.get(item["expected_id"])
        if technique is None:
            raise ValueError(f"Expected ID absent from active corpus: {item['expected_id']}")
        if technique["id"] in id_to_case:
            raise ValueError(f"Duplicate expected technique: {technique['id']}")
        id_to_case[technique["id"]] = item["query_id"]
        reference = technique.get("reference_url") or f"https://attack.mitre.org/techniques/{technique['id'].replace('.', '/')}/"
        records.append({
            "case_id": f"AR3-{index:03d}",
            "query_id": item["query_id"],
            "split": item["split"],
            "category": item["category"],
            "family_id": item["family_id"],
            "behavior_description": item["query"],
            "expected_id": item["expected_id"],
            "expected_name": technique["name"],
            "mapping_rationale": item["rationale"],
            "ambiguity_note": item["ambiguity"],
            "source_reference": "Local Enterprise ATT&CK v19.2 active STIX technique object",
            "source_url": reference,
            "mapping_origin": "researcher_curated",
            "mapping_status": "PROVISIONAL_NOT_INDEPENDENTLY_REVIEWED",
        })
    return records


def write_package(records: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    if QUERY_PATH.exists() or (PACKAGE_DIR.exists() and any(PACKAGE_DIR.iterdir())):
        raise FileExistsError(f"Refusing to overwrite existing benchmark package: {PACKAGE_DIR}")
    if PRIVATE_DIR.exists() and any(PRIVATE_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite private adjudication data: {PRIVATE_DIR}")
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    with QUERY_PATH.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    public_fields = [
        "case_id", "behavior_description", "ambiguity_note",
        "reviewer_expected_technique_id", "reviewer_canonical_name",
        "reviewer_mapping_rationale", "reviewer_source_reference",
        "reviewer_confidence", "alternative_mapping", "insufficient_evidence",
        "reviewer_notes",
    ]
    reviewer_rows = [
        {
            "case_id": item["case_id"],
            "behavior_description": item["behavior_description"],
            "ambiguity_note": item["ambiguity_note"],
            "reviewer_expected_technique_id": "",
            "reviewer_canonical_name": "",
            "reviewer_mapping_rationale": "",
            "reviewer_source_reference": "",
            "reviewer_confidence": "",
            "alternative_mapping": "",
            "insufficient_evidence": "",
            "reviewer_notes": "",
        }
        for item in records
    ]
    reviewer_orders = {}
    for reviewer, seed in (("reviewer_1.csv", 8137), ("reviewer_2.csv", 12991)):
        rows = list(reviewer_rows)
        random.Random(seed).shuffle(rows)
        path = PACKAGE_DIR / reviewer
        with path.open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=public_fields)
            writer.writeheader()
            writer.writerows(rows)
        reviewer_orders[reviewer] = [row["case_id"] for row in rows]
    if set(reviewer_orders["reviewer_1.csv"]) != set(reviewer_orders["reviewer_2.csv"]):
        raise RuntimeError("Reviewer sheets do not contain the same case IDs")
    if reviewer_orders["reviewer_1.csv"] == reviewer_orders["reviewer_2.csv"]:
        raise RuntimeError("Reviewer sheet orders unexpectedly match")
    key_fields = [
        "case_id", "query_id", "split", "family_id", "expected_id", "expected_name",
        "mapping_rationale", "source_reference", "source_url", "mapping_origin", "mapping_status",
    ]
    key_path = PRIVATE_DIR / "adjudication_key.csv"
    with key_path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=key_fields)
        writer.writeheader()
        writer.writerows({field: item[field] for field in key_fields} for item in records)
    manifest = {
        "case_count": len(records),
        "development_cases": sum(item["split"] == "development" for item in records),
        "evaluation_cases": sum(item["split"] == "evaluation" for item in records),
        "all_mappings_provisional": True,
        "reviewer_case_sets_identical": True,
        "reviewer_orders_differ": True,
        "reviewer_labels_prefilled": False,
        "reviewer1_case_order_sha256": hashlib.sha256("\n".join(reviewer_orders["reviewer_1.csv"]).encode()).hexdigest(),
        "reviewer2_case_order_sha256": hashlib.sha256("\n".join(reviewer_orders["reviewer_2.csv"]).encode()).hexdigest(),
        "query_file_sha256": sha256_file(QUERY_PATH),
        "private_key_path": str(key_path.relative_to(ROOT)),
        "family_crossings": 0,
    }
    (PACKAGE_DIR / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (PACKAGE_DIR / "reviewer_instructions.md").write_text(
        "# ATT&CK Retrieval Benchmark v3 Reviewer Instructions\n\n"
        "Review each behavior description independently. Do not consult the other reviewer or use the expected retrieval result. Select the narrowest behaviorally supported active Enterprise ATT&CK technique, give the canonical ID/name, explain the behavior-to-technique evidence and uncertainty, and cite the source used. If the description does not support a defensible mapping, mark insufficient evidence rather than guessing. The adjudicator compares both independent labels with the provisional research mapping, documents disagreements, and records a final adjudicated mapping and rationale. Do not change a case's wording or its source reference. The retrieval benchmark remains provisional until all cases are reviewed and disagreements adjudicated.\n",
        encoding="utf-8",
    )
    return manifest


def aggregate(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    selected = [row for row in rows if row["split"] == split]
    by_method: dict[str, dict[str, float]] = {}
    for method in ("keyword", "semantic", "hybrid", "rrf"):
        method_rows = [row for row in selected if row["method"] == method]
        by_method[method] = {
            metric: float(np.mean([row[metric] for row in method_rows]))
            for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr")
        }
        by_method[method]["query_count"] = len(method_rows)
    return by_method


def evaluate(records: list[dict[str, Any]], config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    corpus_path = ROOT / config["corpus_path"]
    corpus_hash = sha256_file(corpus_path)
    if corpus_hash != config["corpus_expected_sha256"]:
        raise ValueError("Local ATT&CK corpus hash differs from frozen v2/v3 config")
    techniques, corpus_version = MitreRetriever._load_corpus()
    if corpus_version != config["corpus_version_expected"] or len(techniques) != config["expected_active_techniques"]:
        raise ValueError("Local ATT&CK corpus version/active count does not match config")

    local_model = SentenceTransformer(
        config["embedding_model"],
        revision=config["embedding_model_revision"],
        local_files_only=True,
        device="cpu",
    )
    documents = [item["text"] for item in techniques]
    embeddings = local_model.encode(
        documents, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype("float32")
    retriever = MitreRetriever.__new__(MitreRetriever)
    retriever.techniques = techniques
    retriever.corpus_version = corpus_version
    retriever.encoder = local_model
    retriever.index = faiss.IndexFlatIP(embeddings.shape[1])
    retriever.index.add(embeddings)
    retriever.technique_ids = {item["id"]: item for item in techniques}

    query_rows: list[dict[str, Any]] = []
    ranking_sets: dict[str, dict[str, list[str]]] = defaultdict(dict)
    methods = config["methods"]
    for query in records:
        for method in methods:
            ranked = retriever.retrieve(
                query=query["behavior_description"],
                top_k=config["top_k"],
                method=method,
                alpha=config["hybrid_alpha"],
            )
            metrics = top_metrics(ranked, {query["expected_id"]})
            ranking_sets[query["case_id"]][method] = [item["id"] for item in ranked]
            query_rows.append({
                "case_id": query["case_id"],
                "query_id": query["query_id"],
                "split": query["split"],
                "category": query["category"],
                "family_id": query["family_id"],
                "expected_id": query["expected_id"],
                "expected_name": query["expected_name"],
                "method": method,
                "alpha": config["hybrid_alpha"] if method == "hybrid" else "",
                "rrf_constant": config["rrf_constant"] if method == "rrf" else "",
                **metrics,
                "top10_ids": ";".join(item["id"] for item in ranked),
                "top10_names": ";".join(item["name"] for item in ranked),
                "top10_scores": ";".join(str(item["score"]) for item in ranked),
                "mapping_status": query["mapping_status"],
            })

    method_pairs = [(i, j) for i, left in enumerate(methods) for j, right in enumerate(methods) if j > i]
    stability: dict[str, Any] = {}
    for split in ("development", "evaluation"):
        case_ids = {item["case_id"] for item in records if item["split"] == split}
        jaccards = []
        top1_matches = []
        for case_id in case_ids:
            per_method = ranking_sets[case_id]
            for left_index, right_index in method_pairs:
                left = methods[left_index]
                right = methods[right_index]
                a, b = set(per_method[left]), set(per_method[right])
                jaccards.append(len(a & b) / len(a | b) if (a | b) else 1.0)
                top1_matches.append(bool(per_method[left] and per_method[right] and per_method[left][0] == per_method[right][0]))
        stability[split] = {
            "method_pair_case_comparisons": len(jaccards),
            "mean_pairwise_top10_jaccard": float(np.mean(jaccards)),
            "pairwise_top1_agreement": float(np.mean(top1_matches)),
            "definition": "Cross-method ranking overlap/agreement, not repeat-run stochasticity.",
        }

    per_category = []
    for (split, category, method), group in pd.DataFrame(query_rows).groupby(["split", "category", "method"]):
        per_category.append({
            "split": split,
            "category": category,
            "method": method,
            "query_count": int(len(group)),
            **{metric: float(group[metric].mean()) for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr")},
        })

    summary = {
        "status": "PROVISIONAL_RETRIEVAL_EVALUATION_COMPLETE; HUMAN_MAPPING_REVIEW_PENDING",
        "scenario_count": len(records),
        "development_count": sum(item["split"] == "development" for item in records),
        "evaluation_count": sum(item["split"] == "evaluation" for item in records),
        "family_crossings": 0,
        "mapping_origin": "researcher curated; provisional; not independent ground truth",
        "corpus_version": corpus_version,
        "corpus_sha256": corpus_hash,
        "embedding_model": config["embedding_model"],
        "embedding_model_revision": config["embedding_model_revision"],
        "model_loaded_local_only": True,
        "live_gemini_calls": 0,
        "development_metrics": aggregate(query_rows, "development"),
        "evaluation_metrics": aggregate(query_rows, "evaluation"),
        "ranking_stability": stability,
        "query_results": query_rows,
        "per_category_metrics": per_category,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "query_results.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        columns = list(query_rows[0])
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(query_rows)
    with (output_dir / "per_category_metrics.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        columns = list(per_category[0])
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(per_category)
    (output_dir / "metrics.json").write_text(json.dumps({key: value for key, value in summary.items() if key not in {"query_results", "per_category_metrics"}}, indent=2), encoding="utf-8")
    (output_dir / "ranking_stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")
    (output_dir / "run_manifest.json").write_text(json.dumps({
        "config_sha256": sha256_file(CONFIG_PATH),
        "query_file_sha256": sha256_file(QUERY_PATH),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "retriever_sha256": sha256_file(ROOT / "src/triage/mitre_retrieval.py"),
        "encoder_dim": int(embeddings.shape[1]),
        "active_technique_count": len(techniques),
        "queries": len(records),
        "prediction_rows": len(query_rows),
        "local_only": True,
        "network_calls": 0,
    }, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", default=None)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = Path(args.output_directory) if args.output_directory else ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    if QUERY_PATH.exists():
        records = [json.loads(line) for line in QUERY_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) != 50:
            raise ValueError("Existing v3 query package is not the expected 50-case set")
    else:
        techniques, version = MitreRetriever._load_corpus()
        if version != config["corpus_version_expected"]:
            raise ValueError(f"Unexpected local ATT&CK version: {version}")
        records = prepare_package(config, {item["id"]: item for item in techniques})
        manifest = write_package(records, config)
        print("Prepared reviewer package:", json.dumps(manifest))

    if len(records) != 50:
        raise ValueError("Expected exactly 50 retrieval cases")
    splits: dict[str, set[str]] = defaultdict(set)
    for item in records:
        splits[item["family_id"]].add(item["split"])
    crossings = [family for family, family_splits in splits.items() if len(family_splits) != 1]
    if crossings:
        raise ValueError(f"Family split leakage: {crossings}")
    summary = evaluate(records, config, output_dir)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"query_results", "per_category_metrics"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
