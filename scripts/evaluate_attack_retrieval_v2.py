"""Run fixed-method ATT&CK retrieval evaluation on a provisional curated set.

No model/retrieval parameters are tuned. Query-to-technique mappings are
researcher-curated and not independent human ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "attack_retrieval_v2.json"

QUERIES = [
    {
        "query_id": "IA-DEV-01", "split": "development", "category": "initial-access",
        "family_id": "T1190", "expected_id": "T1190",
        "query": "An attacker exploits a vulnerability in an internet-facing web application to establish an initial foothold on the server.",
        "rationale": "The described behavior is exploitation of a public-facing application to enter the environment; no particular payload or post-entry behavior is asserted.",
        "ambiguity": "Could overlap with generic exploitation descriptions if the public-facing application context is omitted.",
    },
    {
        "query_id": "IA-EVAL-01", "split": "evaluation", "category": "initial-access",
        "family_id": "T1566", "expected_id": "T1566.001",
        "query": "A targeted email delivers a malicious document attachment that the recipient opens to begin the intrusion.",
        "rationale": "The message is an email lure and the malicious content is specifically in an attachment opened by the target.",
        "ambiguity": "A follow-on payload may also involve execution techniques; only the access vector is scored here.",
    },
    {
        "query_id": "EX-DEV-01", "split": "development", "category": "execution",
        "family_id": "T1059", "expected_id": "T1059.001",
        "query": "An operator enters and runs commands through PowerShell on a compromised Windows machine.",
        "rationale": "The observed interpreter is PowerShell; the query does not claim a particular command's outcome.",
        "ambiguity": "May also be described at the parent command-interpreter level if a benchmark accepts parent techniques.",
    },
    {
        "query_id": "EX-EVAL-01", "split": "evaluation", "category": "execution",
        "family_id": "T1106", "expected_id": "T1106",
        "query": "Malware invokes operating-system functions directly to carry out actions without launching a command shell.",
        "rationale": "The query distinguishes direct operating-system API use from shell-based command execution.",
        "ambiguity": "Direct API use can be a normal implementation detail; malicious context is assumed only because the query states malware.",
    },
    {
        "query_id": "PE-DEV-01", "split": "development", "category": "persistence",
        "family_id": "T1053", "expected_id": "T1053.005",
        "query": "A recurring operating-system scheduler entry is created to launch a program later and maintain access.",
        "rationale": "The distinguishing evidence is a scheduled task mechanism used for recurring or delayed execution and continued access.",
        "ambiguity": "Scheduling can serve execution or privilege escalation too; the query's stated objective is persistence.",
    },
    {
        "query_id": "PE-EVAL-01", "split": "evaluation", "category": "persistence",
        "family_id": "T1547", "expected_id": "T1547.001",
        "query": "An executable is added to a Windows user's Run registry entry so it starts automatically at sign-in.",
        "rationale": "The mechanism is a Windows Run/RunOnce-style registry startup location.",
        "ambiguity": "Startup-folder or other autorun mechanisms are not intended; registry location is explicit.",
    },
    {
        "query_id": "PR-DEV-01", "split": "development", "category": "privilege-escalation",
        "family_id": "T1068", "expected_id": "T1068",
        "query": "A user-level intruder exploits a software flaw to obtain permissions normally reserved for a more privileged account.",
        "rationale": "The behavior is vulnerability exploitation whose purpose is elevated access.",
        "ambiguity": "The exact vulnerability and operating system are unspecified; the expected mapping remains provisional.",
    },
    {
        "query_id": "PR-EVAL-01", "split": "evaluation", "category": "privilege-escalation",
        "family_id": "T1548", "expected_id": "T1548.002",
        "query": "A Windows process circumvents the User Account Control elevation prompt and runs with higher privileges.",
        "rationale": "The query explicitly describes bypassing the Windows UAC elevation mechanism.",
        "ambiguity": "The bypass method is unspecified; only this platform-specific mechanism is expected.",
    },
    {
        "query_id": "ST-DEV-01", "split": "development", "category": "stealth (legacy defense evasion)",
        "family_id": "T1027", "expected_id": "T1027",
        "query": "A payload is encoded and packed so its instructions are difficult to inspect with ordinary static analysis.",
        "rationale": "The behavior is concealment of file or payload contents through obfuscation/encoding.",
        "ambiguity": "Could match a specific obfuscation sub-technique if the format or transformation were stated.",
    },
    {
        "query_id": "ST-EVAL-01", "split": "evaluation", "category": "stealth (legacy defense evasion)",
        "family_id": "T1070", "expected_id": "T1070.003",
        "query": "After running commands in a shell, an intruder clears the saved command history to hide what was entered.",
        "rationale": "The query describes removal of shell command history as an indicator-removal action.",
        "ambiguity": "The operating system and shell are not specified; this is a behavior-level mapping.",
    },
    {
        "query_id": "CA-DEV-01", "split": "development", "category": "credential-access",
        "family_id": "T1003", "expected_id": "T1003.001",
        "query": "A process reads the memory of the Windows Local Security Authority process to recover credentials.",
        "rationale": "The source is LSASS process memory and the objective is credential recovery.",
        "ambiguity": "Credential access may also use other stores; the memory source is explicit in this query.",
    },
    {
        "query_id": "CA-EVAL-01", "split": "evaluation", "category": "credential-access",
        "family_id": "T1555", "expected_id": "T1555.003",
        "query": "Stored usernames and passwords are extracted from the credential database used by a web browser.",
        "rationale": "The credentials are at rest in a browser-managed credential store, not in process memory or an operating-system account database.",
        "ambiguity": "Browser cookie/session-token theft is outside the stated password-store behavior.",
    },
    {
        "query_id": "DI-DEV-01", "split": "development", "category": "discovery",
        "family_id": "T1087", "expected_id": "T1087.002",
        "query": "The operator enumerates user accounts belonging to the organization's Windows domain.",
        "rationale": "The queried objects are domain user accounts rather than local accounts or groups.",
        "ambiguity": "A tool may enumerate both users and groups; this query asks about user-account discovery.",
    },
    {
        "query_id": "DI-EVAL-01", "split": "evaluation", "category": "discovery",
        "family_id": "T1018", "expected_id": "T1018",
        "query": "From a compromised host, the operator probes the internal network to identify other reachable computers and their addresses.",
        "rationale": "The target of enumeration is remote host systems, not services or open ports on each host.",
        "ambiguity": "If the evidence instead enumerates ports/services, network-service discovery could be relevant.",
    },
    {
        "query_id": "LM-DEV-01", "split": "development", "category": "lateral-movement",
        "family_id": "T1021", "expected_id": "T1021.001",
        "query": "An intruder uses Remote Desktop to sign in to another Windows workstation with a stolen account.",
        "rationale": "Remote Desktop is explicitly the protocol used to access a second system.",
        "ambiguity": "Stolen-credential use may co-occur, but this query scores the remote-access mechanism.",
    },
    {
        "query_id": "LM-EVAL-01", "split": "evaluation", "category": "lateral-movement",
        "family_id": "T1210", "expected_id": "T1210",
        "query": "The attacker exploits a vulnerability in a service running on a neighboring system to gain access to that system.",
        "rationale": "The access to another host is obtained by exploiting a remotely reachable service vulnerability.",
        "ambiguity": "The exact service and vulnerability are unspecified; a merely successful remote login would not meet this description.",
    },
    {
        "query_id": "CO-DEV-01", "split": "development", "category": "collection",
        "family_id": "T1005", "expected_id": "T1005",
        "query": "Files of interest are copied from storage on the compromised workstation before they are sent elsewhere.",
        "rationale": "The data source is the local system; the query does not describe the later transfer.",
        "ambiguity": "Specific file types or collection utilities are not stated.",
    },
    {
        "query_id": "CO-EVAL-01", "split": "evaluation", "category": "collection",
        "family_id": "T1114", "expected_id": "T1114.002",
        "query": "An operator remotely retrieves messages from a user's mailbox through the organization's email service.",
        "rationale": "The mailbox data is collected remotely from an email service rather than locally from an email client.",
        "ambiguity": "The protocol and server product are not stated; forwarding-rule creation is not described.",
    },
    {
        "query_id": "EXF-DEV-01", "split": "development", "category": "exfiltration",
        "family_id": "T1041", "expected_id": "T1041",
        "query": "The stolen files are sent back through the same command-and-control channel already used by the malware.",
        "rationale": "The transfer reuses the established C2 channel, which distinguishes it from a separate outbound protocol.",
        "ambiguity": "The underlying C2 protocol is not specified; expected mapping is based on reuse of that channel.",
    },
    {
        "query_id": "EXF-EVAL-01", "split": "evaluation", "category": "exfiltration",
        "family_id": "T1048", "expected_id": "T1048.003",
        "query": "Files are transferred out over an unencrypted protocol that is separate from the malware's command channel.",
        "rationale": "The query distinguishes a non-C2, unencrypted protocol used to move data out.",
        "ambiguity": "The specific protocol is not stated; encryption or protocol details could change the sub-technique.",
    },
    {
        "query_id": "CC-DEV-01", "split": "development", "category": "command-and-control",
        "family_id": "T1071", "expected_id": "T1071.001",
        "query": "A compromised computer exchanges operator commands and responses using ordinary HTTP web requests.",
        "rationale": "The application-layer web protocol is used for remote command-and-control communication.",
        "ambiguity": "A legitimate hosted web service used as a relay could invoke a different technique; none is stated.",
    },
    {
        "query_id": "CC-EVAL-01", "split": "evaluation", "category": "command-and-control",
        "family_id": "T1095", "expected_id": "T1095",
        "query": "The implant communicates with its operator using a raw transport protocol rather than an application-layer protocol such as HTTP or DNS.",
        "rationale": "The described channel is explicitly below the application layer and is not ordinary web or name-service traffic.",
        "ambiguity": "The exact transport protocol is not specified; the expected mapping remains behavior-level and provisional.",
    },
    {
        "query_id": "IM-DEV-01", "split": "development", "category": "impact",
        "family_id": "T1486", "expected_id": "T1486",
        "query": "Files across victim systems are encrypted so users cannot access them, as part of an extortion event.",
        "rationale": "The impact behavior is encryption of data to deny availability/access.",
        "ambiguity": "Encryption could also serve concealment; the query explicitly states user impact and extortion context.",
    },
    {
        "query_id": "IM-EVAL-01", "split": "evaluation", "category": "impact",
        "family_id": "T1489", "expected_id": "T1489",
        "query": "The intruder stops important services or processes on a host, disrupting their availability to users.",
        "rationale": "The described impact action is stopping services or processes to interrupt operations.",
        "ambiguity": "The query does not specify whether service termination is followed by deletion or encryption.",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def top_metrics(ranked: list[dict], relevant: set[str], cutoffs: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    ids = [item["id"] for item in ranked]
    first = next((rank for rank, technique_id in enumerate(ids, 1) if technique_id in relevant), None)
    out = {"mrr": 1.0 / first if first else 0.0}
    for k in cutoffs:
        out[f"recall_at_{k}"] = len(set(ids[:k]) & relevant) / len(relevant)
    return out


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    corpus_path = ROOT / config["corpus_path"]
    actual_hash = sha256_file(corpus_path)
    if actual_hash != config["corpus_expected_sha256"]:
        raise ValueError(f"Corpus hash mismatch: {actual_hash}")
    if len(QUERIES) != 24 or sum(q["split"] == "development" for q in QUERIES) != 12:
        raise ValueError("Frozen benchmark must contain 12 development and 12 evaluation queries.")
    query_ids = [q["query_id"] for q in QUERIES]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Query IDs must be unique.")
    family_splits: dict[str, set[str]] = {}
    for query in QUERIES:
        family_splits.setdefault(query["family_id"], set()).add(query["split"])
    crossing = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Technique families cross development/evaluation: {crossing}")

    technique_objects, corpus_version = MitreRetriever._load_corpus()
    technique_by_id = {item["id"]: item for item in technique_objects}
    if corpus_version != config["corpus_version_expected"]:
        raise ValueError(f"Unexpected corpus version {corpus_version}")
    for query in QUERIES:
        if query["expected_id"] not in technique_by_id:
            raise ValueError(f"Expected ID not active in corpus: {query['expected_id']}")

    start = time.perf_counter()
    retriever = MitreRetriever(model_name=config["embedding_model"])
    methods = ["keyword", "semantic", "hybrid", "rrf"]
    result_rows: list[dict] = []
    query_payloads = []
    rationale_rows = []
    for query in QUERIES:
        technique = technique_by_id[query["expected_id"]]
        payload = {
            **query,
            "expected_techniques": [
                {
                    "id": technique["id"],
                    "canonical_name": technique["name"],
                    "source_url": technique["reference_url"],
                }
            ],
            "mapping_origin": "researcher_curated",
            "mapping_status": "provisional_not_independently_reviewed",
            "id_name_check": "verified_against_local_active_enterprise_stix_corpus",
            "automatically_generated": False,
        }
        query_payloads.append(payload)
        rationale_rows.append(
            {
                "query_id": query["query_id"], "split": query["split"], "category": query["category"],
                "query": query["query"], "expected_id": technique["id"],
                "expected_name": technique["name"], "mapping_rationale": query["rationale"],
                "curator_confidence": "medium_provisional", "ambiguity_note": query["ambiguity"],
                "source_evidence": "Local fixed Enterprise ATT&CK v19.2 STIX object, description/tactic metadata, and canonical external reference; behavior-to-ID relation is curator-authored and needs independent review.",
                "source_url": technique["reference_url"], "mapping_status": "provisional_not_independently_reviewed",
                "id_name_check": "verified_against_local_active_enterprise_stix_corpus",
            }
        )
        for method in methods:
            ranked = retriever.retrieve(query["query"], top_k=config["top_k"], method=method)
            relevant = {query["expected_id"]}
            metrics = top_metrics(ranked, relevant)
            top_ids = [item["id"] for item in ranked]
            result_rows.append(
                {
                    "query_id": query["query_id"], "split": query["split"], "category": query["category"],
                    "family_id": query["family_id"], "query": query["query"],
                    "expected_ids": query["expected_id"], "expected_names": technique["name"],
                    "method": method, "alpha": 0.5 if method == "hybrid" else "",
                    "rrf_constant": 60 if method == "rrf" else "",
                    "top10_ids": ";".join(top_ids),
                    "top10_names": ";".join(item["name"] for item in ranked),
                    "top10_scores": ";".join(str(item["score"]) for item in ranked),
                    "first_relevant_rank": next((i for i, value in enumerate(top_ids, 1) if value in relevant), ""),
                    **metrics,
                    "mapping_status": payload["mapping_status"],
                }
            )

    details = pd.DataFrame(result_rows)
    aggregate_rows = []
    for split in ("development", "evaluation"):
        for method in methods:
            subset = details[(details["split"] == split) & (details["method"] == method)]
            aggregate_rows.append(
                {
                    "split": split, "method": method, "query_count": int(subset["query_id"].nunique()),
                    **{key: float(subset[key].mean()) for key in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr")},
                }
            )
    aggregate_rows = pd.DataFrame(aggregate_rows)
    category_rows = (
        details.groupby(["split", "category", "method"], as_index=False)
        .agg(query_count=("query_id", "nunique"), recall_at_1=("recall_at_1", "mean"),
             recall_at_3=("recall_at_3", "mean"), recall_at_5=("recall_at_5", "mean"),
             recall_at_10=("recall_at_10", "mean"), mrr=("mrr", "mean"))
    )
    all_ids = set(technique_by_id)
    errors = []
    for row in result_rows:
        candidates = [value for value in row["top10_ids"].split(";") if value]
        rel = row["expected_ids"]
        rank = row["first_relevant_rank"]
        if rank == "":
            reason = "expected exact ID absent from top 10"
        elif rank > 1:
            reason = f"expected exact ID ranked {rank}; higher-ranked candidates are not exact-ID relevant"
        else:
            continue
        errors.append(
            {
                "query_id": row["query_id"], "split": row["split"], "category": row["category"],
                "method": row["method"], "expected_id": rel, "top1_id": candidates[0] if candidates else "",
                "top10_ids": row["top10_ids"], "first_relevant_rank": rank, "error_type": reason,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "benchmark_queries.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in query_payloads), encoding="utf-8"
    )
    for split in ("development", "evaluation"):
        items = [item for item in query_payloads if item["split"] == split]
        (output_dir / f"{split}_queries.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8"
        )
    pd.DataFrame(rationale_rows).to_csv(output_dir / "benchmark_mapping_rationale.csv", index=False)
    for method in methods:
        details[details["method"] == method].to_csv(output_dir / f"{method}_results.csv", index=False)
    aggregate_payload = {
        "status": "EXPLORATORY RESEARCHER-CURATED PROVISIONAL BENCHMARK; NOT INDEPENDENTLY HUMAN VALIDATED",
        "corpus_version": corpus_version,
        "active_technique_count": len(technique_objects),
        "corpus_sha256": actual_hash,
        "embedding_model": config["embedding_model"],
        "embedding_model_revision": config["embedding_model_revision"],
        "query_count": len(query_payloads),
        "development_query_count": 12,
        "evaluation_query_count": 12,
        "family_crossings": len(crossing),
        "query_metrics": result_rows,
        "aggregate_metrics": aggregate_rows.to_dict(orient="records"),
        "per_category_metrics": category_rows.to_dict(orient="records"),
        "parameters_fixed_without_evaluation_tuning": config["retrieval_methods"],
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "semantic_scope": "retrieval ranking quality against provisional exact-ID query mappings; not evidence a technique occurred in any incident",
    }
    (output_dir / "aggregate_metrics.json").write_text(json.dumps(aggregate_payload, indent=2) + "\n", encoding="utf-8")
    category_rows.to_csv(output_dir / "per_category_metrics.csv", index=False)
    pd.DataFrame(errors).to_csv(output_dir / "retrieval_errors.csv", index=False)
    (output_dir / "retrieval_config.json").write_text(
        json.dumps({**config, "actual_corpus_version": corpus_version, "actual_corpus_sha256": actual_hash,
                    "retriever_file_sha256": sha256_file(ROOT / "src/triage/mitre_retrieval.py")}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "benchmark_provenance.md").write_text(
        """# ATT&CK Retrieval Benchmark Provenance

This 24-query benchmark is researcher-curated, not a collection of real alerts or incident records. Query wording is newly written as behavior descriptions; mappings are provisional and not independently reviewed. A script verifies each expected ID and canonical name against the local active Enterprise ATT&CK STIX corpus. The behavior-to-technique mapping is not thereby human-validated. All source links point to canonical MITRE ATT&CK technique pages embedded in the local STIX objects.

The fixed corpus is Enterprise ATT&CK v19.2 (`mitre/enterprise-attack.json`, SHA-256 recorded in `retrieval_config.json`) with 697 active technique objects. The evaluation split contains 12 queries, one per behavior category, and the development split contains a separate query per category. Technique parent families do not cross splits. Parameters were not tuned from either split; the current implementation defaults are fixed in `retrieval_config.json`.

The local v19.2 corpus uses the tactic phase `stealth` for behaviors historically commonly called defense evasion. It is reported as `stealth (legacy defense evasion)` in the benchmark category to avoid silently substituting a taxonomy term.
""", encoding="utf-8"
    )
    (output_dir / "benchmark_limitations.md").write_text(
        """# Benchmark Limitations

- The 24 query-to-ID mappings are curator-authored provisional labels, not independent human ground truth. Independent reviewers and adjudication are required before confirmatory claims.
- Each query has one exact expected ID. The benchmark intentionally gives no credit for broad tactic matches, related sub-techniques, or parent/child IDs unless the exact ID is expected. This can penalize a defensible adjacent mapping and makes ambiguity notes important.
- The query set is small (12 evaluation queries), one item per category; category estimates are single-query descriptions and are highly uncertain.
- Query wording may favor or disadvantage lexical and semantic retrieval. It is not a naturalistic alert/log sample.
- Corpus and embedding model are fixed local versions. Results may change under future ATT&CK releases or encoder revisions.
- Retrieval correctness measures ranking against this provisional mapping only; it does not establish that a technique occurred in an actual incident.
- No user/model test data, official UNSW test labels, Gemini, or external paid API was used.
""", encoding="utf-8"
    )
    error_lines = [
        "# Retrieval Error Analysis",
        "",
        "Errors are exact-ID retrieval failures against provisional researcher-curated mappings. Related techniques and tactic matches receive no credit.",
        "",
    ]
    for split in ("development", "evaluation"):
        split_errors = [e for e in errors if e["split"] == split]
        error_lines.append(f"## {split.title()} — {len(split_errors)} query-method rows with expected ID below rank 1 or absent")
        error_lines.append("")
        for e in split_errors:
            error_lines.append(
                f"- `{e['query_id']}` / {e['method']}: expected {e['expected_id']}; top-1 `{e['top1_id'] or 'no result'}`; {e['error_type']}; top-10 `{e['top10_ids'] or 'empty'}`."
            )
        error_lines.append("")
    error_lines.append("Top-ranked alternatives are not marked wrong as ATT&CK judgments; they are only non-matches under the benchmark's exact-ID rule. Review the rationale and ambiguity columns before interpreting an apparent retrieval error.")
    (output_dir / "retrieval_error_analysis.md").write_text("\n".join(error_lines) + "\n", encoding="utf-8")
    print(f"corpus_version={corpus_version} active_techniques={len(technique_objects)} sha256={actual_hash}")
    print(f"queries={len(query_payloads)} development=12 evaluation=12 family_crossings={len(crossing)}")
    print(aggregate_rows.to_string(index=False))
    print(f"elapsed_seconds={aggregate_payload['elapsed_seconds']}")
    print(f"output={output_dir}")


if __name__ == "__main__":
    main()
