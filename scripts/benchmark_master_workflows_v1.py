"""Repeated offline benchmark of TriageMind components and connected journeys."""

from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
import uuid
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from benchmark_system import (  # noqa: E402
    ProcessRssSampler,
    hardware_info,
    installed_versions,
    sha256_file,
)
from src.ai.grounding_verifier_v2 import (  # noqa: E402
    is_high_impact_action,
    verify_grounded_response_v2,
)
from src.database.db_manager import DatabaseManager  # noqa: E402
from src.risk.abstention import check_abstention  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402
from src.triage.network_classifier import (  # noqa: E402
    format_flow_context,
    load_attack_classifier,
    predict_attack_categories,
    verify_flow_candidates,
)
from src.triage.parser import LogTriageParser  # noqa: E402

OUTPUT = ROOT / "results/performance_master_v1"
FLOW_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL_PATH = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
ATTACK_PATH = ROOT / "mitre/enterprise-attack.json"
REPETITIONS = 30
WARMUPS = 1
THRESHOLD = 0.70
SYNTHETIC_LOG = (
    "2026-01-02T12:00:00Z host=ws-01 process=powershell.exe "
    "user=analyst event=process_start"
)


def available_ram_bytes() -> int:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        kernel = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
        return int(state.ullAvailPhys)
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except (ImportError, OSError) as error:
        raise RuntimeError("Could not safely query available physical RAM.") from error


def timed_setup(operation):
    sampler = ProcessRssSampler()
    sampler.start()
    cpu_start = time.process_time()
    started = time.perf_counter()
    value = operation()
    wall = time.perf_counter() - started
    cpu = time.process_time() - cpu_start
    rss = sampler.finish()
    return value, {
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "rss": rss,
    }


def make_mock_payload(log_ref: str, candidate: dict) -> dict:
    return {
        "severity": "Informational",
        "confidence_score": 0.50,
        "summary_claims": [{
            "text": "The source line contains process=powershell.exe.",
            "evidence_refs": [log_ref],
        }],
        "observed_facts": [{
            "text": "process=powershell.exe",
            "evidence_refs": [log_ref],
        }],
        "hypotheses": [{
            "text": "This process may warrant review.",
            "uncertainty": "Only one synthetic log line is provided.",
            "evidence_refs": [log_ref],
        }],
        "mitre_mappings": [{
            "candidate_ref": candidate["ref"],
            "technique_id": candidate["technique_id"],
            "technique_name": candidate["name"],
            "evidence_refs": [log_ref],
            "confidence": 0.61,
        }],
        "recommended_actions": [{
            "text": "Review the process ancestry in endpoint telemetry.",
            "evidence_refs": [log_ref],
        }],
        "limitations": [
            "Deterministic mocked output for offline performance measurement only."
        ],
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    available_ram = available_ram_bytes()
    if available_ram < 2 * 1024**3:
        raise MemoryError(
            f"Offline benchmark requires at least 2 GiB available RAM for saved "
            f"classifier/retriever setup; current available={available_ram} bytes."
        )
    for required in (FLOW_PATH, MODEL_PATH, ATTACK_PATH):
        if not required.is_file():
            raise FileNotFoundError(required)

    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flow = pd.read_csv(FLOW_PATH, nrows=1, low_memory=False)
    if flow.empty:
        raise ValueError("The UNSW test input row is unavailable.")
    if len([c for c in flow.columns if c not in {"id", "label", "attack_cat"}]) != 42:
        raise ValueError("Input schema does not contain 42 non-target predictors.")
    model, classifier_setup = timed_setup(load_attack_classifier)
    retriever, retriever_setup = timed_setup(MitreRetriever)
    feature_names = list(model.feature_names_in_)
    classification = predict_attack_categories(model, flow)
    flow_context = format_flow_context(
        classification.iloc[0],
        feature_names,
        str(classification.iloc[0]["predicted_attack_category"]),
        float(classification.iloc[0]["model_score_uncalibrated"]),
    )
    log_report = LogTriageParser.analyze_offline(
        title="Synthetic performance fixture",
        category="Benchmark only",
        log_source="Synthetic",
        logs=SYNTHETIC_LOG,
    )
    initial_candidates = retriever.retrieve(
        SYNTHETIC_LOG, top_k=5, method="keyword"
    )
    if not initial_candidates:
        raise RuntimeError("Synthetic log did not produce a keyword candidate for the fixture.")
    log_evidence = [{"ref": "LOG-L000001", "text": SYNTHETIC_LOG}]
    retrieved_for_verifier = [
        {
            "ref": f"ATTACK-CAND-{index:03d}",
            "technique_id": item["id"],
            "name": item["name"],
        }
        for index, item in enumerate(initial_candidates, start=1)
    ]
    mock_payload = make_mock_payload("LOG-L000001", retrieved_for_verifier[0])
    local_ids = set(retriever.technique_ids)
    mock_verification = verify_grounded_response_v2(
        mock_payload,
        log_evidence=log_evidence,
        retrieved_candidates=retrieved_for_verifier,
        local_corpus_ids=local_ids,
    )
    if mock_verification["status"] != "REVIEW_REQUIRED":
        raise RuntimeError(
            "The offline mock must remain review-required; got "
            + mock_verification["status"]
        )

    OUTPUT.mkdir(parents=True, exist_ok=False)
    database = DatabaseManager(db_path=OUTPUT / "benchmark.sqlite3")
    raw_rows: list[dict] = []

    def measure(name: str, operation, input_kind: str) -> None:
        for _ in range(WARMUPS):
            operation()
        for repetition in range(1, REPETITIONS + 1):
            sampler = ProcessRssSampler()
            sampler.start()
            tracemalloc.start()
            tracemalloc.reset_peak()
            cpu_start = time.process_time()
            wall_start = time.perf_counter()
            output = operation()
            wall = time.perf_counter() - wall_start
            cpu = time.process_time() - cpu_start
            _, python_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss = sampler.finish()
            raw_rows.append({
                "stage": name,
                "repetition": repetition,
                "input_kind": input_kind,
                "wall_seconds": wall,
                "cpu_seconds": cpu,
                "cpu_percent_one_logical_core": 100.0 * cpu / wall if wall else 0.0,
                "python_allocation_peak_bytes": int(python_peak),
                "process_rss_baseline_bytes": rss["baseline_bytes"],
                "process_rss_peak_bytes_sampled": rss["peak_bytes"],
                "process_rss_peak_delta_bytes_sampled": rss["peak_delta_bytes"],
                "process_rss_sampling_method": rss["method"],
                "output_check": json.dumps(output, default=str, ensure_ascii=False)[:500],
            })

    def parser_operation():
        report = LogTriageParser.analyze_offline(
            "Synthetic performance fixture", "Benchmark only", "Synthetic", SYNTHETIC_LOG
        )
        return {"parsed": bool(report.incident_id), "demo_mode": report.is_demo_mode}

    def classifier_operation():
        prediction = predict_attack_categories(model, flow)
        return {
            "prediction": str(prediction.iloc[0]["predicted_attack_category"]),
            "score": float(prediction.iloc[0]["model_score_uncalibrated"]),
        }

    def retrieve(method: str):
        return retriever.retrieve(flow_context, top_k=5, method=method)

    retrieval_methods = {
        "keyword_retrieval": "keyword",
        "semantic_retrieval": "semantic",
        "weighted_hybrid_retrieval": "hybrid",
        "rrf_retrieval": "rrf",
    }

    def candidate_verification_operation():
        candidates = retrieve("keyword")
        verified, rejected = verify_flow_candidates(
            candidates, retriever.verify_technique_id
        )
        return {
            "verified_count": len(verified),
            "rejected_count": len(rejected),
            "verified_ids": [item["id"] for item in verified],
        }

    def verifier_operation():
        return verify_grounded_response_v2(
            mock_payload,
            log_evidence=log_evidence,
            retrieved_candidates=retrieved_for_verifier,
            local_corpus_ids=local_ids,
        )

    def abstention_operation():
        decision = check_abstention(0.61, threshold=THRESHOLD)
        return {
            "review_required": decision.review_required,
            "threshold": decision.threshold,
            "score_is_synthetic_stand_in": True,
        }

    def database_operation():
        import copy

        report = copy.copy(log_report)
        report.incident_id = f"BENCHMARK-{uuid.uuid4().hex}"
        report.limitations = list(report.limitations) + ["Synthetic benchmark record."]
        saved = database.save_incident(report)
        loaded = database.get_incident_by_id(report.incident_id)
        return {"saved": bool(saved), "read_back": bool(loaded)}

    def full_incident_operation():
        report = LogTriageParser.analyze_offline(
            "Synthetic performance fixture", "Benchmark only", "Synthetic", SYNTHETIC_LOG
        )
        candidates = retriever.retrieve(SYNTHETIC_LOG, top_k=5, method="keyword")
        candidate_refs = [
            {"ref": f"ATTACK-CAND-{i:03d}", "technique_id": c["id"], "name": c["name"]}
            for i, c in enumerate(candidates, start=1)
        ]
        payload = make_mock_payload("LOG-L000001", candidate_refs[0])
        verification = verify_grounded_response_v2(
            payload,
            log_evidence=log_evidence,
            retrieved_candidates=candidate_refs,
            local_corpus_ids=local_ids,
        )
        high_impact = is_high_impact_action(
            payload["recommended_actions"][0]["text"]
        )
        abstention = check_abstention(0.61, threshold=THRESHOLD)
        review_required = (
            verification["status"] != "ACCEPTED"
            or abstention.review_required
            or high_impact
        )
        report.limitations = list(report.limitations) + [
            "Mocked output; verifier status="
            + verification["status"]
            + "; human review required."
        ]
        report.incident_id = f"BENCHMARK-FULL-{uuid.uuid4().hex}"
        saved = database.save_incident(report)
        loaded = database.get_incident_by_id(report.incident_id)
        return {
            "parser": True,
            "ioc_extraction": True,
            "local_keyword_retrieval": len(candidates),
            "mock_generation": True,
            "verification": verification["status"],
            "recommendation_proportionality_flagged": high_impact,
            "abstention_review_required": abstention.review_required,
            "analyst_review_required": review_required,
            "temporary_database_round_trip": bool(saved and loaded),
            "gemini_called": False,
        }

    def full_flow_operation():
        prediction = predict_attack_categories(model, flow)
        context = format_flow_context(
            prediction.iloc[0],
            feature_names,
            str(prediction.iloc[0]["predicted_attack_category"]),
            float(prediction.iloc[0]["model_score_uncalibrated"]),
        )
        candidates = retriever.retrieve(context, top_k=5, method="keyword")
        verified, rejected = verify_flow_candidates(
            candidates, retriever.verify_technique_id
        )
        return {
            "classified": True,
            "formatted": "not severity" in context.lower(),
            "candidate_ids": [item["id"] for item in verified],
            "rejected_candidates": len(rejected),
            "output_label": "contextual candidates; relevance unverified",
            "severity_assigned": False,
        }

    stages = [
        ("parser_latency", parser_operation, "synthetic log; deterministic offline parser"),
        ("ioc_extraction_latency", lambda: LogTriageParser.extract_iocs(SYNTHETIC_LOG).__dict__, "synthetic log"),
        ("classifier_inference_latency", classifier_operation, "one official UNSW test flow; saved model warm"),
    ]
    stages += [
        (f"{label}_latency", lambda method=method: {
            "candidate_ids": [item["id"] for item in retrieve(method)]
        }, "one flow-derived context; local corpus and warmed encoder")
        for label, method in retrieval_methods.items()
    ]
    stages += [
        ("candidate_verification_latency", candidate_verification_operation, "local retrieval candidates"),
        ("grounding_verifier_latency", verifier_operation, "deterministic mocked response; no semantic claim"),
        ("abstention_latency", abstention_operation, "synthetic mapping confidence stand-in"),
        ("temporary_database_persistence_latency", database_operation, "synthetic report; temporary SQLite"),
        ("complete_offline_incident_workflow_latency", full_incident_operation, "synthetic log; mocked generation; temporary SQLite"),
        ("complete_network_flow_workflow_latency", full_flow_operation, "one official UNSW test flow; local keyword retrieval"),
    ]
    for name, operation, input_kind in stages:
        print(f"Benchmarking {name} ({REPETITIONS} repetitions)...", flush=True)
        measure(name, operation, input_kind)

    with (OUTPUT / "raw_repetitions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)

    measurements = []
    grouped: dict[str, list[dict]] = {}
    for row in raw_rows:
        grouped.setdefault(row["stage"], []).append(row)
    for name, rows in grouped.items():
        walls = [float(row["wall_seconds"]) for row in rows]
        cpu = [float(row["cpu_seconds"]) for row in rows]
        rss = [
            int(row["process_rss_peak_delta_bytes_sampled"])
            for row in rows
            if row["process_rss_peak_delta_bytes_sampled"] is not None
        ]
        py = [int(row["python_allocation_peak_bytes"]) for row in rows]
        measurements.append({
            "stage": name,
            "repetitions": len(rows),
            "warmups": WARMUPS,
            "median_seconds": float(statistics.median(walls)),
            "mean_seconds": float(statistics.mean(walls)),
            "stddev_seconds": float(statistics.stdev(walls)),
            "empirical_p95_seconds": float(np.percentile(walls, 95)),
            "min_seconds": float(min(walls)),
            "max_seconds": float(max(walls)),
            "mean_cpu_seconds": float(statistics.mean(cpu)),
            "max_sampled_process_rss_delta_bytes": max(rss) if rss else None,
            "max_python_allocation_peak_bytes": max(py) if py else None,
        })
    pd.DataFrame(measurements).to_csv(OUTPUT / "summary_statistics.csv", index=False)
    report = {
        "benchmark": "triagemind_master_connected_workflows_v1",
        "status": "COMPLETED_OFFLINE_DESCRIPTIVE_BENCHMARK",
        "started_utc": started_utc,
        "hardware": hardware_info(),
        "available_ram_before_setup_bytes": available_ram,
        "available_ram_after_run_bytes": available_ram_bytes(),
        "software": {"python": sys.version, "platform": platform.platform(), "packages": installed_versions()},
        "repetitions_per_stage": REPETITIONS,
        "warmups_per_stage": WARMUPS,
        "cold_start_setup": {
            "saved_classifier_load": classifier_setup,
            "sentence_bert_retriever_and_index_setup": retriever_setup,
            "setup_excluded_from_steady_state_measurements": True,
        },
        "inputs": {
            "flow_csv": {
                "path": str(FLOW_PATH.relative_to(ROOT)),
                "sha256": sha256_file(FLOW_PATH),
                "first_row_only": True,
                "id_label_and_attack_cat_excluded_from_inference": True,
            },
            "model": {"path": str(MODEL_PATH.relative_to(ROOT)), "sha256": sha256_file(MODEL_PATH)},
            "attack_corpus": {
                "path": str(ATTACK_PATH.relative_to(ROOT)),
                "sha256": sha256_file(ATTACK_PATH),
                "version": retriever.corpus_version,
                "active_technique_count": len(retriever.techniques),
            },
            "log": {"content": SYNTHETIC_LOG, "synthetic": True},
        },
        "mock_generation": {
            "used_for_timing_only": True,
            "status": mock_verification["status"],
            "user_facing_acceptance": mock_verification["user_facing_accepted"],
            "semantic_entailment_verified": mock_verification["semantic_entailment_verified"],
            "real_gemini_calls": 0,
        },
        "temporary_database": {
            "path": str((OUTPUT / "benchmark.sqlite3").relative_to(ROOT)),
            "production_database_used": False,
        },
        "measurements": measurements,
        "memory_method": "Sampled process working set plus tracemalloc Python allocation peak; neither captures every native transient peak.",
        "limitations": [
            "Thirty repetitions support descriptive sample quantiles only; this is not a production p95 service-level estimate.",
            "Single-row classifier and one synthetic log do not represent varied production workload or concurrency.",
            "The complete incident path uses a deterministic mocked generation; it is not Gemini latency or response-quality evidence.",
            "The existing concurrent SQLite benchmark is a separate synthetic thread-pool test, not a representative Streamlit load test.",
            "Retrieval rankings and mock confidence are not probabilities, semantic truth, severity, or independent labels.",
            "Cold-start values depend on this machine and local model cache."
        ],
    }
    (OUTPUT / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Completed {len(measurements)} stages x {REPETITIONS} repetitions.")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
