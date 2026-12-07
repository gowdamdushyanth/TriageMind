"""Five-repeat local benchmark of connected TriageMind components.

Gemini is never called. Real-flow timings use one official UNSW-NB15 test row.
Risk, response-validation, abstention, and offline incident-path timings use
explicitly synthetic fixtures; the response fixture is marked as a stand-in.
All database writes use a new SQLite file in the benchmark output directory.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_system import ProcessRssSampler, hardware_info, installed_versions  # noqa: E402
from src.ai.gemini_response import parse_and_validate_response  # noqa: E402
from src.database.db_manager import DatabaseManager  # noqa: E402
from src.risk.abstention import check_abstention, highest_mapping_confidence  # noqa: E402
from src.risk.risk_assessment import assess_risk_components  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402
from src.triage.network_classifier import (  # noqa: E402
    format_flow_context,
    load_attack_classifier,
    predict_attack_categories,
)
from src.triage.parser import LogTriageParser  # noqa: E402

OUTPUT_DIR = ROOT / "results/efficiency_benchmark_v1"
FLOW_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
SYNTHETIC_LOG_PATH = ROOT / "data/benchmark/triagemind_microbenchmark_fixture.log"
MODEL_PATH = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
ATTACK_PATH = ROOT / "mitre/enterprise-attack.json"
REPETITIONS = 5
WARMUPS = 1
CONFIDENCE_THRESHOLD = 0.70
STAND_IN_MARKER = "STORED STAND-IN – NOT LIVE EXECUTION"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def timed_setup(operation) -> tuple[object, dict]:
    rss = ProcessRssSampler()
    rss.start()
    cpu_start = time.process_time()
    start = time.perf_counter()
    result = operation()
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu_start
    memory = rss.finish()
    return result, {
        "wall_seconds": elapsed,
        "cpu_seconds": cpu,
        "rss": memory,
        "loading_included_in_component_repetitions": False,
    }


def measure_one(stage: str, operation, repetitions: int, warmups: int, input_kind: str) -> list[dict]:
    for _ in range(warmups):
        operation()
    rows = []
    for repetition in range(1, repetitions + 1):
        sampler = ProcessRssSampler()
        sampler.start()
        tracemalloc.start()
        tracemalloc.reset_peak()
        cpu_start = time.process_time()
        start = time.perf_counter()
        result = operation()
        wall = time.perf_counter() - start
        cpu = time.process_time() - cpu_start
        _, python_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss = sampler.finish()
        rows.append(
            {
                "stage": stage,
                "repetition": repetition,
                "input_kind": input_kind,
                "warmups_not_included": warmups,
                "wall_seconds": wall,
                "cpu_seconds": cpu,
                "cpu_percent_of_one_logical_core": 100.0 * cpu / wall if wall else 0.0,
                "tracemalloc_peak_bytes": int(python_peak),
                "process_rss_baseline_bytes": rss["baseline_bytes"],
                "process_rss_peak_bytes_sampled": rss["peak_bytes"],
                "process_rss_peak_delta_bytes_sampled": rss["peak_delta_bytes"],
                "process_rss_sampling_method": rss["method"],
                "output_check": json.dumps(result, ensure_ascii=False, default=str)[:500],
            }
        )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    fields = [
        "wall_seconds",
        "cpu_seconds",
        "cpu_percent_of_one_logical_core",
        "tracemalloc_peak_bytes",
        "process_rss_peak_delta_bytes_sampled",
    ]
    summaries = []
    for stage, subset in frame.groupby("stage", sort=False):
        item = {"stage": stage, "repetitions": int(len(subset))}
        for field in fields:
            values = pd.to_numeric(subset[field], errors="coerce").dropna().tolist()
            item[f"{field}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{field}_stddev"] = float(statistics.stdev(values)) if len(values) > 1 else 0.0 if values else None
            item[f"{field}_min"] = float(min(values)) if values else None
            item[f"{field}_max"] = float(max(values)) if values else None
        item["process_rss_sampling_method"] = str(subset["process_rss_sampling_method"].iloc[0])
        summaries.append(item)
    return summaries


def main() -> None:
    started_utc = datetime.now(timezone.utc).isoformat()
    benchmark_started = time.perf_counter()
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark output: {OUTPUT_DIR}")
    for required in (FLOW_PATH, SYNTHETIC_LOG_PATH, MODEL_PATH, ATTACK_PATH):
        if not required.is_file():
            raise FileNotFoundError(required)

    logs = SYNTHETIC_LOG_PATH.read_text(encoding="utf-8", errors="replace")
    flow = pd.read_csv(FLOW_PATH, nrows=1, low_memory=False)
    if flow.empty:
        raise ValueError("The official UNSW test CSV has no first row.")
    flow_row_id = int(flow.iloc[0]["id"])

    print("Loading saved classifier and local semantic retriever (setup measured separately)...")
    model, classifier_setup = timed_setup(load_attack_classifier)
    retriever, retriever_setup = timed_setup(MitreRetriever)
    flow_result = predict_attack_categories(model, flow)
    feature_names = list(model.feature_names_in_)
    flow_context = format_flow_context(
        row=flow_result.iloc[0],
        feature_names=feature_names,
        predicted_category=str(flow_result.iloc[0]["predicted_attack_category"]),
        model_score=float(flow_result.iloc[0]["model_score_uncalibrated"]),
    )
    candidates = retriever.retrieve(flow_context, top_k=5, method="semantic")
    if not candidates:
        raise RuntimeError("The real-flow benchmark query returned no local ATT&CK candidates.")
    candidate_by_id = {item["id"]: item for item in candidates}
    candidate = candidates[0]
    quote = next(
        line for line in flow_context.splitlines()
        if any(line.startswith(f"{feature}:") for feature in feature_names)
    )

    stand_in = {
        "severity": "Informational",
        "confidence_score": 0.50,
        "summary": f"{STAND_IN_MARKER}. Synthetic validator payload only.",
        "observed_evidence": [quote],
        "ai_hypotheses": [f"{STAND_IN_MARKER}; no attack conclusion is asserted."],
        "mitre_mappings": [
            {
                "technique_id": candidate["id"],
                "technique_name": candidate["name"],
                "evidence": quote,
                "confidence": 0.55,
            }
        ],
        "recommended_actions": ["No action; timing fixture only."],
        "limitations": [
            "This is not a Gemini response. The quoted feature is literal source text but does not establish technique applicability."
        ],
    }
    stand_in_text = json.dumps(stand_in, ensure_ascii=False)
    mapping_confidence_fixture = [{"confidence": 0.55}]

    synthetic_report = LogTriageParser.analyze_offline(
        title="Synthetic microbenchmark fixture",
        category="Benchmark only",
        log_source="Existing synthetic project fixture",
        logs=logs,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    database = DatabaseManager(db_path=OUTPUT_DIR / "benchmark.sqlite3")
    rows: list[dict] = []

    def classifier_operation():
        result = predict_attack_categories(model, flow)
        return {
            "row_id": flow_row_id,
            "prediction": str(result.iloc[0]["predicted_attack_category"]),
            "raw_score": float(result.iloc[0]["model_score_uncalibrated"]),
        }

    def risk_operation():
        result = assess_risk_components(
            logs=logs,
            severity=synthetic_report.severity,
            confidence=synthetic_report.confidence_score,
            category=synthetic_report.category,
        )
        return {"provisional_score": result.result.score, "provisional_band": result.result.severity}

    def retrieval_operation():
        result = retriever.retrieve(flow_context, top_k=5, method="semantic")
        return {"candidate_ids": [item["id"] for item in result]}

    def identifier_operation():
        return {
            "verified": [retriever.verify_technique_id(item["id"]) for item in candidates],
            "candidate_count": len(candidates),
        }

    def validator_operation():
        result = parse_and_validate_response(
            stand_in_text,
            logs=flow_context,
            retrieved_by_id=candidate_by_id,
        )
        return {"validation_accepted": True, "stand_in_marker": STAND_IN_MARKER, "mappings": len(result["mitre_mappings"])}

    def abstention_operation():
        confidence = highest_mapping_confidence(mapping_confidence_fixture)
        result = check_abstention(confidence, threshold=CONFIDENCE_THRESHOLD)
        return {
            "confidence_is_synthetic_stand_in": confidence,
            "threshold": result.threshold,
            "review_required": result.review_required,
        }

    def database_operation():
        report = copy.copy(synthetic_report)
        report.incident_id = f"BENCHMARK-SYNTH-{uuid.uuid4().hex}"
        saved = database.save_incident(report)
        loaded = database.get_incident_by_id(report.incident_id) if saved else None
        return {"saved": bool(saved), "read_back": bool(loaded), "synthetic": True}

    def connected_flow_operation():
        result = predict_attack_categories(model, flow)
        context = format_flow_context(
            row=result.iloc[0],
            feature_names=feature_names,
            predicted_category=str(result.iloc[0]["predicted_attack_category"]),
            model_score=float(result.iloc[0]["model_score_uncalibrated"]),
        )
        retrieved = retriever.retrieve(context, top_k=5, method="semantic")
        return {
            "row_id": flow_row_id,
            "prediction": str(result.iloc[0]["predicted_attack_category"]),
            "candidate_ids": [item["id"] for item in retrieved],
            "gemini_called": False,
        }

    def connected_offline_log_operation():
        report = LogTriageParser.analyze_offline(
            title="Synthetic microbenchmark fixture",
            category="Benchmark only",
            log_source="Existing synthetic project fixture",
            logs=logs,
        )
        explicit_confidence = highest_mapping_confidence(report.mitre_mappings)
        abstention = (
            check_abstention(explicit_confidence, CONFIDENCE_THRESHOLD)
            if explicit_confidence is not None else None
        )
        report.incident_id = f"BENCHMARK-OFFLINE-{uuid.uuid4().hex}"
        saved = database.save_incident(report)
        loaded = database.get_incident_by_id(report.incident_id) if saved else None
        risk = assess_risk_components(
            logs=logs,
            severity=report.severity,
            confidence=report.confidence_score,
            category=report.category,
        )
        return {
            "saved_and_read_back": bool(saved and loaded),
            "risk_provisional": True,
            "risk_score": risk.result.score,
            "abstention_decision": None if abstention is None else abstention.review_required,
            "abstention_reason": "offline parser mappings have no explicit confidence" if abstention is None else "explicit confidence present",
            "synthetic_fixture": True,
        }

    measurements = [
        ("classifier_inference_real_test_row", classifier_operation, "real official test row; saved model already loaded"),
        ("risk_scoring_synthetic_log", risk_operation, "existing synthetic benchmark log; heuristic score not validated"),
        ("semantic_mitre_retrieval_real_flow_context", retrieval_operation, "real test-row flow text; local corpus; retriever already loaded"),
        ("technique_identifier_verification_real_candidates", identifier_operation, "IDs returned by local retrieval; corpus membership only"),
        ("response_validator_synthetic_stand_in", validator_operation, "synthetic response fixture; STAND-IN, no Gemini execution"),
        ("abstention_synthetic_stand_in", abstention_operation, "synthetic mapping confidence; not calibrated model output"),
        ("sqlite_save_read_synthetic_report", database_operation, "synthetic offline report; experiment-only SQLite"),
        ("combined_flow_classifier_format_retrieval", connected_flow_operation, "real official test row; connected local path; model/retriever loads excluded"),
        ("combined_offline_parse_abstain_save_risk", connected_offline_log_operation, "synthetic log; offline app path; experiment-only SQLite; no Gemini"),
    ]
    print(f"Running {REPETITIONS} measured repetitions per stage ({WARMUPS} warmup each)...")
    for stage, operation, input_kind in measurements:
        rows.extend(measure_one(stage, operation, REPETITIONS, WARMUPS, input_kind))

    raw_path = OUTPUT_DIR / "raw_repetitions.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary_path = OUTPUT_DIR / "summary_statistics.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)

    (OUTPUT_DIR / "validator_fixture.json").write_text(
        json.dumps(
            {
                "label": STAND_IN_MARKER,
                "not_a_live_gemini_response": True,
                "response_fixture": stand_in,
                "exact_quote_source": "real flow_context from the selected UNSW official test row",
                "semantic_support_validated": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = {
        "benchmark": "triagemind_local_components_efficiency_v1",
        "status": "VERIFIED COMPONENT BENCHMARK; not a full application performance test",
        "started_utc": started_utc,
        "elapsed_seconds": round(time.perf_counter() - benchmark_started, 3),
        "hardware": hardware_info(),
        "software": {"python": sys.version, "platform": platform.platform(), "packages": installed_versions()},
        "repetitions_per_stage": REPETITIONS,
        "warmups_per_stage": WARMUPS,
        "every_repetition_saved": True,
        "load_setup_measurements": {
            "classifier_model_load": classifier_setup,
            "semantic_retriever_model_load_and_index_build": retriever_setup,
            "loads_included_in_component_repetition_times": False,
        },
        "inputs": {
            "flow_csv": {
                "path": str(FLOW_PATH.relative_to(ROOT)),
                "sha256": sha256(FLOW_PATH),
                "selected_row_index": 0,
                "selected_row_id": flow_row_id,
                "inference_excludes_id_label_attack_category": True,
            },
            "synthetic_log_fixture": {
                "path": str(SYNTHETIC_LOG_PATH.relative_to(ROOT)),
                "sha256": sha256(SYNTHETIC_LOG_PATH),
                "bytes": SYNTHETIC_LOG_PATH.stat().st_size,
                "is_synthetic": True,
            },
            "model": {"path": str(MODEL_PATH.relative_to(ROOT)), "sha256": sha256(MODEL_PATH)},
            "attack_corpus": {"path": str(ATTACK_PATH.relative_to(ROOT)), "sha256": sha256(ATTACK_PATH)},
            "database": {
                "path": str((OUTPUT_DIR / "benchmark.sqlite3").relative_to(ROOT)),
                "application_production_database_used": False,
                "database_operations_included_in_two_db_stages": True,
            },
        },
        "gemini_api_called": False,
        "response_grounding_limit": "Only schema, retrieved-ID/name membership, and literal quote containment are timed. The validator does not establish natural-language entailment; the response is a labelled synthetic stand-in.",
        "memory_measurement": "Per-repetition process RSS sampled using the existing psutil/Windows PSAPI helper, plus per-repetition tracemalloc peak; sampling may miss short native-allocation peaks.",
        "cpu_measurement": "time.process_time per repetition; CPU percent is relative to one logical core and may exceed 100% when native code uses multiple threads.",
        "combined_pipeline_scope": {
            "real_flow_path": "predict_attack_categories -> format_flow_context -> semantic MitreRetriever.retrieve; database/risk/Gemini/abstention are not part of this path.",
            "offline_log_path": "LogTriageParser.analyze_offline -> optional explicit-confidence abstention (none expected) -> experiment SQLite save/read -> provisional risk assessor; synthetic fixture only.",
            "streamlit_browser_rendering_tested": False,
            "full_gemini_end_to_end_tested": False,
        },
        "measurements": summary,
        "artifacts": [str(path.relative_to(ROOT)) for path in sorted(OUTPUT_DIR.iterdir()) if path.is_file()],
        "limitations": [
            "Risk, response-validator, abstention, SQLite, and offline combined timings use an existing synthetic fixture and must not be interpreted as incident evidence or severity validation.",
            "The stand-in response is not generated by Gemini and is not a measured Gemini latency.",
            "The local flow retrieval score is a ranking, not a probability or proof of a technique.",
            "Model/retriever loading is measured separately and excluded from repeated component latencies.",
            "Single-row component latency does not estimate Streamlit rendering, concurrent load, network latency, or production capacity.",
        ],
    }
    (OUTPUT_DIR / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("EFFICIENCY BENCHMARK COMPLETE")
    print(f"Stages: {len(summary)}; repetitions each: {REPETITIONS}; warmups each: {WARMUPS}")
    for item in summary:
        print(
            f"{item['stage']}: mean={item['wall_seconds_mean']:.6f}s "
            f"sd={item['wall_seconds_stddev']:.6f}s "
            f"min={item['wall_seconds_min']:.6f}s max={item['wall_seconds_max']:.6f}s"
        )
    print(f"Classifier load setup: {classifier_setup['wall_seconds']:.3f}s")
    print(f"Retriever load/index setup: {retriever_setup['wall_seconds']:.3f}s")
    print("Gemini API calls: 0")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
