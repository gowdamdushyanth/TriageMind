"""Trace one real UNSW-NB15 test flow through connected local components.

No Gemini client, app module, production database, or .env file is imported.
The output directory and trace database must not already exist.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.risk.abstention import highest_mapping_confidence  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402
from src.triage.network_classifier import (  # noqa: E402
    format_flow_context,
    load_attack_classifier,
    predict_attack_categories,
)


DATA_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL_PATH = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUTPUT_DIR = ROOT / "results/pipeline_trace"
TRACE_JSON = OUTPUT_DIR / "trace.json"
TRACE_DB = OUTPUT_DIR / "pipeline_trace.sqlite"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def add_stage(
    stages: list[dict[str, Any]],
    name: str,
    status: str,
    input_value: Any,
    output_value: Any,
    duration_ms: float | None,
    connected_to_previous: bool,
    connected_input_stages: list[str],
    notes: str = "",
) -> None:
    stages.append(
        {
            "stage": name,
            "status": status,
            "input": json_safe(input_value),
            "output": json_safe(output_value),
            "duration_ms": duration_ms,
            "connected_to_previous": connected_to_previous,
            "connected_input_stages": connected_input_stages,
            "notes": notes,
        }
    )


def main() -> None:
    if OUTPUT_DIR.exists() or TRACE_JSON.exists() or TRACE_DB.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing trace output: {OUTPUT_DIR}"
        )
    if not DATA_PATH.is_file() or not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Required test dataset or saved model is missing: {DATA_PATH}; {MODEL_PATH}"
        )

    print("Loading the official UNSW-NB15 test CSV and saved Random Forest...")
    frame = pd.read_csv(DATA_PATH, low_memory=False)
    if frame.empty:
        raise ValueError("UNSW-NB15 official test CSV has no rows.")
    model = load_attack_classifier(MODEL_PATH)
    source_row = frame.iloc[0].copy()
    test_row_id = int(source_row["id"]) if "id" in source_row else 0
    expected_features = list(model.feature_names_in_)
    input_frame = pd.DataFrame([source_row])
    stages: list[dict[str, Any]] = []

    add_stage(
        stages,
        "01_original_input",
        "EXECUTED",
        {"dataset": str(DATA_PATH.relative_to(ROOT)), "test_row_index": 0},
        {
            "source_row_id": test_row_id,
            "record": source_row.to_dict(),
            "reference_label_for_audit_only": {
                "attack_cat": source_row.get("attack_cat"),
                "label": source_row.get("label"),
                "passed_to_inference": False,
            },
        },
        0.0,
        False,
        [],
        "Real first row of the official test CSV. id/label/attack_cat are excluded by the inference helper.",
    )

    feature_frame = input_frame.drop(
        columns=["id", "label", "attack_cat"], errors="ignore"
    ).loc[:, expected_features]
    transform_start = time.perf_counter()
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(feature_frame)
    transform_ms = (time.perf_counter() - transform_start) * 1000
    transformed_dense = (
        transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    )
    add_stage(
        stages,
        "02_preprocessing",
        "EXECUTED",
        {"input_feature_count": len(expected_features), "feature_names": expected_features},
        {
            "transformed_shape": list(transformed.shape),
            "transformed_values": transformed_dense[0].tolist(),
            "transformer": str(preprocessor),
        },
        transform_ms,
        True,
        ["01_original_input"],
        "The saved sklearn pipeline preprocessor was used; learned transformations come from the saved training fit.",
    )

    classifier = model.named_steps["classifier"]
    classify_start = time.perf_counter()
    probabilities = classifier.predict_proba(transformed)
    predicted_class = classifier.classes_[int(np.argmax(probabilities[0]))]
    classify_ms = (time.perf_counter() - classify_start) * 1000
    app_path_start = time.perf_counter()
    app_result = predict_attack_categories(model, input_frame)
    app_path_ms = (time.perf_counter() - app_path_start) * 1000
    if str(app_result.iloc[0]["predicted_attack_category"]) != str(predicted_class):
        raise AssertionError("Direct pipeline prediction differs from application inference helper.")
    prediction = {
        "predicted_attack_category": str(predicted_class),
        "class_probabilities": {
            str(label): float(score)
            for label, score in zip(classifier.classes_, probabilities[0])
        },
        "model_score_uncalibrated": float(np.max(probabilities[0])),
        "application_helper_prediction_matches": True,
        "application_helper_duration_ms_including_preprocessing": app_path_ms,
    }
    add_stage(
        stages,
        "03_network_attack_classifier",
        "EXECUTED",
        {"transformed_shape": list(transformed.shape)},
        prediction,
        classify_ms,
        True,
        ["02_preprocessing"],
        "Saved RF only; raw probabilities are not calibrated confidence or severity. App helper independently returned the same category.",
    )

    add_stage(
        stages,
        "04_risk_score",
        "NOT_CONNECTED",
        {"available_input": "UNSW network-flow features and predicted attack category"},
        None,
        None,
        False,
        [],
        "The application's risk assessor is log-text based and is used in the separate incident/log workflow. No valid log evidence exists for this flow; no score was fabricated or calculated.",
    )

    flow_start = time.perf_counter()
    flow_context = format_flow_context(
        row=app_result.iloc[0],
        feature_names=expected_features,
        predicted_category=str(app_result.iloc[0]["predicted_attack_category"]),
        model_score=float(app_result.iloc[0]["model_score_uncalibrated"]),
    )
    flow_ms = (time.perf_counter() - flow_start) * 1000
    add_stage(
        stages,
        "05_flow_to_text",
        "EXECUTED",
        {"source_row_id": test_row_id, "classifier_output": prediction},
        {"flow_context": flow_context},
        flow_ms,
        False,
        ["01_original_input", "03_network_attack_classifier"],
        "Same formatter used by app/views/network_flow_view.py. It consumes classifier output and original row; it does not consume the disconnected risk stage.",
    )

    print("Loading the cached local ATT&CK retriever and running semantic retrieval...")
    retriever_load_start = time.perf_counter()
    retriever = MitreRetriever()
    retriever_load_ms = (time.perf_counter() - retriever_load_start) * 1000
    retrieve_start = time.perf_counter()
    candidates = retriever.retrieve(query=flow_context, top_k=5, method="semantic")
    retrieve_ms = (time.perf_counter() - retrieve_start) * 1000
    add_stage(
        stages,
        "06_mitre_attack_retrieval",
        "EXECUTED",
        {"query_source": "05_flow_to_text", "method": "semantic", "top_k": 5},
        {
            "retriever_load_ms": retriever_load_ms,
            "candidate_count": len(candidates),
            "candidates": candidates,
        },
        retrieve_ms,
        True,
        ["05_flow_to_text"],
        "Local Enterprise ATT&CK corpus and cached Sentence-BERT model; retrieval scores are rankings, not probabilities or proof of behavior.",
    )

    verify_start = time.perf_counter()
    id_checks = []
    for candidate in candidates:
        canonical = retriever.technique_ids.get(candidate["id"])
        exists = retriever.verify_technique_id(candidate["id"])
        id_checks.append(
            {
                "id": candidate["id"],
                "exists_in_local_corpus": exists,
                "name_matches_canonical": bool(
                    canonical and canonical["name"] == candidate["name"]
                ),
            }
        )
    verify_ms = (time.perf_counter() - verify_start) * 1000
    add_stage(
        stages,
        "07_identifier_verification",
        "EXECUTED",
        {"candidate_ids": [candidate["id"] for candidate in candidates]},
        {"checks": id_checks, "all_ids_valid": all(item["exists_in_local_corpus"] and item["name_matches_canonical"] for item in id_checks)},
        verify_ms,
        True,
        ["06_mitre_attack_retrieval"],
        "This verifies identifier existence/name against the local corpus only; it does not validate applicability to the flow.",
    )

    add_stage(
        stages,
        "08_evidence_grounding",
        "NOT_CONNECTED",
        {"available": "flow context and retrieved ATT&CK candidates; no generated response"},
        None,
        None,
        False,
        [],
        "No Gemini response was requested. Therefore no generated claims/quotes existed for response-level grounding validation; no stand-in was created.",
    )

    mapping_confidence = highest_mapping_confidence(candidates)
    add_stage(
        stages,
        "09_abstention",
        "NOT_CONNECTED",
        {"retrieved_candidates_have_explicit_mapping_confidence": mapping_confidence is not None},
        {"highest_explicit_mapping_confidence": mapping_confidence, "decision": None},
        0.0,
        False,
        [],
        "The actual abstention helper ignores retrieval scores. No generated mapping confidence was present, so check_abstention was not called and no decision was invented.",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    run_metadata = {
        "trace_type": "real_official_unsw_test_row_component_trace",
        "experiment_classification": "VERIFIED EXPERIMENT for connected local model/retrieval stages; component trace is not a full application integration test",
        "source_row_index": 0,
        "source_row_id": test_row_id,
        "dataset_sha256": sha256(DATA_PATH),
        "saved_model_sha256": sha256(MODEL_PATH),
        "mitre_corpus_version": retriever.corpus_version,
        "platform": platform.platform(),
        "python": sys.version,
        "external_api_calls": 0,
        "gemini_called": False,
        "production_database_accessed": False,
        "stages": stages,
    }
    db_start = time.perf_counter()
    with sqlite3.connect(TRACE_DB) as connection:
        connection.execute(
            "CREATE TABLE trace_steps (stage_order INTEGER PRIMARY KEY, stage TEXT NOT NULL, status TEXT NOT NULL, input_json TEXT NOT NULL, output_json TEXT, duration_ms REAL, connected_to_previous INTEGER NOT NULL, connected_input_stages_json TEXT NOT NULL, notes TEXT NOT NULL)"
        )
        for index, stage in enumerate(stages, start=1):
            connection.execute(
                "INSERT INTO trace_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    index,
                    stage["stage"],
                    stage["status"],
                    json.dumps(stage["input"], ensure_ascii=False),
                    json.dumps(stage["output"], ensure_ascii=False) if stage["output"] is not None else None,
                    stage["duration_ms"],
                    int(stage["connected_to_previous"]),
                    json.dumps(stage["connected_input_stages"]),
                    stage["notes"],
                ),
            )
        persistence_ms = (time.perf_counter() - db_start) * 1000
        add_stage(
            stages,
            "10_experiment_trace_persistence",
            "TRACE_DB_WRITE_OK",
            {"database": str(TRACE_DB.relative_to(ROOT))},
            {"trace_step_rows_persisted": len(stages) + 1, "database_is_application_incident_db": False},
            persistence_ms,
            False,
            [stage["stage"] for stage in stages[:9]],
            "Experiment harness persisted trace metadata only. The app's DatabaseManager was not connected to the network-flow page and was not used.",
        )
        index = len(stages)
        stage = stages[-1]
        connection.execute(
            "INSERT INTO trace_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                index,
                stage["stage"],
                stage["status"],
                json.dumps(stage["input"], ensure_ascii=False),
                json.dumps(stage["output"], ensure_ascii=False),
                stage["duration_ms"],
                int(stage["connected_to_previous"]),
                json.dumps(stage["connected_input_stages"]),
                stage["notes"],
            ),
        )

    run_metadata["stages"] = stages
    TRACE_JSON.write_text(json.dumps(run_metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TRACE COMPLETE")
    print(f"Source test row index/id: 0/{test_row_id}")
    print(f"Classifier prediction: {prediction['predicted_attack_category']} (uncalibrated score {prediction['model_score_uncalibrated']:.6f})")
    print(f"Preprocessing output shape: {transformed.shape}; preprocessing {transform_ms:.3f} ms; classifier {classify_ms:.3f} ms")
    print(f"App inference helper: matching prediction; total {app_path_ms:.3f} ms")
    print(f"MITRE corpus: {retriever.corpus_version}; candidates: {len(candidates)}; retrieval {retrieve_ms:.3f} ms; load/index {retriever_load_ms:.3f} ms")
    print(f"Identifier check all valid: {all(item['exists_in_local_corpus'] and item['name_matches_canonical'] for item in id_checks)}")
    print("Risk, response grounding and abstention: NOT_CONNECTED")
    print("Application incident DB: NOT_CONNECTED; separate trace SQLite rows: 10")
    print(f"Gemini/API calls: 0")
    print(f"Trace JSON: {TRACE_JSON}")
    print(f"Trace SQLite: {TRACE_DB}")


if __name__ == "__main__":
    main()
