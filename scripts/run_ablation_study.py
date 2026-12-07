"""Validate A1-A5 readiness and run only the honest local flow subset.

This runner does not call Gemini. It can execute the saved-model flow-classifier
component on the locked official UNSW test set. The A1 and A2 flow classifier is
the same model and receives the same rows, so those classification metrics are
identical by construction; this does not estimate retrieval or RAG benefit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/ablation_runner_v1.json"
sys.path.insert(0, str(ROOT))


REQUIRED_ARM_IDS = {"A1", "A2", "A3", "A4", "A5"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_validate_matrix(path: Path) -> dict:
    matrix = json.loads(path.read_text(encoding="utf-8"))
    arms = matrix.get("arms", [])
    ids = [arm.get("id") for arm in arms]
    if set(ids) != REQUIRED_ARM_IDS or len(ids) != len(REQUIRED_ARM_IDS):
        raise ValueError(f"Ablation matrix must define exactly A1-A5; found {ids}.")
    flow_contract = matrix.get("shared_evaluation_contracts", {}).get("network_flow", {})
    required_flow = {"dataset", "training_csv", "test_csv", "target", "excluded_columns", "split_policy", "metrics"}
    if required_flow - set(flow_contract):
        raise ValueError(f"Network-flow evaluation contract is incomplete: {sorted(required_flow - set(flow_contract))}")
    if flow_contract["dataset"] != "UNSW-NB15" or flow_contract["target"] != "attack_cat":
        raise ValueError("A2 runner supports only the configured UNSW-NB15 attack_cat task.")
    a1 = next(arm for arm in arms if arm["id"] == "A1")
    a2 = next(arm for arm in arms if arm["id"] == "A2")
    def normalize_classifier_name(arm: dict) -> str:
        value = str(arm["structured_flow_path"].get("classifier", "")).strip().casefold()
        return value.removeprefix("same ").strip()

    if normalize_classifier_name(a1) != normalize_classifier_name(a2):
        raise ValueError("A1/A2 flow comparison must reuse the identical classifier.")
    if matrix.get("fair_comparison_rules") is None:
        raise ValueError("Ablation matrix must include fair-comparison rules.")
    return matrix


def readiness_status(matrix: dict, template_path: Path) -> dict[str, dict]:
    retrieval = pd.read_csv(template_path, dtype=str, keep_default_na=False)
    eligible_retrieval = retrieval[
        retrieval.get("query_or_behavior", pd.Series(dtype=str)).astype(str).str.strip().ne("")
        & retrieval.get("adjudicated_acceptable_ids", pd.Series(dtype=str)).astype(str).str.strip().ne("")
        & retrieval.get("annotation_status", pd.Series(dtype=str)).astype(str).str.strip().str.lower().eq("adjudicated")
    ] if len(retrieval) else retrieval
    return {
        "A1": {
            "status": "PARTIALLY_EXECUTABLE",
            "available_component": "UNSW flow classifier metrics only",
            "blocked_components": [
                "flow retrieval requires reviewed technique labels for the flow-derived queries",
                "incident-log RAG evaluation requires authorized archived generations and human grounding annotations",
                "no paid/external Gemini calls are enabled",
            ],
        },
        "A2": {
            "status": "EXECUTABLE",
            "available_component": "saved UNSW attack-category classifier on the official test split",
            "comparison_note": "A1 uses the same classifier; retrieval does not alter attack-category predictions in the current architecture.",
        },
        "A3": {
            "status": "BLOCKED",
            "eligible_adjudicated_queries": int(len(eligible_retrieval)),
            "required_adjudicated_queries": matrix["shared_evaluation_contracts"]["retrieval"]["minimum_adjudicated_queries"],
            "blocked_components": ["reviewed development/test scenario families and adjudicated acceptable IDs are not available"],
        },
        "A4": {
            "status": "BLOCKED",
            "blocked_components": ["requires identical archived incident inputs and Gemini generation outputs", "API calls are disabled pending approval"],
        },
        "A5": {
            "status": "BLOCKED",
            "blocked_components": ["requires paired raw/verified Gemini outputs and human annotations", "API calls are disabled pending approval"],
        },
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0),
        "confusion_matrix_labels": classes,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    matrix_path = ROOT / config["matrix"]
    matrix = load_and_validate_matrix(matrix_path)
    output_dir = args.output_dir or ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty ablation directory: {output_dir}")

    retrieval_template = ROOT / matrix["shared_evaluation_contracts"]["retrieval"]["query_template"]
    status = readiness_status(matrix, retrieval_template)
    output_dir.mkdir(parents=True, exist_ok=True)
    arms_dir = output_dir / "arms"
    arms_dir.mkdir()
    for arm_id, arm_status in status.items():
        (arms_dir / f"{arm_id}_status.json").write_text(json.dumps(arm_status, indent=2), encoding="utf-8")

    run_metadata = {
        "runner": config["runner_id"],
        "status": "readiness_plan_only" if args.plan_only else "partial_flow_component_run",
        "matrix_sha256": sha256_file(matrix_path),
        "runner_config_sha256": sha256_file(config_path),
        "seed_metadata": config["seed"],
        "api_called": False,
        "task_metrics_aggregated": False,
        "arm_status": status,
    }
    if not args.plan_only:
        data = config["flow_data"]
        test_path = ROOT / data["official_test_csv"]
        model_path = ROOT / config["saved_classifier"]
        if not test_path.is_file() or not model_path.is_file():
            raise FileNotFoundError("Saved classifier or official UNSW test CSV is missing.")
        test = pd.read_csv(test_path, low_memory=False)
        y_true = test[data["target"]].astype(str).str.strip().to_numpy()
        from src.triage.network_classifier import load_attack_classifier, predict_attack_categories

        started = time.perf_counter()
        model = load_attack_classifier(model_path)
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = predict_attack_categories(model, test)
        inference_seconds = time.perf_counter() - started
        y_pred = predictions["predicted_attack_category"].astype(str).to_numpy()
        classes = [str(value) for value in model.named_steps["classifier"].classes_]
        metrics = classification_metrics(y_true, y_pred, classes)
        flow_result = {
            "status": "executed_component_only",
            "arm_scope": "UNSW flow classifier component",
            "split": "official UNSW-NB15 test split",
            "test_csv": str(test_path),
            "test_csv_sha256": sha256_file(test_path),
            "saved_model": str(model_path),
            "saved_model_sha256": sha256_file(model_path),
            "model_random_state": model.named_steps["classifier"].get_params().get("random_state"),
            "model_load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "metrics": metrics,
            "identical_a1_a2_classifier_predictions_by_architecture": True,
            "interpretation_limit": "This is not a full A1/A2 ablation result: the A1 flow retriever's technique relevance is not labelled, and its presence cannot change the classifier's predictions.",
        }
        (arms_dir / "A2_flow_metrics.json").write_text(json.dumps(flow_result, indent=2), encoding="utf-8")
        a1_component = {
            **flow_result,
            "arm_scope": "A1 flow-classifier component only; retrieval/RAG portions not evaluated",
            "comparison_note": "Same saved classifier and exact predictions as A2; no retrieval contribution can be estimated from attack-category metrics.",
        }
        (arms_dir / "A1_flow_component_metrics.json").write_text(json.dumps(a1_component, indent=2), encoding="utf-8")
        run_metadata["flow_component_run"] = {
            "official_test_sha256": flow_result["test_csv_sha256"],
            "saved_model_sha256": flow_result["saved_model_sha256"],
            "inference_seconds": inference_seconds,
            "metrics_identical_by_design": True,
        }
    (output_dir / "run_manifest.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "plan_only": args.plan_only,
                      "executed_flow_component": not args.plan_only, "api_called": False}, indent=2))


if __name__ == "__main__":
    main()
