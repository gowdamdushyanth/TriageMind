"""
TriageMind: UNSW-NB15 -> ToN-IoT Cross-Dataset Experiment

Trains a Random Forest on UNSW-NB15 and evaluates it on ToN-IoT
using six candidate shared numeric features.

Important:
- This is a cross-dataset transfer experiment, not independent
  validation of the full TriageMind pipeline.
- Feature definitions and units may differ across datasets.
- No ToN-IoT labels are used for training.
- Existing trained models are not modified.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

UNSW_PATH = (
    ROOT
    / "data"
    / "datasets"
    / "unsw_nb15"
    / "UNSW_NB15_training-set.csv"
)

TON_PATH = (
    ROOT
    / "data"
    / "datasets"
    / "ton_iot"
    / "train_test_network.csv"
)

OUTPUT_DIR = ROOT / "results" / "cross_dataset"
MAPPING_APPROVAL_PATH = ROOT / "configs" / "cross_dataset_feature_compatibility.json"


def require_verified_feature_mappings(config_path=MAPPING_APPROVAL_PATH) -> None:
    """Fail closed until each transfer feature has authoritative approval."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    mappings = config.get("mappings", [])
    if config.get("transfer_training_authorized") is not True or not mappings:
        raise RuntimeError(
            "Cross-dataset model training is blocked: the compatibility audit "
            "does not authorize transfer training. Candidate mappings must be "
            "verified against authoritative definitions and units first."
        )
    unresolved = [
        item.get("unsw_column", "<unknown>")
        for item in mappings
        if item.get("compatibility_status") != "verified"
        or item.get("units_verified") is not True
        or not item.get("authoritative_definition_url")
    ]
    if unresolved:
        raise RuntimeError(
            "Cross-dataset model training is blocked; these mappings remain "
            f"unverified: {unresolved}"
        )


# ---------------------------------------------------------
# SIX CANDIDATE FEATURE MAPPINGS
# ---------------------------------------------------------

FEATURE_MAPPING = {
    "dur": "duration",
    "spkts": "src_pkts",
    "dpkts": "dst_pkts",
    "sbytes": "src_bytes",
    "dbytes": "dst_bytes",
    "response_body_len": "http_response_body_len",
}


# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def load_and_prepare_data():
    """Load datasets and align their six numeric features."""

    if not UNSW_PATH.exists():
        raise FileNotFoundError(
            f"UNSW dataset not found:\n{UNSW_PATH}"
        )

    if not TON_PATH.exists():
        raise FileNotFoundError(
            f"ToN-IoT dataset not found:\n{TON_PATH}"
        )

    print("Loading UNSW-NB15 training dataset...")
    unsw = pd.read_csv(UNSW_PATH, low_memory=False)

    print("Loading ToN-IoT network dataset...")
    ton = pd.read_csv(TON_PATH, low_memory=False)

    unsw_required = list(FEATURE_MAPPING.keys()) + ["label"]
    ton_required = list(FEATURE_MAPPING.values()) + ["label"]

    missing_unsw = sorted(set(unsw_required) - set(unsw.columns))
    missing_ton = sorted(set(ton_required) - set(ton.columns))

    if missing_unsw:
        raise ValueError(
            f"Missing UNSW columns: {missing_unsw}"
        )

    if missing_ton:
        raise ValueError(
            f"Missing ToN-IoT columns: {missing_ton}"
        )

    # Align feature names between datasets.
    X_unsw = pd.DataFrame(index=unsw.index)
    X_ton = pd.DataFrame(index=ton.index)

    for unsw_column, ton_column in FEATURE_MAPPING.items():
        X_unsw[unsw_column] = pd.to_numeric(
            unsw[unsw_column],
            errors="coerce",
        )

        X_ton[unsw_column] = pd.to_numeric(
            ton[ton_column],
            errors="coerce",
        )

    # Replace infinite values with missing values.
    X_unsw = X_unsw.replace([np.inf, -np.inf], np.nan)
    X_ton = X_ton.replace([np.inf, -np.inf], np.nan)

    # Both datasets use 0 = Normal and 1 = Attack.
    y_unsw = pd.to_numeric(
        unsw["label"],
        errors="raise",
    ).astype(int)

    y_ton = pd.to_numeric(
        ton["label"],
        errors="raise",
    ).astype(int)

    if set(y_unsw.unique()) != {0, 1}:
        raise ValueError(
            f"Unexpected UNSW labels: {sorted(y_unsw.unique())}"
        )

    if set(y_ton.unique()) != {0, 1}:
        raise ValueError(
            f"Unexpected ToN-IoT labels: {sorted(y_ton.unique())}"
        )

    # Remove features that are completely missing in either dataset.
    all_missing = [
        column
        for column in X_unsw.columns
        if X_unsw[column].isna().all()
        or X_ton[column].isna().all()
    ]

    if all_missing:
        raise ValueError(
            "These candidate features are completely missing "
            f"in at least one dataset: {all_missing}"
        )

    print("\nFeature mapping:")
    for source, target in FEATURE_MAPPING.items():
        print(f"  UNSW {source:20s} -> ToN-IoT {target}")

    print("\nUNSW rows:", len(X_unsw))
    print("ToN-IoT rows:", len(X_ton))
    print("Features:", list(X_unsw.columns))

    print("\nUNSW label counts:")
    print(y_unsw.value_counts().sort_index().to_string())

    print("\nToN-IoT label counts:")
    print(y_ton.value_counts().sort_index().to_string())

    print("\nMissing values before imputation:")
    print(
        pd.DataFrame(
            {
                "UNSW_missing": X_unsw.isna().sum(),
                "ToN_missing": X_ton.isna().sum(),
            }
        ).to_string()
    )

    return X_unsw, y_unsw, X_ton, y_ton


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def evaluate_model(model, X_test, y_test):
    """Calculate binary classification metrics."""

    predictions = model.predict(X_test)

    # Locate the probability column corresponding to class 1.
    classes = list(model.named_steps["classifier"].classes_)

    if 1 not in classes:
        raise ValueError(
            f"Attack label 1 not found in model classes: {classes}"
        )

    attack_index = classes.index(1)

    probabilities = model.predict_proba(X_test)[:, attack_index]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "attack_precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "attack_recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "attack_f1": float(
            f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predicted_normal": int(
            (predictions == 0).sum()
        ),
        "predicted_attack": int(
            (predictions == 1).sum()
        ),
    }

    return metrics


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():
    start_time = time.time()

    # Existing historical outputs remain as archived diagnostics. New transfer
    # training is refused until a human-reviewed, source-backed map is approved.
    require_verified_feature_mappings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_unsw, y_unsw, X_ton, y_ton = load_and_prepare_data()

    print("\nTraining six-feature Random Forest on UNSW-NB15...")

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    model.fit(X_unsw, y_unsw)

    print("Training complete.")
    print("\nEvaluating on ToN-IoT...")

    metrics = evaluate_model(
        model,
        X_ton,
        y_ton,
    )

    elapsed_seconds = time.time() - start_time

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    results = {
        "experiment": "UNSW-NB15 to ToN-IoT transfer",
        "model": "RandomForestClassifier",
        "features_used": list(FEATURE_MAPPING.keys()),
        "feature_mapping": FEATURE_MAPPING,
        "training_dataset": "UNSW-NB15 training set",
        "evaluation_dataset": "ToN-IoT network dataset",
        "training_rows": int(len(X_unsw)),
        "evaluation_rows": int(len(X_ton)),
        "training_label_counts": {
            str(key): int(value)
            for key, value in y_unsw.value_counts().sort_index().items()
        },
        "evaluation_label_counts": {
            str(key): int(value)
            for key, value in y_ton.value_counts().sort_index().items()
        },
        "metrics": {
            key: value
            for key, value in metrics.items()
            if key not in ("classification_report", "confusion_matrix")
        },
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": metrics["classification_report"],
        "elapsed_seconds": round(elapsed_seconds, 2),
        "limitations": [
            "UNSW training data is used to fit the model; "
            "its training performance is not independent evaluation.",
            "ToN-IoT labels are used only for evaluation, not training.",
            "The feature mappings are candidates and may not have "
            "identical definitions, units, or collection methods.",
            "The six-feature model is a diagnostic experiment, "
            "not a replacement for the full UNSW model.",
            "Results on this ToN-IoT file alone do not establish "
            "generalization to other datasets or real deployments.",
        ],
    }

    metrics_path = (
        OUTPUT_DIR / "unsw_to_ton_six_feature_metrics.json"
    )

    report_path = (
        OUTPUT_DIR / "unsw_to_ton_six_feature_report.json"
    )

    matrix_path = (
        OUTPUT_DIR / "unsw_to_ton_six_feature_confusion_matrix.csv"
    )

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics["classification_report"],
            file,
            indent=2,
        )

    pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"],
    ).to_csv(matrix_path)

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("SIX-FEATURE CROSS-DATASET RESULTS")
    print("=" * 60)

    print(f"Accuracy:          {metrics['accuracy']:.6f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.6f}")
    print(f"Macro F1:          {metrics['macro_f1']:.6f}")
    print(f"Weighted F1:       {metrics['weighted_f1']:.6f}")
    print(f"Attack precision:  {metrics['attack_precision']:.6f}")
    print(f"Attack recall:     {metrics['attack_recall']:.6f}")
    print(f"Attack F1:         {metrics['attack_f1']:.6f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.6f}")
    print(f"Average precision: {metrics['average_precision']:.6f}")

    print("\nConfusion matrix:")
    print("Rows = actual [Normal, Attack]")
    print("Columns = predicted [Normal, Attack]")
    print(np.array(metrics["confusion_matrix"]))

    print("\nClassification report:")
    print(
        pd.DataFrame(
            metrics["classification_report"]
        ).transpose().round(4).to_string()
    )

    print(f"\nElapsed time: {elapsed_seconds:.2f} seconds")

    print("\nSaved results:")
    print(metrics_path)
    print(report_path)
    print(matrix_path)

    print("\nIMPORTANT:")
    print(
        "Interpret these results as a diagnostic transfer experiment. "
        "Do not claim successful cross-dataset validation solely "
        "from this run."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise
