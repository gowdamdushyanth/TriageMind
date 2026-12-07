"""Train and evaluate a binary Random Forest baseline on ToN-IoT.

This is a separate ToN-IoT experiment. It does not modify the UNSW-NB15 model.
Results are preliminary because the supplied CSV's provenance and duplicate
records need further investigation before research-grade conclusions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "datasets" / "ton_iot" / "train_test_network.csv"
MODEL_DIR = ROOT / "models" / "ton_iot"
RESULT_DIR = ROOT / "results" / "ton_iot"

TARGET = "label"

# Exclude identifiers and high-cardinality content fields that may encourage
# memorization or capture environment-specific information.
EXCLUDED_COLUMNS = {
    "label",
    "type",
    "src_ip",
    "dst_ip",
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
    "http_uri",
    "http_user_agent",
    "http_orig_mime_types",
    "http_resp_mime_types",
    "weird_addl",
}


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place train_test_network.csv in data/datasets/ton_iot/."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ToN-IoT network dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    required = {TARGET, "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")

    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing labels.")

    labels = set(df[TARGET].unique())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"Expected binary labels 0 and 1, got {labels}")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate rows: {int(df.duplicated().sum()):,}")
    print("Label counts:")
    print(df[TARGET].value_counts().sort_index().to_string())

    # Remove exact duplicate records before splitting. This avoids identical
    # full rows appearing in both train and test. Conflicting-label records
    # are retained and reported separately.
    duplicate_label_conflicts = (
        df.groupby([c for c in df.columns if c != TARGET], dropna=False)[TARGET]
        .nunique()
        .gt(1)
    )
    conflict_count = int(duplicate_label_conflicts.sum())

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Exact duplicate rows removed: {before - len(df):,}")
    print(f"Distinct feature records with conflicting labels: {conflict_count:,}")

    y = df[TARGET].astype(int)
    feature_columns = [
        column for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]
    X = df[feature_columns].copy()

    # Infer categorical columns from their actual data types.
    categorical_features = X.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()
    numeric_features = [
        column for column in X.columns
        if column not in categorical_features
    ]

    # Ensure numeric columns are numeric; malformed values become missing
    # and are imputed inside the pipeline.
    for column in numeric_features:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    print(f"Model input features: {len(feature_columns)}")
    print(f"Categorical features: {len(categorical_features)}")
    print(f"Numeric features: {len(numeric_features)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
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

    print("\nTraining Random Forest...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    print("Evaluating on held-out test data...")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "dataset": "ToN-IoT train_test_network.csv",
        "task": "binary_normal_vs_attack",
        "random_state": 42,
        "test_size": 0.20,
        "rows_after_exact_deduplication": int(len(df)),
        "original_exact_duplicate_rows": int(before - len(df)),
        "conflicting_label_feature_groups": conflict_count,
        "feature_count_before_encoding": int(len(feature_columns)),
        "categorical_feature_count": int(len(categorical_features)),
        "numeric_feature_count": int(len(numeric_features)),
        "training_seconds": round(training_seconds, 3),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "precision_attack": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall_attack": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_attack": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    joblib.dump(model, MODEL_DIR / "random_forest.joblib")
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (RESULT_DIR / "classification_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        matrix,
        index=["Actual_Normal", "Actual_Attack"],
        columns=["Predicted_Normal", "Predicted_Attack"],
    ).to_csv(RESULT_DIR / "confusion_matrix.csv")

    # Save feature names to make the training setup reproducible.
    (RESULT_DIR / "feature_columns.json").write_text(
        json.dumps(
            {
                "input_features": feature_columns,
                "categorical_features": categorical_features,
                "numeric_features": numeric_features,
                "excluded_columns": sorted(EXCLUDED_COLUMNS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== ToN-IoT Random Forest Results ===")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(matrix)
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Attack"],
            zero_division=0,
        )
    )

    print("\nSaved model:", MODEL_DIR / "random_forest.joblib")
    print("Saved metrics:", RESULT_DIR / "metrics.json")
    print("Saved confusion matrix:", RESULT_DIR / "confusion_matrix.csv")
    print("\nIMPORTANT: This is an independent ToN-IoT baseline.")
    print("It is not cross-dataset testing of the UNSW-trained model.")


if __name__ == "__main__":
    main()