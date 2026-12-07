"""Read-only verifier for saved UNSW-NB15 classification artifacts.

It recalculates overlap statistics, evaluates saved estimators, and checks
saved grouped out-of-fold predictions. It does not fit models or write files.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "datasets" / "unsw_nb15"
EXCLUDED = {"id", "label", "attack_cat"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(truth: pd.Series, pred: np.ndarray, classes: list[str]) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        truth, pred, labels=classes, zero_division=0
    )
    return {
        "n": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "precision_macro": float(precision_score(
            truth, pred, labels=classes, average="macro", zero_division=0
        )),
        "recall_macro": float(recall_score(
            truth, pred, labels=classes, average="macro", zero_division=0
        )),
        "f1_macro": float(f1_score(
            truth, pred, labels=classes, average="macro", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            truth, pred, labels=classes, average="weighted", zero_division=0
        )),
        "per_class": {
            c: {
                "precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f[i]), "support": int(support[i]),
            } for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(truth, pred, labels=classes).tolist(),
    }


def close(actual: float, expected: float, name: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{name}: recalculated={actual}, saved={expected}")


def main() -> None:
    train_path = DATA / "UNSW_NB15_training-set.csv"
    test_path = DATA / "UNSW_NB15_testing-set.csv"
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    if set(train.columns) != set(test.columns):
        raise AssertionError("Training/test schemas differ.")
    features = [c for c in train.columns if c not in EXCLUDED]
    if len(features) != 42 or train[features].isna().any().any() or test[features].isna().any().any():
        raise AssertionError("Expected 42 complete predictors in both source files.")

    x_train, x_test = train[features], test[features]
    y_train = train["attack_cat"].astype(str).str.strip()
    y_test = test["attack_cat"].astype(str).str.strip()
    classes = sorted(y_train.unique().tolist())
    labels_by_vector: dict[tuple, set[str]] = {}
    for vector, label in zip(x_train.itertuples(index=False, name=None), y_train):
        labels_by_vector.setdefault(vector, set()).add(label)
    test_vectors = list(x_test.itertuples(index=False, name=None))
    overlap_indexes = [i for i, vector in enumerate(test_vectors) if vector in labels_by_vector]
    conflict_indexes = [
        i for i in overlap_indexes
        if y_test.iloc[i] not in labels_by_vector[test_vectors[i]]
    ]
    conflict_vectors = {test_vectors[i] for i in conflict_indexes}
    full_train = set(train.itertuples(index=False, name=None))
    full_test = list(test.itertuples(index=False, name=None))
    overlap = {
        "training_rows": len(train), "official_test_rows": len(test),
        "predictor_count": len(features), "excluded_columns": sorted(EXCLUDED),
        "unique_training_vectors": len(labels_by_vector),
        "repeated_training_feature_rows": len(train) - len(labels_by_vector),
        "unique_test_vectors": len(set(test_vectors)),
        "repeated_test_feature_rows": len(test) - len(set(test_vectors)),
        "overlapping_test_rows": len(overlap_indexes),
        "overlapping_test_fraction": len(overlap_indexes) / len(test),
        "distinct_overlapping_vectors": len(set(test_vectors).intersection(labels_by_vector)),
        "conflicting_overlap_test_rows": len(conflict_indexes),
        "conflicting_overlap_fraction": len(conflict_indexes) / len(overlap_indexes),
        "distinct_overlapping_vectors_with_conflicts": len(conflict_vectors),
        "training_vectors_with_multiple_labels": sum(
            len(value) > 1 for value in labels_by_vector.values()
        ),
        "duplicate_complete_training_rows": int(train.duplicated().sum()),
        "duplicate_complete_test_rows": int(test.duplicated().sum()),
        "complete_rows_shared_train_test": sum(row in full_train for row in full_test),
    }

    results = ROOT / "results" / "unsw_model_comparison_v1"
    models = ROOT / "models" / "unsw_model_comparison_v1"
    saved_metrics = pd.read_csv(results / "test_metrics.csv")
    saved_per_class = pd.read_csv(results / "per_class_metrics.csv")
    saved_predictions = pd.read_csv(results / "test_predictions.csv")
    if len(saved_predictions) != len(test) or not np.array_equal(
        saved_predictions["true_label"].astype(str), y_test
    ):
        raise AssertionError("Saved comparison predictions do not match official test rows.")

    official = {}
    for name in ("random_forest", "decision_tree"):
        model_path = models / f"{name}.joblib"
        model = joblib.load(model_path)
        pred = np.asarray(model.predict(x_test)).astype(str)
        result = metrics(y_test, pred, classes)
        if not np.array_equal(saved_predictions[f"{name}_prediction"].astype(str), pred):
            raise AssertionError(f"Saved {name} row predictions differ.")
        row = saved_metrics.loc[saved_metrics["model"] == name].iloc[0]
        for actual, saved in (
            ("accuracy", "accuracy"),
            ("balanced_accuracy", "balanced_accuracy"),
            ("precision_macro", "macro_precision"),
            ("recall_macro", "macro_recall"),
            ("f1_macro", "macro_f1"),
            ("f1_weighted", "weighted_f1"),
        ):
            close(result[actual], row[saved], f"{name}.{saved}")
        cm = pd.read_csv(results / f"confusion_matrix_{name}.csv", index_col=0)
        if (cm.index.astype(str).tolist() != classes
                or cm.columns.astype(str).tolist() != classes
                or not np.array_equal(cm.to_numpy(dtype=np.int64),
                                      np.asarray(result["confusion_matrix"]))):
            raise AssertionError(f"Saved {name} confusion matrix differs.")
        class_rows = saved_per_class.loc[saved_per_class["model"] == name]
        for c, values in result["per_class"].items():
            class_row = class_rows.loc[class_rows["class"] == c].iloc[0]
            for key in ("precision", "recall", "f1"):
                close(values[key], class_row[key], f"{name}.{c}.{key}")
            if values["support"] != int(class_row["support"]):
                raise AssertionError(f"{name}.{c}.support differs.")
        official[name] = {
            "model_path": str(model_path.relative_to(ROOT)),
            "model_sha256": sha256(model_path),
            **result,
            "saved_predictions_metrics_class_metrics_and_confusion_match": True,
        }
        del model

    # Confirm the separate RF artifact referenced by the application baseline.
    baseline_model_path = ROOT / "models" / "unsw_nb15_multiclass" / "random_forest.joblib"
    baseline_metrics_path = ROOT / "results" / "unsw_nb15_multiclass" / "multiclass_metrics.json"
    baseline_document = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    baseline_row = next(
        r for r in baseline_document["final_results_official_test_split"]
        if r["model"] == "random_forest" and r["seed"] == 42
    )
    baseline_model = joblib.load(baseline_model_path)
    baseline_result = metrics(
        y_test, np.asarray(baseline_model.predict(x_test)).astype(str), classes
    )
    for key in (
        "accuracy", "balanced_accuracy", "precision_macro",
        "recall_macro", "f1_macro", "f1_weighted",
    ):
        close(baseline_result[key], baseline_row[key], f"application_rf.{key}")
    del baseline_model

    # Recalculate saved OOF metrics only; no fold models are re-fitted.
    group_dir = ROOT / "results" / "unsw_nb15_group_disjoint"
    group_document = json.loads((group_dir / "metrics.json").read_text(encoding="utf-8"))
    oof = pd.read_csv(group_dir / "oof_predictions.csv")
    oof = oof.sort_values("training_row_index").reset_index(drop=True)
    if oof["training_row_index"].tolist() != list(range(len(train))):
        raise AssertionError("OOF artifact does not cover each training row once.")
    if not np.array_equal(oof["y_true"].astype(str), y_train):
        raise AssertionError("OOF truth labels do not match source training labels.")
    hashes = pd.util.hash_pandas_object(x_train, index=False).to_numpy(dtype="uint64")
    expected_hex = [f"{int(value):016x}" for value in hashes]
    if oof["feature_group_fingerprint_hex"].astype(str).tolist() != expected_hex:
        raise AssertionError("OOF group fingerprints differ from source feature vectors.")
    group_counts = oof.groupby("feature_group_fingerprint_hex")["fold"].nunique()
    crossings = int((group_counts > 1).sum())
    if crossings:
        raise AssertionError(f"{crossings} exact feature groups cross folds.")
    grouped = metrics(oof["y_true"].astype(str), oof["y_pred"].astype(str).to_numpy(), classes)
    for key in (
        "accuracy", "balanced_accuracy", "precision_macro",
        "recall_macro", "f1_macro", "f1_weighted",
    ):
        close(grouped[key], group_document["metrics"][key], f"grouped_oof.{key}")
    group_per_class = pd.read_csv(group_dir / "oof_per_class_report.csv", index_col=0)
    for c, values in grouped["per_class"].items():
        if c not in group_per_class.index:
            raise AssertionError(f"Grouped per-class report is missing {c}.")
        row = group_per_class.loc[c]
        for metric_name, column_name in (
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1", "f1-score"),
        ):
            close(values[metric_name], row[column_name], f"grouped_oof.{c}.{metric_name}")
        if values["support"] != int(row["support"]):
            raise AssertionError(f"Grouped support differs for {c}.")
    group_cm = pd.read_csv(group_dir / "oof_confusion_matrix.csv", index_col=0)
    if (group_cm.index.astype(str).tolist() != classes
            or group_cm.columns.astype(str).tolist() != classes
            or not np.array_equal(group_cm.to_numpy(dtype=np.int64),
                                  np.asarray(grouped["confusion_matrix"]))):
        raise AssertionError("Saved grouped OOF confusion matrix differs.")

    print(json.dumps({
        "verification": "PASS",
        "read_only": True,
        "model_training_performed": False,
        "training_csv_sha256": sha256(train_path),
        "official_test_csv_sha256": sha256(test_path),
        "overlap_audit": overlap,
        "official_test_models": official,
        "application_random_forest": {
            "model_path": str(baseline_model_path.relative_to(ROOT)),
            "model_sha256": sha256(baseline_model_path),
            **baseline_result,
            "saved_metrics_match": True,
        },
        "grouped_five_fold_oof": {
            "rows": len(oof),
            "unique_feature_groups": len(group_counts),
            "cross_fold_feature_groups": crossings,
            "metrics": grouped,
            "saved_metrics_per_class_and_confusion_match": True,
            "official_test_used": False,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
