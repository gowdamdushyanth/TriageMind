"""Five-fold UNSW-NB15 evaluation grouped by exact predictor vector.

This is a separate secondary experiment, not a replacement for the official
train/test benchmark. It reads only the official training CSV, never trains on
the official test CSV, uses a fixed Random Forest configuration, and does not
select hyperparameters from held-out fold results. Results are written only
to results/unsw_nb15_group_disjoint/; a non-empty output directory is refused.
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

# Reuse the same estimator/preprocessing factory as the official experiment.
# Make imports work both when invoked as a script and when imported by tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_unsw_multiclass import CATEGORICAL_COLUMNS, build_model


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/unsw_nb15_group_disjoint.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_metrics(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "precision_weighted": float(precision_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "recall_macro": float(recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "recall_weighted": float(recall_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "f1_macro": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
    }


def make_exact_groups(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Create row-fingerprint group IDs and verify every collision exactly."""
    if features.isna().any().any():
        missing = features.columns[features.isna().any()].tolist()
        raise ValueError(f"Missing predictor values prevent exact grouping: {missing}")

    fingerprints = pd.util.hash_pandas_object(features, index=False).to_numpy(
        dtype="uint64"
    )
    tuple_rows = features.itertuples(index=False, name=None)
    representative_by_hash: dict[int, tuple] = {}
    group_ids = np.empty(len(features), dtype="uint64")
    for index, (fingerprint, row) in enumerate(zip(fingerprints, tuple_rows)):
        key = int(fingerprint)
        previous = representative_by_hash.get(key)
        if previous is not None and previous != row:
            raise RuntimeError(
                "64-bit feature fingerprint collision; refusing to group rows"
            )
        representative_by_hash[key] = row
        group_ids[index] = fingerprint

    return group_ids, fingerprints


def load_official_rf_baseline(metrics_path: Path) -> dict:
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = saved.get("final_results_official_test_split", [])
    for row in rows:
        if (
            row.get("model") == "random_forest"
            and row.get("config") == "balanced"
            and row.get("seed") == 42
        ):
            return {
                "source": str(metrics_path.relative_to(ROOT)),
                "split": "existing official UNSW-NB15 test split",
                "metrics": {
                    key: row[key]
                    for key in (
                        "accuracy", "balanced_accuracy", "precision_macro",
                        "recall_macro", "f1_macro", "f1_weighted",
                    )
                    if key in row
                },
                "note": (
                    "Read-only comparator only. These official results are not "
                    "used for split selection, model selection, or tuning."
                ),
            }
    raise ValueError("Could not find saved balanced RF seed 42 baseline")


def main() -> None:
    print("Loading experiment configuration and training CSV...", flush=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model_config = config["model"]
    expected_model_config = {
        "family": "RandomForestClassifier",
        "n_estimators": 200,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "n_jobs": -1,
    }
    for key, expected in expected_model_config.items():
        if model_config.get(key) != expected:
            raise ValueError(
                f"Config {key}={model_config.get(key)!r} does not match "
                f"the fixed baseline value {expected!r}"
            )
    if config["categorical_columns"] != CATEGORICAL_COLUMNS:
        raise ValueError(
            "Categorical columns differ from the official training pipeline"
        )
    if len(model_config["random_state_by_fold"]) != config["splitter"]["n_splits"]:
        raise ValueError("One deterministic model seed is required per fold")

    train_path = ROOT / config["training_csv"]
    baseline_path = ROOT / config["baseline_metrics_json"]
    output_dir = ROOT / config["output_directory"]
    if not train_path.is_file():
        raise FileNotFoundError(train_path)
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty experiment directory: {output_dir}"
        )

    start = time.perf_counter()
    frame = pd.read_csv(train_path)
    print(f"Loaded {len(frame):,} training rows; preparing exact feature groups...", flush=True)
    target = config["target_column"]
    excluded = set(config["excluded_columns"])
    required = excluded | set(config["categorical_columns"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Training CSV is missing required columns: {sorted(missing)}")
    if frame[target].isna().any():
        raise ValueError("Target contains missing values")

    feature_columns = [column for column in frame.columns if column not in excluded]
    features = frame[feature_columns]
    labels = frame[target].astype(str).str.strip()
    classes = sorted(labels.unique().tolist())
    if len(feature_columns) != 42:
        raise ValueError(f"Expected 42 predictors, found {len(feature_columns)}")
    numeric_columns = [
        column for column in feature_columns
        if column not in config["categorical_columns"]
    ]

    groups, fingerprints = make_exact_groups(features)
    print(
        f"Verified {pd.Series(groups).nunique():,} collision-checked feature groups; generating folds...",
        flush=True,
    )
    splitter_config = config["splitter"]
    splitter = StratifiedGroupKFold(
        n_splits=int(splitter_config["n_splits"]),
        shuffle=bool(splitter_config["shuffle"]),
        random_state=int(splitter_config["random_state"]),
    )

    n_rows = len(frame)
    oof_predictions = np.empty(n_rows, dtype=object)
    oof_predictions[:] = None
    fold_for_row = np.full(n_rows, -1, dtype="int16")
    fold_metrics: list[dict] = []
    fold_class_counts: list[dict] = []
    class_array = np.asarray(classes, dtype=object)
    seeds = config["model"]["random_state_by_fold"]

    for fold_number, (fit_indices, heldout_indices) in enumerate(
        splitter.split(features, labels, groups=groups), start=1
    ):
        print(
            f"Fold {fold_number}/{splitter_config['n_splits']}: "
            f"fit={len(fit_indices):,}, heldout={len(heldout_indices):,}",
            flush=True,
        )
        fit_groups = set(groups[fit_indices].tolist())
        heldout_groups = set(groups[heldout_indices].tolist())
        overlap_groups = fit_groups & heldout_groups
        if overlap_groups:
            raise RuntimeError(
                f"Fold {fold_number} has {len(overlap_groups)} crossing feature groups"
            )
        if np.any(fold_for_row[heldout_indices] != -1):
            raise RuntimeError("A row was assigned to multiple held-out folds")

        model = build_model(
            "random_forest",
            "balanced",
            int(seeds[fold_number - 1]),
            numeric_columns,
        )
        model.fit(features.iloc[fit_indices], labels.iloc[fit_indices])
        predictions = model.predict(features.iloc[heldout_indices]).astype(str)
        oof_predictions[heldout_indices] = predictions
        fold_for_row[heldout_indices] = fold_number

        heldout_truth = labels.iloc[heldout_indices]
        fold_result = get_metrics(heldout_truth, predictions, classes)
        fold_result.update({
            "fold": fold_number,
            "random_state": int(seeds[fold_number - 1]),
            "fit_rows": int(len(fit_indices)),
            "heldout_rows": int(len(heldout_indices)),
            "fit_groups": int(len(fit_groups)),
            "heldout_groups": int(len(heldout_groups)),
            "crossing_groups": 0,
            "fit_classes_missing": sorted(
                set(classes) - set(labels.iloc[fit_indices].unique())
            ),
            "heldout_classes_missing": sorted(
                set(classes) - set(heldout_truth.unique())
            ),
        })
        fold_metrics.append(fold_result)

        fit_counts = labels.iloc[fit_indices].value_counts()
        heldout_counts = heldout_truth.value_counts()
        for class_name in classes:
            fold_class_counts.append({
                "fold": fold_number,
                "class": class_name,
                "fit_support": int(fit_counts.get(class_name, 0)),
                "heldout_support": int(heldout_counts.get(class_name, 0)),
            })

        del model
        gc.collect()

    if np.any(fold_for_row < 1) or any(value is None for value in oof_predictions):
        raise RuntimeError("Not every input row received exactly one OOF prediction")

    pooled_metrics = get_metrics(labels, oof_predictions, classes)
    report = classification_report(
        labels,
        oof_predictions,
        labels=class_array,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, oof_predictions, labels=class_array)
    official_baseline = load_official_rf_baseline(baseline_path)
    print("All folds completed; writing isolated result artifacts...", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix_frame = pd.DataFrame(matrix, index=classes, columns=classes)
    matrix_frame.index.name = "actual\\predicted"
    matrix_frame.to_csv(output_dir / "oof_confusion_matrix.csv")
    pd.DataFrame(report).T.to_csv(output_dir / "oof_per_class_report.csv")
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(fold_class_counts).to_csv(
        output_dir / "fold_class_counts.csv", index=False
    )
    pd.DataFrame({
        "training_row_index": np.arange(n_rows, dtype="int64"),
        "fold": fold_for_row,
        "feature_group_fingerprint_hex": [f"{int(value):016x}" for value in fingerprints],
        "y_true": labels,
        "y_pred": oof_predictions,
    }).to_csv(output_dir / "oof_predictions.csv", index=False)
    (output_dir / "config_used.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    result = {
        "experiment": config["experiment"],
        "status": "completed",
        "training_csv": str(train_path.relative_to(ROOT)),
        "training_csv_sha256": sha256_file(train_path),
        "official_test_csv_used": False,
        "official_baseline_comparator": official_baseline,
        "rows": int(n_rows),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "classes": classes,
        "unique_feature_groups": int(pd.Series(groups).nunique()),
        "splitter": config["splitter"],
        "model": config["model"],
        "metrics": pooled_metrics,
        "per_class_report_file": "oof_per_class_report.csv",
        "confusion_matrix_file": "oof_confusion_matrix.csv",
        "fold_metrics_file": "fold_metrics.csv",
        "fold_class_counts_file": "fold_class_counts.csv",
        "oof_predictions_file": "oof_predictions.csv",
        "folds": fold_metrics,
        "limitations": [
            "This is group-disjoint cross-validation within the official training file, not the official test benchmark or external validation.",
            "The group key is the exact 42-feature vector; source/session identifiers are absent from the supplied model tables, so different vectors from one source/session may cross folds.",
            "Stratification is approximate because identical feature groups can contain multiple target labels and must remain intact.",
            "The fixed balanced Random Forest configuration was selected in a prior row-stratified validation using this same training CSV; no group-fold result was used for selection, but this is not an untouched confirmatory test.",
            "The official test metric comparator is read only for reporting and was not used for tuning or split selection.",
        ],
        "python_version": sys.version.split()[0],
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({"metrics": pooled_metrics, "output_directory": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
