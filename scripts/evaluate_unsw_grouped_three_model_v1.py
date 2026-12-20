"""Matched-weight RF/DT/HistGradientBoosting evaluation on frozen UNSW folds.

This runner never reads the official test CSV. It reuses the exact row-to-fold
assignments and feature-group fingerprints saved by the verified grouped RF
run. A six-GiB available-RAM gate is checked before the training CSV is loaded.
Each weighting condition has a separate, non-overwritable output directory.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = {
    "balanced": ROOT / "configs/unsw_grouped_three_model_balanced_v1.json",
    "unweighted": ROOT / "configs/unsw_grouped_three_model_unweighted_v1.json",
}
MODEL_NAMES = ("random_forest", "decision_tree", "hist_gradient_boosting")


class ResourceGateError(RuntimeError):
    """Raised before data loading when the configured RAM gate is unmet."""


class DiskGateError(RuntimeError):
    """Raised before data loading when the output disk reserve is unmet."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_ram_bytes() -> int | None:
    if sys.platform == "win32":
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
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return int(state.ullAvailPhys)
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def enforce_resource_gate(config: dict, available_bytes: int | None) -> None:
    if available_bytes is None:
        raise ResourceGateError("Available physical RAM could not be measured; refusing training.")
    required = int(float(config["minimum_available_ram_gib"]) * 1024**3)
    if available_bytes < required:
        raise ResourceGateError(
            "Insufficient available RAM before dataset load: "
            f"{available_bytes / 1024**3:.2f} GiB available, "
            f"{required / 1024**3:.2f} GiB required."
        )


def enforce_disk_gate(config: dict, free_bytes: int) -> None:
    required = int(float(config["minimum_free_disk_gib"]) * 1024**3)
    if free_bytes < required:
        raise DiskGateError(
            f"Insufficient free disk: {free_bytes / 1024**3:.2f} GiB available, "
            f"{required / 1024**3:.2f} GiB required."
        )


def validate_output_path(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {path}")


def make_pipeline(
    model_name: str,
    model_config: dict,
    class_weight: str | None,
    seed: int,
    categorical_columns: list[str],
    numeric_columns: list[str],
) -> Pipeline:
    """Build one fold-local pipeline; all three estimators share features."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model: {model_name}")
    if class_weight not in (None, "balanced"):
        raise ValueError("class_weight must be None or 'balanced'")

    # HistGradientBoosting requires dense input. Dense output is used for all
    # three estimators so their transformed predictor matrices are identical.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
            ("numeric", "passthrough", numeric_columns),
        ],
        sparse_threshold=0.0,
        remainder="drop",
    )

    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(model_config["n_estimators"]),
            min_samples_leaf=int(model_config["min_samples_leaf"]),
            max_features=model_config["max_features"],
            class_weight=class_weight,
            random_state=seed,
            n_jobs=int(model_config["n_jobs"]),
        )
    elif model_name == "decision_tree":
        estimator = DecisionTreeClassifier(
            criterion=model_config["criterion"],
            splitter=model_config["splitter"],
            max_depth=model_config["max_depth"],
            min_samples_leaf=int(model_config["min_samples_leaf"]),
            min_samples_split=int(model_config["min_samples_split"]),
            class_weight=class_weight,
            random_state=seed,
        )
    else:
        estimator = HistGradientBoostingClassifier(
            learning_rate=float(model_config["learning_rate"]),
            max_iter=int(model_config["max_iter"]),
            max_leaf_nodes=int(model_config["max_leaf_nodes"]),
            max_depth=model_config["max_depth"],
            min_samples_leaf=int(model_config["min_samples_leaf"]),
            l2_regularization=float(model_config["l2_regularization"]),
            early_stopping=False,
            class_weight=class_weight,
            random_state=seed,
        )
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


def metrics_for(y_true, y_pred, labels: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": [
            {
                "class": label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        ],
    }


def fit_with_inner_group_search(
    pipeline: Pipeline,
    model_config: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    class_labels: list[str],
    seed: int,
    tuning_config: dict,
) -> tuple[Pipeline, dict]:
    """Tune on grouped inner folds drawn only from the outer training fold."""
    splitter = StratifiedGroupKFold(
        n_splits=int(tuning_config["inner_splits"]),
        shuffle=True,
        random_state=seed,
    )
    inner_splits = list(splitter.split(X_train, y_train, groups_train))
    for train_positions, valid_positions in inner_splits:
        if set(groups_train[train_positions]).intersection(groups_train[valid_positions]):
            raise ValueError("An exact feature-vector group crosses inner tuning folds")
    if tuning_config["scoring"] != "macro_f1_fixed_all_classes":
        raise ValueError("Only the frozen macro_f1_fixed_all_classes tuning metric is supported")
    def fixed_label_macro_f1(estimator, X_valid, y_valid):
        return f1_score(
            y_valid,
            estimator.predict(X_valid),
            labels=class_labels,
            average="macro",
            zero_division=0,
        )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=model_config["param_grid"],
        scoring=fixed_label_macro_f1,
        cv=inner_splits,
        n_jobs=1,
        refit=True,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, {
        "best_inner_score": float(search.best_score_),
        "best_params": search.best_params_,
        "inner_splits": int(tuning_config["inner_splits"]),
        "inner_fold_count": len(inner_splits),
        "selection_metric": tuning_config["scoring"],
    }


def validate_inputs(frame: pd.DataFrame, oof: pd.DataFrame, config: dict) -> tuple[list[str], np.ndarray, list[str]]:
    target = config["target_column"]
    excluded = set(config["excluded_columns"])
    required = {target, *config["categorical_columns"], *excluded}
    if not required.issubset(frame.columns):
        raise ValueError(f"Training table missing required columns: {sorted(required - set(frame.columns))}")
    features = [column for column in frame.columns if column not in excluded]
    if len(features) != int(config["expected_predictor_count"]):
        raise ValueError(f"Expected {config['expected_predictor_count']} predictors; found {len(features)}")
    if features != config["expected_predictor_columns"]:
        raise ValueError("Predictor columns/order differ from the frozen comparison contract")
    if frame[features + [target]].isna().any().any():
        raise ValueError("Missing values are not permitted in this frozen UNSW experiment")
    required_oof = {
        "training_row_index", "fold", "y_true", "feature_group_fingerprint_hex"
    }
    if not required_oof.issubset(oof.columns):
        raise ValueError(f"Saved fold manifest missing columns: {sorted(required_oof - set(oof.columns))}")
    if len(frame) != int(config["expected_training_rows"]) or len(oof) != len(frame):
        raise ValueError("Training-row count or saved fold-manifest length mismatch")
    row_index = oof["training_row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(row_index, np.arange(len(frame))):
        raise ValueError("Saved fold manifest row order does not match training CSV")
    labels = frame[target].astype(str).str.strip().to_numpy()
    if not np.array_equal(oof["y_true"].astype(str).to_numpy(), labels):
        raise ValueError("Saved fold manifest labels do not match training CSV")
    folds = oof["fold"].to_numpy(dtype=np.int16)
    if sorted(np.unique(folds).tolist()) != list(config["folds"]):
        raise ValueError("Saved folds do not match the frozen five-fold contract")
    group_fingerprints = pd.util.hash_pandas_object(
        frame[features], index=False
    ).to_numpy(dtype="uint64")
    saved_fingerprints = np.fromiter(
        (int(value, 16) for value in oof["feature_group_fingerprint_hex"]),
        dtype="uint64",
        count=len(oof),
    )
    if not np.array_equal(group_fingerprints, saved_fingerprints):
        raise ValueError("Feature-group fingerprints do not match the saved fold manifest")
    group_folds = pd.DataFrame({"group": group_fingerprints, "fold": folds}).groupby(
        "group", sort=False
    )["fold"].nunique()
    crossing = int((group_folds > 1).sum())
    if crossing:
        raise ValueError(f"{crossing} exact feature-vector groups cross saved folds")
    classes = sorted(pd.unique(labels).tolist())
    return features, folds, classes


def render_report(config: dict, result: dict, output_dir: Path) -> None:
    condition = config.get("weighting_condition", "model-specific tuning")
    rows = []
    for model_name in MODEL_NAMES:
        m = result["pooled_metrics"][model_name]
        rows.append(
            f"| {model_name} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | "
            f"{m['balanced_accuracy']:.4f} | {m['f1_weighted']:.4f} |"
        )
    if config["experiment_mode"] == "matched_weight_baseline":
        selection_lines = [
            f"- The class-weight condition is `{condition}` for all three models.",
            "- Hyperparameters are the frozen configuration values; this run is a matched-weight baseline, not the model-specific tuned comparison.",
        ]
    else:
        selection_lines = [
            "- Model hyperparameters and class-weight choices were selected independently inside each outer training fold using grouped inner CV.",
            f"- Inner-CV primary selection metric: `{config['tuning']['scoring']}`; inner folds: {config['tuning']['inner_splits']}; outer held-out folds were not used for selection.",
            "- Per-fold selected parameters and inner scores are stored in `metrics.json`.",
        ]
    report = [
        "# UNSW-NB15 Grouped RF/DT/HistGradientBoosting Evaluation",
        "",
        f"**Weight condition:** `{condition}`  ",
        f"**Execution date (UTC):** {result['completed_utc']}  ",
        f"**Status:** {result['status']}  ",
        "",
        "## Pooled out-of-fold metrics",
        "",
        "| Model | Accuracy | Macro-F1 | Balanced accuracy | Weighted-F1 |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
        "Primary metric is Macro-F1; balanced accuracy is secondary. Full class metrics, supports, confusion matrices, and fold results are in this run directory.",
        "",
        "## Frozen evaluation design",
        "",
        f"- Training source: `{config['training_csv']}`; SHA-256 `{result['training_csv_sha256']}`.",
        f"- Target `{config['target_column']}`; {result['predictor_count']} predictors; identifiers and target fields excluded.",
        f"- Reused saved exact-feature-vector five-fold assignments; groups crossing folds: {result['groups_crossing_folds']}.",
        "- OneHotEncoder uses `handle_unknown='ignore'`; numeric predictors pass through; all transformations fit on each outer training fold only. Dense output is used so HGB, DT, and RF receive the same transformed feature matrix.",
        "- The official test CSV is not read or used. The outer held-out fold is never used for tuning.",
        *selection_lines,
        "",
        "## Limitations",
        "",
        "- Exact-vector grouping does not hold out host, session, campaign, source, or time.",
        "- Results are conditional on this training file and fold allocation.",
        *(
            ["- This matched-weight run does not satisfy a separate model-specific tuning comparison."]
            if config["experiment_mode"] == "matched_weight_baseline"
            else ["- This tuned run is a separate model-specific comparison; its scores should not be pooled with fixed-parameter baselines."]
        ),
        "- Do not compare this run with official test metrics as if they were the same protocol.",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")


def run(config: dict, config_path: Path) -> dict:
    available_before = available_ram_bytes()
    enforce_resource_gate(config, available_before)
    free_disk_before = shutil.disk_usage(ROOT).free
    enforce_disk_gate(config, free_disk_before)
    if config.get("experiment_mode") not in ("matched_weight_baseline", "model_specific_tuning"):
        raise ValueError("experiment_mode must be matched_weight_baseline or model_specific_tuning")
    if config["experiment_mode"] == "matched_weight_baseline" and config.get("weighting_condition") not in ("balanced", "unweighted"):
        raise ValueError("Matched baseline weighting_condition must be 'balanced' or 'unweighted'")
    output_dir = ROOT / config["output_directory"]
    validate_output_path(output_dir)
    training_path = ROOT / config["training_csv"]
    fold_path = ROOT / config["fold_manifest_csv"]
    if not training_path.is_file() or not fold_path.is_file():
        raise FileNotFoundError("Required local training CSV or saved fold manifest is absent")
    training_hash = sha256_file(training_path)
    if training_hash != config["expected_training_csv_sha256"]:
        raise ValueError("Training CSV SHA-256 differs from the frozen configuration")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    frame = pd.read_csv(training_path)
    oof = pd.read_csv(fold_path, dtype={"feature_group_fingerprint_hex": str})
    features, folds, classes = validate_inputs(frame, oof, config)
    target = config["target_column"]
    y = frame[target].astype(str).str.strip().to_numpy()
    categorical = list(config["categorical_columns"])
    numeric = [column for column in features if column not in categorical]
    class_weight = "balanced" if config.get("weighting_condition") == "balanced" else None
    seed_by_fold = {int(k): int(v) for k, v in config["seed_by_fold"].items()}
    predictions = {name: np.empty(len(frame), dtype=object) for name in MODEL_NAMES}
    fold_records: list[dict] = []
    runtime_records: dict[str, list[dict]] = {name: [] for name in MODEL_NAMES}
    tuning_records: dict[str, list[dict]] = {name: [] for name in MODEL_NAMES}
    groups = pd.util.hash_pandas_object(frame[features], index=False).to_numpy(dtype="uint64")
    crossing_groups = int(
        (pd.DataFrame({"group": groups, "fold": folds}).groupby("group")["fold"].nunique() > 1).sum()
    )

    for fold in config["folds"]:
        valid_index = np.flatnonzero(folds == fold)
        train_index = np.flatnonzero(folds != fold)
        X_train = frame.iloc[train_index][features]
        X_valid = frame.iloc[valid_index][features]
        y_train, y_valid = y[train_index], y[valid_index]
        for model_name in MODEL_NAMES:
            model = make_pipeline(
                model_name,
                config["models"][model_name],
                class_weight,
                seed_by_fold[int(fold)],
                categorical,
                numeric,
            )
            fit_started = time.perf_counter()
            tuning_result = None
            if config["experiment_mode"] == "model_specific_tuning":
                model, tuning_result = fit_with_inner_group_search(
                    model,
                    config["models"][model_name],
                    X_train,
                    y_train,
                    groups[train_index],
                    classes,
                    seed_by_fold[int(fold)],
                    config["tuning"],
                )
                tuning_records[model_name].append({"fold": int(fold), **tuning_result})
            else:
                model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - fit_started
            predict_started = time.perf_counter()
            y_pred = model.predict(X_valid).astype(str)
            predict_seconds = time.perf_counter() - predict_started
            predictions[model_name][valid_index] = y_pred
            metrics = metrics_for(y_valid, y_pred, classes)
            fold_record = {"model": model_name, "fold": int(fold), **{k: v for k, v in metrics.items() if k != "per_class"}}
            if tuning_result is not None:
                fold_record["tuning_inner_score"] = tuning_result["best_inner_score"]
                fold_record["tuned_parameters"] = json.dumps(tuning_result["best_params"], sort_keys=True)
            fold_records.append(fold_record)
            runtime_records[model_name].append(
                {"fold": int(fold), "fit_seconds": fit_seconds, "inference_seconds": predict_seconds,
                 "train_rows": int(len(train_index)), "heldout_rows": int(len(valid_index))}
            )
            del model, y_pred
            gc.collect()
        del X_train, X_valid, y_train, y_valid
        gc.collect()

    pooled_metrics = {
        name: metrics_for(y, predictions[name].astype(str), classes)
        for name in MODEL_NAMES
    }
    result = {
        "status": "completed_matched_weight_grouped_baseline" if config["experiment_mode"] == "matched_weight_baseline" else "completed_nested_grouped_tuning",
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": str(config_path.relative_to(ROOT)),
        "training_csv_sha256": training_hash,
        "fold_manifest_sha256": sha256_file(fold_path),
        "training_rows": int(len(frame)),
        "predictor_count": len(features),
        "classes": classes,
        "fold_sizes": {str(fold): int(np.sum(folds == fold)) for fold in config["folds"]},
        "groups_crossing_folds": crossing_groups,
        "experiment_mode": config["experiment_mode"],
        "weighting_condition": config.get("weighting_condition"),
        "class_weight_value": class_weight,
        "minimum_ram_gib": float(config["minimum_available_ram_gib"]),
        "available_ram_before_load_bytes": available_before,
        "minimum_free_disk_gib": float(config["minimum_free_disk_gib"]),
        "free_disk_before_load_bytes": free_disk_before,
        "models": config["models"],
        "pooled_metrics": pooled_metrics,
        "fold_metrics": fold_records,
        "runtime_by_fold": runtime_records,
        "tuning_by_fold": tuning_records,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "limitations": config["limitations"],
    }
    oof_result = pd.DataFrame(
        {
            "training_row_index": np.arange(len(frame), dtype=np.int64),
            "fold": folds,
            "y_true": y,
            **{f"y_pred_{name}": predictions[name].astype(str) for name in MODEL_NAMES},
        }
    )
    oof_result.to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(fold_records).to_csv(output_dir / "fold_metrics.csv", index=False)
    per_class_rows = []
    for model_name in MODEL_NAMES:
        m = pooled_metrics[model_name]
        pd.DataFrame(m["per_class"]).to_csv(output_dir / f"per_class_{model_name}.csv", index=False)
        cm = confusion_matrix(y, predictions[model_name].astype(str), labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).rename_axis("actual").to_csv(
            output_dir / f"confusion_matrix_{model_name}.csv"
        )
        for item in m["per_class"]:
            per_class_rows.append({"model": model_name, **item})
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_metrics.csv", index=False)
    (output_dir / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    render_report(config, result, output_dir)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True,
        help="Path to one frozen balanced/unweighted config; each config writes to its own directory.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        result = run(config, config_path)
    except ResourceGateError as exc:
        print(json.dumps({"status": "blocked_resource_gate", "reason": str(exc)}, indent=2))
        return 2
    print(json.dumps({"status": result["status"], "output_directory": config["output_directory"],
                      "pooled_metrics": {k: {m: v for m, v in values.items() if m != "per_class"}
                                         for k, values in result["pooled_metrics"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
