"""Run an isolated UNSW model comparison with vector-grouped validation.

The training file alone is used to select each model's class-weight setting.
Exact 42-feature vectors are kept together in that validation split. Each
selected configuration is then fitted to the complete official training file
and evaluated once on the official test file. The official test still has
known exact-vector overlap with training; outputs disclose that limitation.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/unsw_model_comparison_v1.json"
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from train_unsw_multiclass import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    NON_FEATURE_COLUMNS,
    build_model,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_hist_gradient_boosting(seed: int) -> Pipeline:
    """Dense one-hot pipeline suitable for sklearn's histogram booster."""
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer(
        [("categorical", categorical, CATEGORICAL_COLUMNS)],
        remainder="passthrough",
        sparse_threshold=0.0,
    )
    classifier = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def make_model(name: str, weight_mode: str, seed: int, numeric: list[str]) -> Pipeline:
    if name == "hist_gradient_boosting":
        return build_hist_gradient_boosting(seed)
    return build_model(name, weight_mode, seed, numeric)


def fit_model(model: Pipeline, name: str, weight_mode: str, X, y) -> None:
    if name == "hist_gradient_boosting" and weight_mode == "balanced":
        weights = compute_sample_weight(class_weight="balanced", y=y)
        model.fit(X, y, classifier__sample_weight=weights)
    else:
        model.fit(X, y)


def metrics_for(y_true, y_pred, classes: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=classes, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, labels=classes, average="weighted", zero_division=0
        )),
        "per_class": classification_report(
            y_true, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def choose_group_validation_split(X, y, groups, seed: int, folds: int):
    expected = set(y.unique())
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold_number, (fit_idx, val_idx) in enumerate(splitter.split(X, y, groups)):
        if set(y.iloc[fit_idx].unique()) == expected and set(y.iloc[val_idx].unique()) == expected:
            if set(groups[fit_idx]).isdisjoint(set(groups[val_idx])):
                return fit_idx, val_idx, fold_number
    raise ValueError(
        "Could not construct a grouped validation fold containing every class "
        "in both partitions. Do not fall back to row-wise stratification."
    )


def save_figures(summary: pd.DataFrame, per_class: pd.DataFrame,
                 matrices: dict[str, np.ndarray], classes: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, metric, label in zip(
        axes, ("macro_f1", "balanced_accuracy"), ("Macro F1", "Balanced accuracy")
    ):
        ordered = summary.sort_values(metric, ascending=False)
        ax.bar(ordered["model"].str.replace("_", " "), ordered[metric], color="#2563eb")
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
        ax.set_title(label + " (official test split)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    model_names = list(matrices)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    for ax, name in zip(axes.flat, model_names):
        matrix = matrices[name]
        image = ax.imshow(matrix, cmap="Blues", aspect="auto")
        ax.set_title(name.replace("_", " ").title())
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    per_class.to_csv(out / "per_class_metrics.csv", index=False)


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = config["data"]
    train_path = ROOT / data["training_csv"]
    test_path = ROOT / data["official_test_csv"]
    output_dir = ROOT / config["output_directory"]
    model_dir = ROOT / config["model_directory"]
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    if model_dir.exists() and any(model_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty model directory: {model_dir}")

    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    if set(train.columns) != set(test.columns):
        raise ValueError("Training/test schemas differ.")
    feature_columns = [c for c in train.columns if c not in NON_FEATURE_COLUMNS]
    if len(feature_columns) != 42:
        raise ValueError(f"Expected 42 predictors after exclusions; found {len(feature_columns)}")
    missing_categorical = set(CATEGORICAL_COLUMNS) - set(feature_columns)
    if missing_categorical:
        raise ValueError(f"Missing categorical predictor columns: {sorted(missing_categorical)}")

    X_train = train[feature_columns]
    y_train = train[data["target"]].astype(str).str.strip()
    X_test = test[feature_columns]
    y_test = test[data["target"]].astype(str).str.strip()
    classes = sorted(y_train.unique().tolist())
    if set(y_test.unique()) != set(classes):
        raise ValueError("Official test class set differs from training class set.")
    groups, _ = make_exact_groups(X_train)
    fit_idx, validation_idx, selected_fold = choose_group_validation_split(
        X_train, y_train, groups, int(config["seed"]), int(config["validation_folds"])
    )

    model_families = config["model_families"]
    weight_modes = config["class_weight_options"]
    validation_rows = []
    selected_modes: dict[str, str] = {}
    for family in model_families:
        candidates = []
        for weight_mode in weight_modes:
            model = make_model(family, weight_mode, int(config["seed"]),
                               [c for c in feature_columns if c not in CATEGORICAL_COLUMNS])
            start = time.perf_counter()
            fit_model(model, family, weight_mode, X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            prediction = model.predict(X_train.iloc[validation_idx])
            duration = time.perf_counter() - start
            score = float(f1_score(
                y_train.iloc[validation_idx], prediction, labels=classes,
                average="macro", zero_division=0,
            ))
            row = {
                "model": family, "class_weight": weight_mode,
                "validation_macro_f1": score,
                "validation_rows": int(len(validation_idx)),
                "fit_validation_seconds": round(duration, 3),
                "validation_fold": int(selected_fold),
            }
            validation_rows.append(row)
            candidates.append(row)
        selected_modes[family] = max(
            candidates, key=lambda row: (row["validation_macro_f1"], row["class_weight"] == "default")
        )["class_weight"]

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation_rows).to_csv(output_dir / "validation_selection.csv", index=False)

    summary_rows = []
    per_class_rows = []
    predictions = pd.DataFrame({
        "source_test_row_index": np.arange(len(test)),
        "true_label": y_test,
    })
    matrices = {}
    model_specs = {}
    for family in model_families:
        mode = selected_modes[family]
        model = make_model(family, mode, int(config["seed"]),
                           [c for c in feature_columns if c not in CATEGORICAL_COLUMNS])
        start = time.perf_counter()
        fit_model(model, family, mode, X_train, y_train)
        fit_seconds = time.perf_counter() - start
        y_pred = model.predict(X_test)
        result = metrics_for(y_test, y_pred, classes)
        row = {key: value for key, value in result.items()
               if key not in {"per_class", "confusion_matrix"}}
        row.update({"model": family, "class_weight": mode,
                    "training_seconds": round(fit_seconds, 3)})
        summary_rows.append(row)
        predictions[f"{family}_prediction"] = y_pred
        matrices[family] = np.asarray(result["confusion_matrix"], dtype=int)
        pd.DataFrame(matrices[family], index=classes, columns=classes).to_csv(
            output_dir / f"confusion_matrix_{family}.csv"
        )
        for class_name in classes:
            report = result["per_class"][class_name]
            per_class_rows.append({
                "model": family, "class": class_name,
                "precision": report["precision"], "recall": report["recall"],
                "f1": report["f1-score"], "support": int(report["support"]),
            })
        model_path = model_dir / f"{family}.joblib"
        joblib.dump(model, model_path)
        model_specs[family] = {
            "selected_class_weight": mode,
            "model_file": str(model_path.relative_to(ROOT)),
            "model_sha256": sha256_file(model_path),
            "parameters": model.named_steps["classifier"].get_params(deep=False),
        }

    summary = pd.DataFrame(summary_rows)
    per_class = pd.DataFrame(per_class_rows)
    summary.to_csv(output_dir / "test_metrics.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    save_figures(summary, per_class, matrices, classes, output_dir)

    train_groups = set(groups.tolist())
    test_groups, _ = make_exact_groups(X_test)
    overlap_rows = int(np.isin(test_groups, list(train_groups)).sum())
    report = {
        "experiment": config["experiment"],
        "status": "executed",
        "seed": int(config["seed"]),
        "training_sha256": sha256_file(train_path),
        "official_test_sha256": sha256_file(test_path),
        "config_sha256": sha256_file(CONFIG_PATH),
        "environment": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "features": {"predictor_count": len(feature_columns), "predictor_columns": feature_columns,
                     "excluded_columns": NON_FEATURE_COLUMNS},
        "validation": {
            "policy": "One stratified group fold from training file; exact feature vectors kept in one partition.",
            "selected_fold": int(selected_fold), "fit_rows": int(len(fit_idx)),
            "validation_rows": int(len(validation_idx)),
            "fit_validation_group_overlap": 0,
            "selected_class_weight_by_model": selected_modes,
            "selection_metric": "validation macro F1; ties prefer unweighted class losses",
        },
        "official_test": {
            "rows": int(len(test)), "feature_vector_overlap_rows_with_training": overlap_rows,
            "note": "Each selected model was evaluated once on the official test. Exact-vector overlap and conflicting labels mean this is an official-split benchmark, not a previously-unseen-vector estimate.",
        },
        "models": model_specs,
        "limitations": [
            "The official test split contains exact feature-vector overlap and conflicting labels with training, so results must be interpreted with the documented overlap caveat.",
            "The group validation fold prevents identical predictor vectors crossing the training/validation boundary; it is one split and not a confidence interval.",
            "HistGradientBoosting uses a fixed 100 iterations without early stopping, avoiding row-wise internal validation leakage; this is a reproducible baseline, not a tuned optimum.",
            "Class-weight setting selection is based only on grouped validation macro F1; official test scores do not select a winner.",
        ],
    }
    (output_dir / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
