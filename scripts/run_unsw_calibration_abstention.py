"""Run a leakage-aware calibration and abstention study for UNSW RF.

This is separate from the saved official results. It fits a new estimator on
three folds of the official training file, calibrates on a fourth, chooses a
selective threshold on the fifth, and scores the official test once. Exact
feature vectors stay within a single training fold. The script is not run
automatically because it performs several model fits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "unsw_calibration_abstention.json"
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from train_unsw_multiclass import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    NON_FEATURE_COLUMNS,
    build_model,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def multiclass_brier(y_true, probabilities, classes) -> float:
    lookup = {label: index for index, label in enumerate(classes)}
    truth = np.zeros_like(probabilities, dtype=float)
    for row_index, label in enumerate(y_true):
        truth[row_index, lookup[label]] = 1.0
    return float(np.mean(np.sum((probabilities - truth) ** 2, axis=1)))


def ece(confidence, correct, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(confidence)
    result = 0.0
    for index in range(bins):
        mask = (confidence >= edges[index]) & (
            confidence <= edges[index + 1] if index == bins - 1
            else confidence < edges[index + 1]
        )
        if mask.any():
            result += mask.sum() / total * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return float(result)


def probability_metrics(y_true, probabilities, classes) -> dict:
    predictions = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predictions == np.asarray(y_true, dtype=object)
    classwise = [
        ece(probabilities[:, index], np.asarray(y_true) == label)
        for index, label in enumerate(classes)
    ]
    return {
        "multiclass_brier_score": multiclass_brier(y_true, probabilities, classes),
        "top_label_ece_15_equal_width_bins": ece(confidence, correct, bins=15),
        "classwise_ece_15_equal_width_bins_macro": float(np.mean(classwise)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "per_class": classification_report(
            y_true, predictions, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=classes).tolist(),
    }


def reliability_rows(y_true, probabilities, classes, method: str, split: str) -> list[dict]:
    predictions = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predictions == np.asarray(y_true, dtype=object)
    edges = np.linspace(0.0, 1.0, 16)
    rows = []
    for index in range(15):
        mask = (confidence >= edges[index]) & (
            confidence <= edges[index + 1] if index == 14 else confidence < edges[index + 1]
        )
        if mask.any():
            rows.append({
                "method": method,
                "split": split,
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            })
    for class_index, label in enumerate(classes):
        class_prob = probabilities[:, class_index]
        positive = np.asarray(y_true, dtype=object) == label
        for index in range(15):
            mask = (class_prob >= edges[index]) & (
                class_prob <= edges[index + 1] if index == 14 else class_prob < edges[index + 1]
            )
            if mask.any():
                rows.append({
                    "method": method,
                    "split": split,
                    "class": str(label),
                    "bin_lower": float(edges[index]),
                    "bin_upper": float(edges[index + 1]),
                    "count": int(mask.sum()),
                    "mean_confidence": float(class_prob[mask].mean()),
                    "accuracy": float(positive[mask].mean()),
                })
    return rows


def risk_coverage_rows(y_true, probabilities, classes, method: str, split: str) -> list[dict]:
    class_lookup = {label: index for index, label in enumerate(classes)}
    predictions = probabilities.argmax(axis=1)
    y_index = np.asarray([class_lookup[label] for label in y_true], dtype=int)
    confidence = probabilities.max(axis=1)
    thresholds = np.unique(np.quantile(confidence, np.linspace(0.0, 1.0, 101)))
    rows = []
    for threshold in thresholds:
        selected = confidence >= threshold
        if selected.any():
            rows.append({
                "method": method,
                "split": split,
                "threshold": float(threshold),
                "covered": int(selected.sum()),
                "coverage": float(selected.mean()),
                "selective_risk": float(1.0 - np.mean(predictions[selected] == y_index[selected])),
            })
    return rows


def select_abstention_threshold(rows: list[dict], min_coverage: float) -> dict:
    feasible = [row for row in rows if row["coverage"] >= min_coverage]
    if not feasible:
        raise ValueError("Validation confidence values cannot meet configured minimum coverage.")
    return min(feasible, key=lambda row: (row["selective_risk"], -row["coverage"], row["threshold"]))


def selective_performance(y_true, probabilities, classes, threshold: float) -> dict:
    """Summarize accepted and rejected rows at a threshold fixed elsewhere."""
    confidence = probabilities.max(axis=1)
    accepted = confidence >= threshold
    predictions = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    accepted_metrics = (
        probability_metrics(np.asarray(y_true)[accepted], probabilities[accepted], classes)
        if accepted.any()
        else None
    )
    rejected_metrics = (
        probability_metrics(np.asarray(y_true)[~accepted], probabilities[~accepted], classes)
        if (~accepted).any()
        else None
    )
    return {
        "threshold_selected_on_validation": float(threshold),
        "total_rows": int(len(y_true)),
        "accepted_rows": int(accepted.sum()),
        "rejected_rows": int((~accepted).sum()),
        "coverage": float(accepted.mean()) if len(accepted) else None,
        "accepted_performance": accepted_metrics,
        "rejected_subset_performance_diagnostic": rejected_metrics,
        "selection_note": "Threshold was selected on the validation partition only; rejected-subset metrics are descriptive diagnostics.",
    }


def split_report(labels, groups, fit_idx, calibration_idx, validation_idx) -> dict:
    partitions = {
        "fit": fit_idx,
        "calibration": calibration_idx,
        "validation": validation_idx,
    }
    group_sets = {name: set(groups[index].tolist()) for name, index in partitions.items()}
    names = list(partitions)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if group_sets[left] & group_sets[right]:
                raise RuntimeError(f"Exact feature groups cross {left}/{right} partitions.")
    all_classes = set(labels.unique())
    report = {}
    for name, indices in partitions.items():
        present = set(labels.iloc[indices].unique())
        if present != all_classes:
            raise ValueError(
                f"{name} split is missing classes: {sorted(all_classes - present)}"
            )
        report[name] = {
            "rows": int(len(indices)),
            "groups": int(len(group_sets[name])),
            "class_counts": {
                str(key): int(value)
                for key, value in labels.iloc[indices].value_counts().sort_index().items()
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = args.output_dir or ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")

    train_path = ROOT / config["data"]["training_csv"]
    test_path = ROOT / config["data"]["official_test_csv"]
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    features = [column for column in train.columns if column not in NON_FEATURE_COLUMNS]
    numeric = [column for column in features if column not in CATEGORICAL_COLUMNS]
    X = train[features]
    y = train[config["data"]["target"]].astype(str).str.strip()
    X_test = test[features]
    y_test = test[config["data"]["target"]].astype(str).str.strip()
    if set(y_test.unique()) != set(y.unique()):
        raise ValueError("Official test class set differs from training class set.")
    groups, _ = make_exact_groups(X)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config["seed"])
    folds = list(splitter.split(X, y, groups=groups))
    calibration_idx = folds[0][1]
    validation_idx = folds[1][1]
    fit_idx = np.concatenate([folds[2][1], folds[3][1], folds[4][1]])
    split_info = split_report(y, groups, fit_idx, calibration_idx, validation_idx)

    model = build_model("random_forest", "balanced", config["seed"], numeric)
    start = time.perf_counter()
    model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    fit_seconds = time.perf_counter() - start
    classes = list(model.named_steps["classifier"].classes_)
    if set(classes) != set(y.unique()):
        raise ValueError("Fitted model class set differs from the training labels.")

    methods = {}
    validation_scores = {}
    validation_rows = []
    test_rows = []
    val_true = y.iloc[validation_idx].to_numpy()
    test_true = y_test.to_numpy()
    uncal_val = model.predict_proba(X.iloc[validation_idx])
    uncal_test = model.predict_proba(X_test)
    validation_scores["uncalibrated"] = probability_metrics(val_true, uncal_val, classes)
    validation_rows.extend(reliability_rows(val_true, uncal_val, classes, "uncalibrated", "validation"))
    validation_risk = risk_coverage_rows(val_true, uncal_val, classes, "uncalibrated", "validation")

    for method in config["calibration_methods"]:
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(model), method=method
        )
        calibrator.fit(
            X.iloc[calibration_idx],
            y.iloc[calibration_idx].to_numpy(),
        )
        val_probability = calibrator.predict_proba(X.iloc[validation_idx])
        validation_scores[method] = probability_metrics(val_true, val_probability, classes)
        validation_rows.extend(reliability_rows(val_true, val_probability, classes, method, "validation"))
        methods[method] = calibrator

    priority = {"temperature": 0, "sigmoid": 1, "isotonic": 2}
    selected_method = min(
        config["calibration_methods"],
        key=lambda method: (
            validation_scores[method]["multiclass_brier_score"],
            priority.get(method, 99),
        ),
    )
    selected_validation_probability = methods[selected_method].predict_proba(X.iloc[validation_idx])
    validation_risk_selected = risk_coverage_rows(
        val_true, selected_validation_probability, classes, selected_method, "validation"
    )
    threshold_result = select_abstention_threshold(
        validation_risk_selected, config["abstention"]["minimum_coverage"]
    )

    test_scores = {"uncalibrated": probability_metrics(test_true, uncal_test, classes)}
    test_rows.extend(reliability_rows(test_true, uncal_test, classes, "uncalibrated", "official_test"))
    test_risk_rows = risk_coverage_rows(test_true, uncal_test, classes, "uncalibrated", "official_test")
    selected_test_probability = methods[selected_method].predict_proba(X_test)
    test_scores[selected_method] = probability_metrics(test_true, selected_test_probability, classes)
    test_rows.extend(reliability_rows(test_true, selected_test_probability, classes, selected_method, "official_test"))
    selected_test_risk = risk_coverage_rows(test_true, selected_test_probability, classes, selected_method, "official_test")
    threshold = float(threshold_result["threshold"])
    test_confidence = selected_test_probability.max(axis=1)
    test_selected = test_confidence >= threshold
    chosen_test_row = selective_performance(
        test_true, selected_test_probability, classes, threshold
    )
    if test_selected.any():
        chosen_test_row["selective_risk"] = float(1.0 - accuracy_score(
            test_true[test_selected],
            np.asarray(classes, dtype=object)[selected_test_probability[test_selected].argmax(axis=1)],
        ))
    else:
        chosen_test_row["selective_risk"] = None

    output_dir.mkdir(parents=True, exist_ok=True)
    all_reliability = pd.DataFrame(validation_rows + test_rows)
    all_reliability.to_csv(output_dir / "reliability_bins.csv", index=False)
    pd.DataFrame(validation_risk + validation_risk_selected + test_risk_rows + selected_test_risk).to_csv(
        output_dir / "risk_coverage_curve.csv", index=False
    )
    pd.DataFrame([
        {"method": name, "split": "validation", **{
            key: value for key, value in metrics.items()
            if key not in {"per_class", "confusion_matrix"}
        }} for name, metrics in validation_scores.items()
    ]).to_csv(output_dir / "calibration_method_validation.csv", index=False)

    prediction_rows = []
    for method, probabilities in (("uncalibrated", uncal_test), (selected_method, selected_test_probability)):
        predictions = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
        confidence = probabilities.max(axis=1)
        for row_index in range(len(test)):
            record = {
                "source_row_index": row_index,
                "method": method,
                "true_label": y_test.iloc[row_index],
                "predicted_label": predictions[row_index],
                "maximum_probability": float(confidence[row_index]),
                "threshold_selected_on_validation": threshold if method == selected_method else None,
                "abstain": bool(method == selected_method and confidence[row_index] < threshold),
            }
            record.update({f"probability_{label}": float(probabilities[row_index, index]) for index, label in enumerate(classes)})
            prediction_rows.append(record)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "official_test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    for method in ("uncalibrated", selected_method):
        points = [row for row in test_rows if row["method"] == method and "class" not in row]
        ax.plot([row["mean_confidence"] for row in points], [row["accuracy"] for row in points], marker="o", label=method)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="ideal")
    ax.set(xlabel="Mean top-label confidence", ylabel="Accuracy", title="UNSW-NB15 test reliability (equal-width bins)", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "reliability_diagram.png", dpi=180)
    plt.close(fig)

    test_groups, _ = make_exact_groups(X_test)
    fit_group_set = set(groups[fit_idx].tolist())
    report = {
        "experiment": config["experiment"],
        "status": "executed",
        "training_sha256": sha256_file(train_path),
        "official_test_sha256": sha256_file(test_path),
        "config_sha256": sha256_file(CONFIG_PATH),
        "python_sklearn_pandas_numpy": {
            "python": sys.version,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "split_counts": split_info,
        "selected_calibration_method_by_validation_brier": selected_method,
        "validation_metrics_by_method": validation_scores,
        "test_metrics": test_scores,
        "abstention_threshold_selected_on_validation": threshold,
        "validation_selected_operating_point": threshold_result,
        "official_test_operating_point": chosen_test_row,
        "fit_seconds": round(fit_seconds, 3),
        "official_test_group_overlap_with_fit": int(sum(group in fit_group_set for group in test_groups)),
        "official_test_rows_with_feature_vector_in_fit": int(np.isin(test_groups, list(fit_group_set)).sum()),
        "known_official_split_limitation": "The official test contains repeated 42-feature vectors and conflicting labels; this is the official-split calibration diagnostic, not an unseen-vector estimate.",
        "probability_notes": [
            "Raw Random Forest predict_proba scores are uncalibrated until measured against held-out labels.",
            "The multiclass Brier score is mean per-row sum of squared one-hot probability errors.",
            "Top-label ECE and macro classwise one-vs-rest ECE use 15 equal-width bins; ECE depends on binning and class prevalence.",
            "Isotonic calibration can overfit when calibration support is limited; per-class support must be inspected.",
            "This study calibrates attack-category probabilities only, not operational severity, Gemini confidence, or ATT&CK mapping confidence.",
            "Threshold maximizes selective accuracy subject to the predeclared validation coverage floor; test data do not select it.",
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_method": selected_method,
        "threshold": threshold,
        "validation_operating_point": threshold_result,
        "test_metrics": {key: {
            metric: value for metric, value in result.items()
            if metric not in {"per_class", "confusion_matrix"}
        } for key, result in test_scores.items()},
        "output_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
