"""Run calibration/abstention evaluation with an exact-vector internal test.

The official UNSW-NB15 testing CSV is deliberately not opened by this script.
The experiment uses only the official training CSV, with a locked group-
disjoint fit/calibration/validation/internal-test partition. It refuses an
existing output directory and does not save or overwrite a model.
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from train_unsw_multiclass import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    NON_FEATURE_COLUMNS,
    build_model,
)
from run_unsw_calibration_abstention import (  # noqa: E402
    ece,
    multiclass_brier,
    probability_metrics,
    reliability_rows,
    select_abstention_threshold,
)

CONFIG_PATH = ROOT / "configs/unsw_calibration_abstention_v3.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_conflict_summary(groups: np.ndarray, labels: pd.Series) -> dict:
    frame = pd.DataFrame({"group": groups, "label": labels.to_numpy()})
    class_counts = frame.groupby("group", sort=False)["label"].nunique()
    conflicting = set(class_counts[class_counts > 1].index.tolist())
    row_mask = frame["group"].isin(conflicting)
    return {
        "feature_vector_groups_with_conflicting_labels": len(conflicting),
        "rows_in_conflicting_feature_vector_groups": int(row_mask.sum()),
        "rows_retained": int(len(frame)),
    }


def make_split_report(
    y: pd.Series,
    groups: np.ndarray,
    partitions: dict[str, np.ndarray],
) -> dict:
    group_sets = {
        name: set(groups[indices].tolist()) for name, indices in partitions.items()
    }
    names = list(partitions)
    crossings = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            crossings[f"{left}__{right}"] = len(group_sets[left] & group_sets[right])
    if any(crossings.values()):
        raise RuntimeError(f"Exact feature groups cross partitions: {crossings}")

    all_classes = set(y.unique())
    report = {}
    for name, indices in partitions.items():
        split_labels = y.iloc[indices]
        present = set(split_labels.unique())
        if present != all_classes:
            raise ValueError(
                f"{name} partition misses classes: {sorted(all_classes - present)}"
            )
        report[name] = {
            "rows": int(len(indices)),
            "exact_feature_groups": int(len(group_sets[name])),
            "class_counts": {
                str(label): int(count)
                for label, count in split_labels.value_counts().sort_index().items()
            },
            "conflict_summary": exact_conflict_summary(groups[indices], split_labels),
        }
    return {"partitions": report, "pairwise_exact_group_crossings": crossings}


def coverage_curve(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
    thresholds: np.ndarray,
    split: str,
) -> list[dict]:
    predictions = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    rows = []
    for threshold in thresholds:
        accepted = confidence >= float(threshold)
        rejected = ~accepted
        accepted_predictions = predictions[accepted]
        accepted_truth = y_true[accepted]
        rows.append(
            {
                "split": split,
                "threshold_from_validation_confidence": float(threshold),
                "total_rows": int(len(y_true)),
                "accepted_rows": int(accepted.sum()),
                "rejected_rows": int(rejected.sum()),
                "coverage": float(accepted.mean()),
                "accuracy_accepted": (
                    float(accuracy_score(accepted_truth, accepted_predictions))
                    if accepted.any()
                    else None
                ),
                "balanced_accuracy_accepted": (
                    float(balanced_accuracy_score(accepted_truth, accepted_predictions))
                    if accepted.any()
                    else None
                ),
                "macro_f1_accepted": (
                    float(
                        f1_score(
                            accepted_truth,
                            accepted_predictions,
                            labels=classes,
                            average="macro",
                            zero_division=0,
                        )
                    )
                    if accepted.any()
                    else None
                ),
                "selective_error": (
                    float(1.0 - accuracy_score(accepted_truth, accepted_predictions))
                    if accepted.any()
                    else None
                ),
            }
        )
    return rows


def main() -> None:
    total_start = time.perf_counter()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    source_path = ROOT / config["data"]["source_csv"]
    seed = int(config["seed"])
    print(f"Loading source training CSV only: {source_path.relative_to(ROOT)}")
    source = pd.read_csv(source_path, low_memory=False)
    features = [column for column in source.columns if column not in NON_FEATURE_COLUMNS]
    target = config["data"]["target"]
    if len(features) != 42:
        raise ValueError(f"Expected 42 UNSW predictors, found {len(features)}")
    X = source[features]
    y = source[target].astype(str).str.strip()
    if X.isna().any().any():
        raise ValueError("Missing predictors prevent exact-vector grouping.")

    print("Fingerprinting exact predictor vectors and fixing seven group folds...")
    groups, _ = make_exact_groups(X)
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups=groups))
    partitions = {
        "fit": np.concatenate([folds[index][1] for index in (3, 4, 5, 6)]),
        "calibration": folds[0][1],
        "validation": folds[1][1],
        "internal_group_test": folds[2][1],
    }
    split_info = make_split_report(y, groups, partitions)
    print("Preflight passed: all classes present; zero identical-vector crossings.")

    numeric = [column for column in features if column not in CATEGORICAL_COLUMNS]
    model = build_model("random_forest", "balanced", seed, numeric)
    fit_idx = partitions["fit"]
    fit_start = time.perf_counter()
    model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
    fit_seconds = time.perf_counter() - fit_start
    classes = [str(label) for label in model.named_steps["classifier"].classes_]
    if set(classes) != set(y.unique()):
        raise ValueError("Fitted model class set differs from the source labels.")
    print(f"Random Forest fit completed in {fit_seconds:.3f} seconds.")

    calibration_idx = partitions["calibration"]
    validation_idx = partitions["validation"]
    y_validation = y.iloc[validation_idx].to_numpy()
    raw_validation = model.predict_proba(X.iloc[validation_idx])
    validation_results = {
        "uncalibrated": probability_metrics(y_validation, raw_validation, classes)
    }
    validation_reliability = reliability_rows(
        y_validation, raw_validation, classes, "uncalibrated", "validation"
    )

    calibrators = {}
    calibration_fit_seconds = {}
    for method in config["calibration_methods"]:
        calibration_start = time.perf_counter()
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(model), method=method
        )
        calibrator.fit(
            X.iloc[calibration_idx], y.iloc[calibration_idx].to_numpy()
        )
        calibration_fit_seconds[method] = time.perf_counter() - calibration_start
        probabilities = calibrator.predict_proba(X.iloc[validation_idx])
        validation_results[method] = probability_metrics(
            y_validation, probabilities, classes
        )
        validation_reliability.extend(
            reliability_rows(y_validation, probabilities, classes, method, "validation")
        )
        calibrators[method] = calibrator

    tie_priority = {"temperature": 0, "sigmoid": 1, "isotonic": 2}
    selected_method = min(
        config["calibration_methods"],
        key=lambda method: (
            validation_results[method]["multiclass_brier_score"],
            tie_priority.get(method, 99),
        ),
    )
    selected_validation = calibrators[selected_method].predict_proba(
        X.iloc[validation_idx]
    )
    confidence_validation = selected_validation.max(axis=1)
    validation_thresholds = np.unique(
        np.quantile(confidence_validation, np.linspace(0.0, 1.0, 101))
    )
    validation_curve = coverage_curve(
        y_validation,
        selected_validation,
        classes,
        validation_thresholds,
        "validation",
    )
    threshold_result = select_abstention_threshold(
        [
            {
                "threshold": row["threshold_from_validation_confidence"],
                "coverage": row["coverage"],
                "selective_risk": row["selective_error"],
            }
            for row in validation_curve
        ],
        float(config["abstention"]["minimum_coverage"]),
    )
    frozen_threshold = float(threshold_result["threshold"])
    selected_validation_operating_point = next(
        row
        for row in validation_curve
        if row["threshold_from_validation_confidence"] == frozen_threshold
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config_used.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (output_dir / "frozen_threshold.json").write_text(
        json.dumps(
            {
                "status": "FROZEN_BEFORE_TEST_EVALUATION",
                "selected_calibration_method": selected_method,
                "threshold": frozen_threshold,
                "selected_on": "validation partition only",
                "validation_operating_point": selected_validation_operating_point,
                "minimum_validation_coverage": config["abstention"]["minimum_coverage"],
                "no_test_labels_consulted": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "partition": name,
                "class": label,
                "count": count,
                "rows": split_info["partitions"][name]["rows"],
                "exact_feature_groups": split_info["partitions"][name]["exact_feature_groups"],
            }
            for name, part in split_info["partitions"].items()
            for label, count in part["class_counts"].items()
        ]
    ).to_csv(output_dir / "split_class_counts.csv", index=False)

    # The held-out internal group test is first scored only after threshold freeze.
    test_idx = partitions["internal_group_test"]
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx].to_numpy()
    raw_test = model.predict_proba(X_test)
    calibrated_test = calibrators[selected_method].predict_proba(X_test)

    test_results = {
        "uncalibrated": probability_metrics(y_test, raw_test, classes),
        selected_method: probability_metrics(y_test, calibrated_test, classes),
    }
    calibrated_confidence_test = calibrated_test.max(axis=1)
    test_at_frozen_threshold = coverage_curve(
        y_test,
        calibrated_test,
        classes,
        np.asarray([frozen_threshold]),
        "internal_group_test",
    )[0]

    # All curve thresholds are derived from validation scores, then evaluated once on test.
    test_curve = coverage_curve(
        y_test,
        calibrated_test,
        classes,
        validation_thresholds,
        "internal_group_test",
    )
    all_curve_rows = validation_curve + test_curve
    pd.DataFrame(all_curve_rows).to_csv(
        output_dir / "coverage_accuracy_curve.csv", index=False
    )
    pd.DataFrame(validation_reliability).to_csv(
        output_dir / "validation_reliability_bins.csv", index=False
    )
    test_reliability = reliability_rows(
        y_test, raw_test, classes, "uncalibrated", "internal_group_test"
    ) + reliability_rows(
        y_test, calibrated_test, classes, selected_method, "internal_group_test"
    )
    pd.DataFrame(test_reliability).to_csv(
        output_dir / "internal_test_reliability_bins.csv", index=False
    )

    prediction = np.asarray(classes, dtype=object)[calibrated_test.argmax(axis=1)]
    test_confidence = calibrated_test.max(axis=1)
    accepted = test_confidence >= frozen_threshold
    prediction_frame = pd.DataFrame(
        {
            "source_training_row_index": test_idx,
            "true_attack_category": y_test,
            "predicted_attack_category": prediction,
            "maximum_calibrated_probability": test_confidence,
            "accepted_by_frozen_threshold": accepted,
        }
    )
    for column_index, label in enumerate(classes):
        prediction_frame[f"probability_{label}"] = calibrated_test[:, column_index]
    prediction_frame.to_csv(output_dir / "internal_group_test_predictions.csv", index=False)

    for method, metrics in test_results.items():
        cm = pd.DataFrame(
            metrics["confusion_matrix"], index=classes, columns=classes
        )
        cm.index.name = "actual"
        cm.to_csv(output_dir / f"confusion_{method}.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    for method, probabilities in (("uncalibrated", raw_test), (selected_method, calibrated_test)):
        rows = reliability_rows(y_test, probabilities, classes, method, "internal_group_test")
        top_rows = [row for row in rows if "class" not in row]
        ax.plot(
            [row["mean_confidence"] for row in top_rows],
            [row["accuracy"] for row in top_rows],
            marker="o",
            label=method,
        )
    ax.plot([0, 1], [0, 1], "--", color="gray", label="ideal")
    ax.set(
        xlabel="Mean top-label confidence",
        ylabel="Accuracy",
        title="UNSW-NB15 exact-vector-disjoint internal test reliability",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "internal_test_reliability_diagram.png", dpi=180)
    plt.close(fig)

    report = {
        "experiment": config["experiment"],
        "status": "VERIFIED EXPERIMENT",
        "evaluation_unit": "attack-category classification, not operational severity",
        "data_file": config["data"]["source_csv"],
        "data_sha256": sha256(source_path),
        "official_test_csv_used": False,
        "configuration_sha256": sha256(CONFIG_PATH),
        "script_sha256": sha256(Path(__file__).resolve()),
        "python_sklearn_pandas_numpy": {
            "python": sys.version,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "seed": seed,
        "predictor_count": len(features),
        "predictor_names": features,
        "split_method": config["data"]["partition_method"],
        "split_report": split_info,
        "selected_calibration_method_by_validation_brier": selected_method,
        "validation_metrics_by_method": validation_results,
        "validation_operating_point": selected_validation_operating_point,
        "test_threshold": frozen_threshold,
        "internal_group_test_metrics": test_results,
        "internal_group_test_at_frozen_threshold": test_at_frozen_threshold,
        "coverage_curve_thresholds_source": "validation confidence quantiles only; fixed before test scoring",
        "internal_group_test_coverage_curve_rows": len(test_curve),
        "calibration_fit_seconds": calibration_fit_seconds,
        "random_forest_fit_seconds": fit_seconds,
        "total_elapsed_seconds": round(time.perf_counter() - total_start, 3),
        "limitations": [
            "The internal group test is carved from the official training file; it is not the official UNSW test benchmark.",
            "Exact duplicate predictor vectors are kept together; conflicting labels remain intact and are quantified.",
            "The smallest class is rare, so calibration and per-class estimates for it are uncertain.",
            "Calibration and abstention apply only to attack-category classifier scores, not severity, Gemini confidence, or ATT&CK applicability.",
            "Group disjointness controls exact predictor-vector repeats only; it does not establish source/session/campaign independence.",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("CALIBRATION / ABSTENTION EXPERIMENT COMPLETE")
    print(f"Status: {report['status']}")
    print(f"Selected calibrator (validation multiclass Brier): {selected_method}")
    print(f"Frozen validation threshold: {frozen_threshold:.8f}")
    print("Internal group-test calibrated metrics:")
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "multiclass_brier_score", "top_label_ece_15_equal_width_bins", "classwise_ece_15_equal_width_bins_macro"):
        print(f"  {name}: {test_results[selected_method][name]:.6f}")
    print("Accepted/rejected at frozen threshold:")
    print(json.dumps({key: test_at_frozen_threshold[key] for key in ("total_rows", "accepted_rows", "rejected_rows", "coverage", "accuracy_accepted", "macro_f1_accepted", "selective_error")}, indent=2))
    print(f"Group crossings: {sum(split_info['pairwise_exact_group_crossings'].values())}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
