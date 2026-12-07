"""Audit calibration predictions on exact-feature-disjoint official-test rows.

This read-only analysis does not fit a model or modify existing experiment
artifacts. It verifies exact 42-feature groups against each training partition,
then reports both the full official-test overlap and metrics on test rows whose
feature vectors are absent from the entire official training file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        selected = (confidence >= edges[index]) & (
            confidence <= edges[index + 1]
            if index == bins - 1 else confidence < edges[index + 1]
        )
        if selected.any():
            value += selected.sum() / len(confidence) * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return float(value)


def evaluate_subset(
    truth: np.ndarray,
    probability: np.ndarray,
    classes: list[str],
    threshold: float | None,
) -> dict:
    prediction = np.asarray(classes, dtype=object)[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    correct = prediction == truth
    class_index = {label: index for index, label in enumerate(classes)}
    one_hot = np.zeros_like(probability, dtype=float)
    for row_index, label in enumerate(truth):
        one_hot[row_index, class_index[label]] = 1.0
    classwise_ece = [
        ece(probability[:, index], truth == label)
        for index, label in enumerate(classes)
    ]
    result = {
        "rows": int(len(truth)),
        "class_support": {
            label: int((truth == label).sum()) for label in classes
        },
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_precision": float(precision_score(
            truth, prediction, labels=classes, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            truth, prediction, labels=classes, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            truth, prediction, labels=classes, average="macro", zero_division=0
        )),
        "multiclass_brier_score": float(np.mean(
            np.sum((probability - one_hot) ** 2, axis=1)
        )),
        "top_label_ece_15_equal_width_bins": ece(confidence, correct),
        "macro_classwise_ece_15_equal_width_bins": float(np.mean(classwise_ece)),
        "confusion_matrix_labels": classes,
        "confusion_matrix": confusion_matrix(
            truth, prediction, labels=classes
        ).tolist(),
    }
    if threshold is not None:
        covered = confidence >= threshold
        result["abstention_at_validation_selected_threshold"] = {
            "threshold": float(threshold),
            "covered_rows": int(covered.sum()),
            "coverage": float(covered.mean()),
            "selective_risk": (
                float(1.0 - accuracy_score(truth[covered], prediction[covered]))
                if covered.any() else None
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config_path = ROOT / "configs/unsw_calibration_abstention.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_metrics_path = ROOT / "results/unsw_nb15_calibration_abstention_v1/metrics.json"
    predictions_path = ROOT / "results/unsw_nb15_calibration_abstention_v1/official_test_predictions.csv"
    output_path = args.output or (
        ROOT / "results/unsw_nb15_calibration_abstention_v1/group_disjoint_test_subset_audit.json"
    )
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {output_path}")

    train_path = ROOT / config["data"]["training_csv"]
    test_path = ROOT / config["data"]["official_test_csv"]
    target = config["data"]["target"]
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    metrics = json.loads(source_metrics_path.read_text(encoding="utf-8"))
    if metrics.get("status") != "executed":
        raise ValueError("The source calibration experiment is not marked executed.")

    excluded = {"id", "label", "attack_cat"}
    features = [column for column in train.columns if column not in excluded]
    if not features or not set(features).issubset(test.columns):
        raise ValueError("Could not verify the shared 42-feature predictor schema.")
    train_groups, _ = make_exact_groups(train[features])
    test_groups, _ = make_exact_groups(test[features])
    labels = train[target].astype(str).str.strip()
    test_labels = test[target].astype(str).str.strip().to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=config["seed"]
    )
    folds = list(splitter.split(train, labels, groups=train_groups))
    partitions = {
        "fit": np.concatenate([folds[index][1] for index in (2, 3, 4)]),
        "calibration": folds[0][1],
        "validation": folds[1][1],
    }
    partition_for_group: dict[int, str] = {}
    for name, indices in partitions.items():
        for group in set(train_groups[indices].tolist()):
            if group in partition_for_group:
                raise RuntimeError("An exact feature group crosses training partitions.")
            partition_for_group[group] = name

    labels_by_group: dict[int, set[str]] = {}
    for group, label in zip(train_groups.tolist(), labels.tolist()):
        labels_by_group.setdefault(group, set()).add(label)

    overlap = {
        name: {"test_rows": 0, "distinct_test_groups": set(), "label_conflict_rows": 0}
        for name in partitions
    }
    unseen_mask = np.ones(len(test), dtype=bool)
    for row_index, group in enumerate(test_groups.tolist()):
        partition = partition_for_group.get(group)
        if partition is None:
            continue
        unseen_mask[row_index] = False
        record = overlap[partition]
        record["test_rows"] += 1
        record["distinct_test_groups"].add(group)
        record["label_conflict_rows"] += int(
            test_labels[row_index] not in labels_by_group[group]
        )

    predictions = pd.read_csv(predictions_path, low_memory=False)
    method_names = predictions["method"].drop_duplicates().tolist()
    if set(method_names) != {"uncalibrated", metrics["selected_calibration_method_by_validation_brier"]}:
        raise ValueError("Prediction methods do not match the saved experiment metrics.")
    classes = [column.removeprefix("probability_") for column in predictions.columns
               if column.startswith("probability_")]
    if len(predictions) != len(test) * len(method_names):
        raise ValueError("Unexpected row count in the saved prediction artifact.")

    subset_results = {}
    threshold = float(metrics["abstention_threshold_selected_on_validation"])
    for method in method_names:
        frame = predictions[predictions["method"] == method].sort_values("source_row_index")
        if not np.array_equal(frame["source_row_index"].to_numpy(), np.arange(len(test))):
            raise ValueError(f"Prediction row alignment failed for {method}.")
        if not np.array_equal(frame["true_label"].astype(str).to_numpy(), test_labels):
            raise ValueError(f"Saved prediction labels disagree with source test labels for {method}.")
        probability = frame[[f"probability_{label}" for label in classes]].to_numpy()
        if not np.allclose(probability.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"Invalid probability rows in saved predictions for {method}.")
        subset_results[method] = evaluate_subset(
            test_labels[unseen_mask],
            probability[unseen_mask],
            classes,
            threshold if method == metrics["selected_calibration_method_by_validation_brier"] else None,
        )

    output = {
        "audit": "official_test_exact_42_feature_overlap_and_disjoint_subset",
        "status": "executed_read_only",
        "training_sha256": sha256_file(train_path),
        "official_test_sha256": sha256_file(test_path),
        "calibration_metrics_sha256": sha256_file(source_metrics_path),
        "prediction_artifact_sha256": sha256_file(predictions_path),
        "predictor_columns": features,
        "predictor_count": len(features),
        "training_partition_seed": config["seed"],
        "partition_overlap": {
            name: {
                **{key: value for key, value in record.items()
                   if key != "distinct_test_groups"},
                "distinct_test_groups": len(record["distinct_test_groups"]),
            }
            for name, record in overlap.items()
        },
        "official_test_rows": int(len(test)),
        "overlapping_test_rows": int((~unseen_mask).sum()),
        "test_rows_without_any_exact_training_feature_vector": int(unseen_mask.sum()),
        "distinct_unseen_test_feature_groups": int(
            len(set(test_groups[unseen_mask].tolist()))
        ),
        "official_test_subset_metrics": subset_results,
        "interpretation": (
            "Subset is disjoint by exact predictor vector from all official training rows. "
            "It is a post-hoc diagnostic on part of the official test file, not a new dataset; "
            "source/session grouping and within-test dependence remain unaddressed."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output_path),
        "overlapping_test_rows": output["overlapping_test_rows"],
        "feature_disjoint_test_rows": output["test_rows_without_any_exact_training_feature_vector"],
        "partition_overlap": output["partition_overlap"],
        "unseen_subset_metrics": {
            name: {key: value for key, value in result.items()
                   if key not in {"class_support", "confusion_matrix", "confusion_matrix_labels"}}
            for name, result in subset_results.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
