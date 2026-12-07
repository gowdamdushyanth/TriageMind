"""Compare saved UNSW classifier metrics on full vs train-unseen test rows.

No estimator is fitted or modified. The exclusion is based on exact input
feature-row fingerprints; this is an audit subset, not a replacement official
test score, because removing familiar rows changes the test distribution.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUT = ROOT / "results/unsw_nb15_multiclass"
LABEL = "attack_cat"
NON_FEATURES = {"id", "label", LABEL}


def metrics(y_true: pd.Series, y_pred, classes: list[str]) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes,
                                      average="weighted", zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    for path in (TRAIN, TEST, MODEL):
        if not path.exists():
            raise FileNotFoundError(path)

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    features = [c for c in train.columns if c not in NON_FEATURES]
    if features != [c for c in test.columns if c not in NON_FEATURES]:
        raise ValueError("Training and test feature schemas do not match")

    # A 64-bit pandas fingerprint makes the 257k-row lookup practical. Record
    # the method in the output so readers do not mistake it for raw IDs.
    train_hash = pd.util.hash_pandas_object(train[features], index=False)
    test_hash = pd.util.hash_pandas_object(test[features], index=False)
    seen = set(train_hash.tolist())
    unseen_mask = ~test_hash.isin(seen).to_numpy()

    labels_by_fingerprint: dict[int, set[str]] = defaultdict(set)
    row_by_fingerprint: dict[int, tuple] = {}
    train_labels = train[LABEL].astype(str).str.strip()
    train_rows = train[features].itertuples(index=False, name=None)
    for fingerprint, label, row in zip(
        train_hash.tolist(), train_labels.tolist(), train_rows
    ):
        fingerprint = int(fingerprint)
        if fingerprint in row_by_fingerprint and row_by_fingerprint[fingerprint] != row:
            raise RuntimeError("Fingerprint collision detected in training rows")
        row_by_fingerprint[fingerprint] = row
        labels_by_fingerprint[fingerprint].add(label)
    ambiguous_train_fingerprints = sum(
        len(label_set) > 1 for label_set in labels_by_fingerprint.values()
    )

    test_labels = test[LABEL].astype(str).str.strip()
    overlap_mask = ~unseen_mask
    exact_overlap = []
    conflicts = []
    conflict_records = []
    for fingerprint, label, row in zip(
        test_hash.tolist(), test_labels.tolist(),
        test[features].itertuples(index=False, name=None),
    ):
        fingerprint = int(fingerprint)
        exact_match = (
            fingerprint in row_by_fingerprint
            and row_by_fingerprint[fingerprint] == row
        )
        exact_overlap.append(exact_match)
        if exact_match:
            known_labels = labels_by_fingerprint[fingerprint]
            is_conflict = label not in known_labels
            conflicts.append(is_conflict)
            if is_conflict:
                conflict_records.append({
                    "training_label_set": " | ".join(sorted(known_labels)),
                    "test_label": label,
                })
    exact_overlap_mask = pd.Series(exact_overlap, index=test.index)
    unseen_mask = ~exact_overlap_mask.to_numpy()
    overlap_mask = exact_overlap_mask.to_numpy()

    model = joblib.load(MODEL)
    classes = [str(x) for x in model.named_steps["classifier"].classes_]
    predictions = pd.Series(model.predict(test[features]), index=test.index).astype(str)
    full_metrics = metrics(test_labels, predictions, classes)
    unseen_metrics = metrics(
        test_labels[unseen_mask], predictions[unseen_mask], classes
    )

    per_class = pd.DataFrame({
        "class": classes,
        "full_test_support": [int((test_labels == c).sum()) for c in classes],
        "train_unseen_test_support": [int((test_labels[unseen_mask] == c).sum()) for c in classes],
        "train_unseen_recall": [
            float(((test_labels[unseen_mask] == c) &
                   (predictions[unseen_mask] == c)).sum() /
                  max(1, (test_labels[unseen_mask] == c).sum()))
            for c in classes
        ],
    })
    per_class.to_csv(OUT / "train_unseen_test_per_class.csv", index=False)
    conflict_summary = pd.DataFrame(conflict_records)
    if not conflict_summary.empty:
        conflict_summary = (
            conflict_summary.groupby(["training_label_set", "test_label"])
            .size().rename("test_rows").reset_index()
        )
    conflict_summary.to_csv(OUT / "overlap_label_conflict_breakdown.csv", index=False)
    pd.DataFrame(
        confusion_matrix(test_labels[unseen_mask], predictions[unseen_mask], labels=classes),
        index=classes,
        columns=classes,
    ).to_csv(OUT / "train_unseen_test_confusion_matrix.csv")

    result = {
        "experiment": "saved UNSW-NB15 RF audit on test feature rows absent from training",
        "model_file": str(MODEL.relative_to(ROOT)),
        "feature_columns": len(features),
        "fingerprint_method": "pandas hash_pandas_object over feature columns, index=False, followed by exact tuple equality",
        "unique_training_feature_fingerprints": len(row_by_fingerprint),
        "training_feature_fingerprints_with_multiple_labels": int(ambiguous_train_fingerprints),
        "training_ambiguous_feature_fingerprint_percent": float(
            100 * ambiguous_train_fingerprints / max(1, len(row_by_fingerprint))
        ),
        "full_official_test": full_metrics,
        "test_rows_with_training_feature_fingerprint": int(overlap_mask.sum()),
        "test_rows_without_training_feature_fingerprint": int(unseen_mask.sum()),
        "overlap_test_rows_with_label_not_seen_for_same_feature_fingerprint": int(sum(conflicts)),
        "overlap_label_conflict_rate": float(sum(conflicts) / max(1, len(conflicts))),
        "train_unseen_feature_subset": unseen_metrics,
        "interpretation_limit": (
            "The train-unseen subset is an audit, not a replacement official score; "
            "excluding repeated feature rows changes the test distribution."
        ),
    }
    (OUT / "train_unseen_test_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "full_test": {k: v for k, v in full_metrics.items() if k != "per_class"},
        "train_unseen_feature_subset": {k: v for k, v in unseen_metrics.items() if k != "per_class"},
        "overlap_rows": int(overlap_mask.sum()),
        "unseen_rows": int(unseen_mask.sum()),
        "overlap_label_conflict_rate": result["overlap_label_conflict_rate"],
    }, indent=2))


if __name__ == "__main__":
    main()
