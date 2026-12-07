"""Compute TreeSHAP for unseen exact-vector UNSW official-test samples.

This is an explanation-only run. It never changes the trained model, performs
feature selection, or uses SHAP outputs to tune the model. The official test
rows whose exact predictor vectors occur in the training file are excluded.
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
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from src.triage.network_classifier import load_attack_classifier  # noqa: E402

TRAIN_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL_PATH = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUTPUT_DIR = ROOT / "results/unsw_shap_v1"
SAMPLES_PER_CLASS = 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_unseen_rows(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict]:
    train_groups, _ = make_exact_groups(train[features])
    test_groups, _ = make_exact_groups(test[features])

    # Hash matches are verified against the original tuples before exclusion.
    representative: dict[int, tuple] = {}
    for group, row in zip(train_groups.tolist(), train[features].itertuples(index=False, name=None)):
        key = int(group)
        previous = representative.get(key)
        if previous is not None and previous != row:
            raise RuntimeError("Training exact-vector fingerprint collision detected.")
        representative[key] = row

    unseen = np.ones(len(test), dtype=bool)
    for row_index, (group, row) in enumerate(
        zip(test_groups.tolist(), test[features].itertuples(index=False, name=None))
    ):
        known = representative.get(int(group))
        if known is not None:
            if known != row:
                raise RuntimeError("Cross-file exact-vector fingerprint collision detected.")
            unseen[row_index] = False

    selected_indices = []
    used_groups = set()
    class_counts = test.loc[unseen, "attack_cat"].astype(str).value_counts().to_dict()
    for label in sorted(test["attack_cat"].astype(str).unique()):
        count = 0
        for row_index in np.flatnonzero(unseen):
            if str(test.iloc[row_index]["attack_cat"]) != label:
                continue
            key = int(test_groups[row_index])
            if key in used_groups:
                continue
            selected_indices.append(int(row_index))
            used_groups.add(key)
            count += 1
            if count == SAMPLES_PER_CLASS:
                break
        if count < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Only {count} distinct unseen feature-vector groups for class {label}; "
                f"need {SAMPLES_PER_CLASS}. No explanation outputs were written."
            )

    selected = test.iloc[selected_indices].copy()
    evidence = {
        "official_test_rows": int(len(test)),
        "rows_with_exact_feature_vector_in_training": int((~unseen).sum()),
        "unseen_exact_vector_rows": int(unseen.sum()),
        "distinct_unseen_test_groups": int(len(set(test_groups[unseen].tolist()))),
        "unseen_class_support": {str(k): int(v) for k, v in class_counts.items()},
        "sample_rows_per_class": SAMPLES_PER_CLASS,
        "selected_rows": len(selected),
        "sample_selection": "first 3 unique unseen exact-vector groups per true attack_cat in official test row order",
    }
    return selected, evidence


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    started = time.perf_counter()
    print("Checking the existing SHAP installation and datasets...")
    print(f"SHAP version: {shap.__version__}")
    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test = pd.read_csv(TEST_PATH, low_memory=False)
    features = [column for column in train.columns if column not in {"id", "label", "attack_cat"}]
    if len(features) != 42 or not set(features).issubset(test.columns):
        raise ValueError("UNSW train/test files do not have the same 42-feature schema.")

    sample, sample_evidence = select_unseen_rows(train, test, features)
    print(
        "Sample preflight passed: "
        f"{sample_evidence['selected_rows']} rows, "
        f"{sample_evidence['rows_with_exact_feature_vector_in_training']} test overlaps excluded."
    )

    model = load_attack_classifier(MODEL_PATH)
    X = sample[features]
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(X)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    encoded_features = [str(name) for name in preprocessor.get_feature_names_out()]
    if transformed.shape[1] != len(encoded_features):
        raise ValueError("Encoded input dimension does not match fitted feature names.")

    print("Computing TreeSHAP values on the held-out sample...")
    explainer = shap.TreeExplainer(
        classifier,
        feature_names=encoded_features,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    shap_started = time.perf_counter()
    raw_values = explainer.shap_values(transformed)
    shap_seconds = time.perf_counter() - shap_started
    if isinstance(raw_values, list):
        values = np.stack([np.asarray(value) for value in raw_values], axis=-1)
    else:
        values = np.asarray(raw_values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    probabilities = classifier.predict_proba(transformed)
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if values.shape[2] != probabilities.shape[1] or len(expected) != probabilities.shape[1]:
        raise ValueError(
            f"Unexpected multiclass SHAP shape {values.shape}; probability shape {probabilities.shape}; "
            f"expected values {expected.shape}."
        )
    additivity = values.sum(axis=1) + expected.reshape(1, -1)
    max_additivity_error = float(np.max(np.abs(additivity - probabilities)))

    per_encoded = np.mean(np.abs(values), axis=(0, 2))
    encoded_summary = pd.DataFrame(
        {"encoded_feature": encoded_features, "mean_absolute_shap": per_encoded}
    ).sort_values("mean_absolute_shap", ascending=False)

    group_sums = {feature: 0.0 for feature in features}
    for encoded_name, score in zip(encoded_features, per_encoded):
        core_name = encoded_name.split("__", 1)[-1]
        possible = [
            feature for feature in features
            if core_name == feature or core_name.startswith(feature + "_")
        ]
        if not possible:
            raise ValueError(f"Could not map encoded feature to original field: {encoded_name}")
        group_sums[max(possible, key=len)] += float(score)
    grouped_summary = pd.DataFrame(
        [
            {"original_input_feature": name, "sum_mean_absolute_encoded_shap": score}
            for name, score in group_sums.items()
        ]
    ).sort_values("sum_mean_absolute_encoded_shap", ascending=False)

    manifest = sample[["id", "attack_cat", "label"]].copy()
    predicted = np.asarray(classifier.classes_, dtype=object)[probabilities.argmax(axis=1)]
    manifest["predicted_attack_category"] = predicted
    manifest["maximum_model_probability_uncalibrated"] = probabilities.max(axis=1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    # Save only after the SHAP computation and shape/additivity checks succeed.
    manifest.to_csv(OUTPUT_DIR / "sample_manifest.csv", index=False)
    encoded_summary.to_csv(OUTPUT_DIR / "encoded_feature_importance.csv", index=False)
    grouped_summary.to_csv(OUTPUT_DIR / "original_feature_group_importance.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "shap_values.npz",
        shap_values=values,
        expected_values=expected,
        transformed_features=transformed,
        encoded_feature_names=np.asarray(encoded_features, dtype=str),
        model_probabilities=probabilities,
        classes=np.asarray(classifier.classes_, dtype=str),
        source_row_indices=sample.index.to_numpy(),
        source_row_ids=sample["id"].to_numpy(),
        true_labels=sample["attack_cat"].astype(str).to_numpy(),
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    top = grouped_summary.head(20).sort_values("sum_mean_absolute_encoded_shap")
    ax.barh(top["original_input_feature"], top["sum_mean_absolute_encoded_shap"])
    ax.set_xlabel("Sum of mean absolute SHAP values across encoded columns")
    ax.set_title("UNSW-NB15 Random Forest — grouped TreeSHAP summary")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "grouped_shap_summary.png", dpi=180)
    plt.close(fig)

    method = {
        "status": "VERIFIED EXPERIMENT",
        "method": "SHAP TreeExplainer",
        "shap_version": shap.__version__,
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": sha256(MODEL_PATH),
        "train_data_sha256": sha256(TRAIN_PATH),
        "official_test_sha256": sha256(TEST_PATH),
        "output_space": "TreeExplainer model_output=raw for saved sklearn RandomForestClassifier; additivity compared directly with classifier.predict_proba",
        "feature_perturbation": "tree_path_dependent; no separate background dataset supplied",
        "explained_inputs": "saved preprocessing pipeline's one-hot encoded and numeric transformed inputs; these are not the original 42 raw columns",
        "sample_evidence": sample_evidence,
        "sample_manifest_classes": {
            str(label): int(count)
            for label, count in sample["attack_cat"].astype(str).value_counts().sort_index().items()
        },
        "encoded_input_shape": list(transformed.shape),
        "shap_value_shape": list(values.shape),
        "expected_value_shape": list(expected.shape),
        "max_absolute_additivity_difference_vs_predict_proba": max_additivity_error,
        "tree_shap_seconds": round(shap_seconds, 4),
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "This explains model behavior on a 30-row balanced sample and does not validate attack labels or model generalization.",
            "Rows with exact feature vectors repeated in training were excluded; other temporal/source/session dependence may remain.",
            "Original-field importances sum absolute values across one-hot encoded columns; they are a grouped summary, not native 42-feature SHAP values.",
            "The model probabilities are uncalibrated and are not severity scores.",
        ],
    }
    (OUTPUT_DIR / "method_and_validation.json").write_text(
        json.dumps(method, indent=2), encoding="utf-8"
    )
    print("SHAP COMPLETE")
    print(f"Sample rows/classes: {len(sample)}; {method['sample_manifest_classes']}")
    print(f"Excluded exact train/test feature-vector overlaps: {sample_evidence['rows_with_exact_feature_vector_in_training']}")
    print(f"Encoded features: {transformed.shape[1]}; SHAP shape: {values.shape}")
    print(f"TreeSHAP seconds: {shap_seconds:.3f}; max additivity difference: {max_additivity_error:.8g}")
    print(f"Top grouped input features: {grouped_summary.head(10).to_dict(orient='records')}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
