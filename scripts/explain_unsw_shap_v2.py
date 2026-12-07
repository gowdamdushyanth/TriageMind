"""Reproducible multiclass TreeSHAP audit for the saved UNSW Random Forest.

The script explains a deterministic 30-row held-out sample, after excluding
exact predictor vectors found in training. It never fits or tunes a model.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from src.triage.network_classifier import load_attack_classifier  # noqa: E402

TRAIN_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL_PATH = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUTPUT_DIR = ROOT / "results/shap_v3"
SAMPLES_PER_CLASS = 3
ADDITIVITY_TOLERANCE = 1e-5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_unseen_rows(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, dict]:
    train_groups, _ = make_exact_groups(train[features])
    test_groups, _ = make_exact_groups(test[features])
    train_vectors: dict[int, tuple] = {}
    for group, row in zip(train_groups.tolist(), train[features].itertuples(index=False, name=None)):
        group = int(group)
        vector = tuple(row)
        previous = train_vectors.setdefault(group, vector)
        if previous != vector:
            raise RuntimeError("Exact-vector fingerprint collision in training data.")

    unseen = np.ones(len(test), dtype=bool)
    for index, (group, row) in enumerate(
        zip(test_groups.tolist(), test[features].itertuples(index=False, name=None))
    ):
        vector = tuple(row)
        match = train_vectors.get(int(group))
        if match is not None:
            if match != vector:
                raise RuntimeError("Exact-vector fingerprint collision across datasets.")
            unseen[index] = False

    selected_indices: list[int] = []
    selected_groups: set[int] = set()
    class_support = test.loc[unseen, "attack_cat"].astype(str).value_counts().to_dict()
    for label in sorted(test["attack_cat"].astype(str).unique()):
        added = 0
        for index in np.flatnonzero(unseen):
            if str(test.iloc[index]["attack_cat"]) != label:
                continue
            group = int(test_groups[index])
            if group in selected_groups:
                continue
            selected_indices.append(int(index))
            selected_groups.add(group)
            added += 1
            if added == SAMPLES_PER_CLASS:
                break
        if added != SAMPLES_PER_CLASS:
            raise ValueError(f"Class {label} has only {added} eligible groups; need {SAMPLES_PER_CLASS}.")

    sample = test.iloc[selected_indices].copy()
    evidence = {
        "official_test_rows": int(len(test)),
        "exact_vector_overlap_rows_excluded": int((~unseen).sum()),
        "unseen_exact_vector_rows": int(unseen.sum()),
        "distinct_unseen_groups": int(len(set(test_groups[unseen].tolist()))),
        "unseen_class_support": {str(k): int(v) for k, v in class_support.items()},
        "samples_per_class": SAMPLES_PER_CLASS,
        "selected_rows": len(sample),
        "selected_source_row_indices_zero_based": [int(i) for i in selected_indices],
        "selection_rule": "first unique unseen exact-vector groups by true attack_cat and official test row order",
    }
    return sample, evidence


def normalize_multiclass_values(raw_values, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    if isinstance(raw_values, list):
        values = np.stack([np.asarray(value) for value in raw_values], axis=-1)
    else:
        values = np.asarray(raw_values)
    if values.ndim == 2 and n_classes == 1:
        values = values[:, :, np.newaxis]
    if values.shape != (n_samples, n_features, n_classes):
        raise ValueError(f"Unexpected SHAP output shape {values.shape}; expected {(n_samples, n_features, n_classes)}.")
    return values


def map_encoded_feature(name: str, raw_features: list[str]) -> str:
    core = name.split("__", 1)[-1]
    possible = [feature for feature in raw_features if core == feature or core.startswith(feature + "_")]
    if not possible:
        raise ValueError(f"Could not map encoded feature to an original predictor: {name}")
    return max(possible, key=len)


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    started = time.perf_counter()
    print(f"SHAP {shap.__version__}; project root import path: {ROOT}")
    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test = pd.read_csv(TEST_PATH, low_memory=False)
    features = [c for c in train.columns if c not in {"id", "label", "attack_cat"}]
    if len(features) != 42 or not set(features).issubset(test.columns):
        raise ValueError("Expected identical UNSW train/test schemas with 42 predictors.")
    sample, sample_evidence = select_unseen_rows(train, test, features)
    print(f"Preflight: selected {len(sample)}; excluded {sample_evidence['exact_vector_overlap_rows_excluded']} train-overlap rows.")

    model = load_attack_classifier(MODEL_PATH)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(sample[features])
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    encoded_features = [str(name) for name in preprocessor.get_feature_names_out()]
    if transformed.shape[1] != len(encoded_features):
        raise ValueError("Transformed feature width and fitted feature names disagree.")

    explainer = shap.TreeExplainer(
        classifier,
        feature_names=encoded_features,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    print("Computing exact TreeSHAP on the selected sample...")
    shap_started = time.perf_counter()
    raw_values = explainer.shap_values(transformed)
    shap_seconds = time.perf_counter() - shap_started
    probabilities = classifier.predict_proba(transformed)
    classes = np.asarray(classifier.classes_, dtype=object)
    values = normalize_multiclass_values(raw_values, len(sample), transformed.shape[1], len(classes))
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if len(expected) != len(classes):
        raise ValueError(f"Expected value width {len(expected)} != classifier class count {len(classes)}.")
    additivity = values.sum(axis=1) + expected.reshape(1, -1)
    max_error = float(np.max(np.abs(additivity - probabilities)))
    if not np.isfinite(max_error) or max_error > ADDITIVITY_TOLERANCE:
        raise ValueError(f"SHAP probability additivity check failed: max error={max_error} (limit {ADDITIVITY_TOLERANCE}).")

    abs_values = np.abs(values)
    global_scores = abs_values.mean(axis=(0, 2))
    encoded_summary = pd.DataFrame({"encoded_feature": encoded_features, "mean_absolute_shap": global_scores})
    encoded_summary = encoded_summary.sort_values("mean_absolute_shap", ascending=False)
    class_rows = []
    for class_index, label in enumerate(classes):
        for feature_index, feature_name in enumerate(encoded_features):
            class_rows.append({
                "class_label": str(label),
                "encoded_feature": feature_name,
                "mean_absolute_shap": float(abs_values[:, feature_index, class_index].mean()),
            })
    class_summary = pd.DataFrame(class_rows).sort_values(
        ["class_label", "mean_absolute_shap"], ascending=[True, False]
    )

    original_scores = {feature: 0.0 for feature in features}
    for feature_name, score in zip(encoded_features, global_scores):
        original_scores[map_encoded_feature(feature_name, features)] += float(score)
    grouped_summary = pd.DataFrame([
        {"original_input_feature": feature, "sum_mean_absolute_encoded_shap": score}
        for feature, score in original_scores.items()
    ]).sort_values("sum_mean_absolute_encoded_shap", ascending=False)

    predicted_indices = probabilities.argmax(axis=1)
    predicted = classes[predicted_indices]
    local_rows = []
    for row_pos, class_index in enumerate(predicted_indices):
        top_indices = np.argsort(np.abs(values[row_pos, :, class_index]))[::-1][:10]
        for rank, feature_index in enumerate(top_indices, start=1):
            local_rows.append({
                "source_row_index_zero_based": int(sample.index[row_pos]),
                "source_row_id": sample.iloc[row_pos]["id"],
                "true_attack_category": str(sample.iloc[row_pos]["attack_cat"]),
                "explained_class": str(classes[class_index]),
                "prediction_probability_uncalibrated": float(probabilities[row_pos, class_index]),
                "rank_by_absolute_contribution": rank,
                "encoded_feature": encoded_features[feature_index],
                "shap_contribution_probability_space": float(values[row_pos, feature_index, class_index]),
            })
    local_summary = pd.DataFrame(local_rows)

    sample_manifest = sample[["id", "attack_cat", "label"]].copy()
    sample_manifest["predicted_attack_category"] = predicted
    sample_manifest["maximum_model_probability_uncalibrated"] = probabilities.max(axis=1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    sample_manifest.to_csv(OUTPUT_DIR / "sample_manifest.csv", index=False)
    encoded_summary.to_csv(OUTPUT_DIR / "global_encoded_feature_importance.csv", index=False)
    class_summary.to_csv(OUTPUT_DIR / "classwise_encoded_feature_importance.csv", index=False)
    grouped_summary.to_csv(OUTPUT_DIR / "global_original_feature_group_importance.csv", index=False)
    local_summary.to_csv(OUTPUT_DIR / "representative_local_explanations.csv", index=False)
    np.savez_compressed(
        OUTPUT_DIR / "shap_values.npz",
        shap_values=values,
        expected_values=expected,
        transformed_features=transformed,
        encoded_feature_names=np.asarray(encoded_features, dtype=str),
        model_probabilities=probabilities,
        classes=np.asarray(classes, dtype=str),
        source_row_indices=sample.index.to_numpy(),
        source_row_ids=sample["id"].to_numpy(),
        true_labels=sample["attack_cat"].astype(str).to_numpy(),
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    top = grouped_summary.head(20).sort_values("sum_mean_absolute_encoded_shap")
    ax.barh(top["original_input_feature"], top["sum_mean_absolute_encoded_shap"])
    ax.set_xlabel("Sum of mean absolute encoded-column SHAP values")
    ax.set_title("UNSW-NB15 saved Random Forest: grouped TreeSHAP")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "global_grouped_shap.png", dpi=180)
    plt.close(fig)

    result = {
        "status": "VERIFIED EXPLANATION EXPERIMENT",
        "shap_version": shap.__version__,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": sha256(MODEL_PATH),
        "training_data_sha256": sha256(TRAIN_PATH),
        "official_test_data_sha256": sha256(TEST_PATH),
        "explainer": "TreeExplainer(tree_path_dependent, model_output=raw)",
        "interpreted_output_space": "sklearn RandomForestClassifier raw output verified additive to predict_proba",
        "sample_evidence": sample_evidence,
        "sample_class_counts": {str(k): int(v) for k, v in sample["attack_cat"].astype(str).value_counts().sort_index().items()},
        "encoded_input_shape": list(transformed.shape),
        "shap_values_shape": list(values.shape),
        "expected_values_shape": list(expected.shape),
        "max_absolute_additivity_error_against_predict_proba": max_error,
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "tree_shap_seconds": round(shap_seconds, 4),
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        "top_original_feature_groups": grouped_summary.head(10).to_dict(orient="records"),
        "limitations": [
            "The balanced 30-row explanation sample describes local model behavior; it is not a representative prevalence sample or a performance evaluation.",
            "Only exact repeated predictor vectors are excluded; temporal, source, host, or session dependence may remain.",
            "Preprocessor-transformed columns are explained. Original-field summaries sum absolute encoded-column contributions and are not native raw-feature SHAP values.",
            "SHAP attribution is not causal evidence, analyst evidence, attack confirmation, severity, or calibrated confidence.",
        ],
    }
    (OUTPUT_DIR / "method_and_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = [
        "# UNSW-NB15 TreeSHAP v3",
        "",
        "Status: verified explanation experiment; the saved classifier was not retrained or tuned.",
        f"Sample: {len(sample)} held-out test rows (3 unique exact-vector groups per each of {len(classes)} true classes); {sample_evidence['exact_vector_overlap_rows_excluded']} train-overlap rows were excluded from eligibility.",
        f"Encoded inputs: {transformed.shape[1]}; SHAP tensor: {values.shape}; maximum additivity error vs `predict_proba`: {max_error:.3g}.",
        f"TreeSHAP runtime: {shap_seconds:.2f} seconds; total runtime: {result['total_elapsed_seconds']:.2f} seconds.",
        "",
        "## Highest ranked grouped raw input fields",
        "",
        "| Rank | Input field | Sum of mean absolute encoded SHAP |",
        "|---:|---|---:|",
    ]
    report.extend(f"| {i} | {row.original_input_feature} | {row.sum_mean_absolute_encoded_shap:.8g} |" for i, row in enumerate(grouped_summary.head(10).itertuples(), 1))
    report.extend(["", "## Interpretation limits", "", *[f"- {item}" for item in result["limitations"]], ""])
    (OUTPUT_DIR / "shap_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"SHAP COMPLETE: rows={len(sample)}, classes={len(classes)}, encoded_features={transformed.shape[1]}, shape={values.shape}")
    print(f"excluded_exact_vector_overlap_rows={sample_evidence['exact_vector_overlap_rows_excluded']}; additivity_max_error={max_error:.10g}")
    print(f"tree_shap_seconds={shap_seconds:.3f}; total_seconds={result['total_elapsed_seconds']:.3f}")
    print(f"top_grouped_features={grouped_summary.head(10).to_dict(orient='records')}")
    print(f"output={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
