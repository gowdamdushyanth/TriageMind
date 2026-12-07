"""Small controlled TreeSHAP output-space diagnostic for the saved UNSW RF."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/shap_v4_diagnostic.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(values, n: int, p: int, k: int) -> np.ndarray:
    if isinstance(values, list):
        values = np.stack([np.asarray(value) for value in values], axis=-1)
    values = np.asarray(values)
    if values.shape != (n, p, k):
        raise ValueError(f"Unexpected SHAP tensor shape {values.shape}; expected {(n, p, k)}")
    return values


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing diagnostic directory: {output_dir}")
    diagnostic_path = ROOT / config["sample_indices_source"]
    provenance = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    selected = provenance["sampling"]["selected_source_row_indices_zero_based"]
    positions = [int(selected[int(index)]) for index in config["selected_test_sample_positions"]]
    if len(set(positions)) != len(positions):
        raise ValueError("Diagnostic test positions are not distinct")
    test_prefix = pd.read_csv(
        ROOT / config["official_test_data"], nrows=max(positions) + 1, low_memory=False
    )
    sample = test_prefix.iloc[positions].copy()
    train_background = pd.read_csv(
        ROOT / config["training_data"], nrows=int(config["background_training_rows"]), low_memory=False
    )
    model_path = ROOT / config["model"]
    import joblib
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    features = list(pipeline.feature_names_in_)
    if len(features) != 42 or any(name in features for name in ("id", "label", "attack_cat")):
        raise ValueError("Saved model feature contract is not the approved 42-predictor schema")
    transformed = preprocessor.transform(sample[features])
    background = preprocessor.transform(train_background[features])
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    background = background.toarray() if hasattr(background, "toarray") else np.asarray(background)
    model_probabilities = classifier.predict_proba(transformed)
    pipeline_probabilities = pipeline.predict_proba(sample[features])
    pipeline_parity = float(np.max(np.abs(model_probabilities - pipeline_probabilities)))
    if pipeline_parity > 1e-12:
        raise AssertionError(f"Preprocessing/classifier probability parity failed: {pipeline_parity}")
    classes = list(classifier.classes_)
    feature_names = [str(value) for value in preprocessor.get_feature_names_out()]
    results = []

    modes = [
        ("tree_path_dependent_raw", "tree_path_dependent", "raw", None),
        ("interventional_probability_small_background", "interventional", "probability", background),
    ]
    for name, perturbation, model_output, reference in modes:
        record = {
            "mode": name,
            "feature_perturbation": perturbation,
            "model_output": model_output,
            "background_rows": int(len(reference)) if reference is not None else None,
            "diagnostic_only": True,
        }
        try:
            start = time.perf_counter()
            explainer = shap.TreeExplainer(
                classifier,
                data=reference,
                feature_names=feature_names,
                feature_perturbation=perturbation,
                model_output=model_output,
            )
            raw = explainer.shap_values(transformed, check_additivity=False)
            elapsed = time.perf_counter() - start
            values = normalize(raw, len(sample), transformed.shape[1], len(classes))
            expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
            if len(expected) != len(classes):
                raise ValueError(f"Expected value count {len(expected)} differs from class count {len(classes)}")
            reconstructed = values.sum(axis=1) + expected.reshape(1, -1)
            errors = np.abs(reconstructed - model_probabilities)
            per_class = {
                str(label): float(errors[:, class_index].max())
                for class_index, label in enumerate(classes)
            }
            max_error = float(errors.max())
            record.update({
                "status": "PASS" if max_error <= float(config["required_additivity_tolerance"]) else "FAIL_TOLERANCE",
                "shape": list(values.shape),
                "seconds": round(elapsed, 4),
                "max_absolute_additivity_error_against_pipeline_predict_proba": max_error,
                "max_error_by_class": per_class,
                "expected_values": expected.tolist(),
                "tolerance": float(config["required_additivity_tolerance"]),
            })
        except Exception as error:
            record.update({"status": "ERROR", "error": f"{type(error).__name__}: {error}"})
        results.append(record)

    output_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "experiment_id": config["experiment_id"],
        "status": "DIAGNOSTIC_COMPLETE",
        "versions": {"python": __import__("sys").version.split()[0], "shap": shap.__version__, "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "model": {
            "path": config["model"],
            "sha256": sha256(model_path),
            "classifier_type": type(classifier).__name__,
            "parameters": classifier.get_params(deep=False),
            "classes_in_probability_order": [str(label) for label in classes],
            "feature_count_raw": len(features),
            "feature_count_transformed": transformed.shape[1],
            "pipeline_vs_classifier_predict_proba_max_error": pipeline_parity,
        },
        "held_out_sample": {
            "source": config["sample_indices_source"],
            "positions_within_saved_30_row_sample": config["selected_test_sample_positions"],
            "official_test_row_indices_zero_based": positions,
            "true_labels": sample["attack_cat"].astype(str).tolist(),
            "unseen_exact_vector_selection_basis": "Rows were selected by the preserved v3 policy after excluding training-overlap feature vectors; this diagnostic reuses those recorded indices.",
        },
        "training_background": {
            "rows": len(train_background),
            "selection": config["background_selection"],
            "note": "This small, nonrepresentative background only tests implementation compatibility; it is not suitable for final global explanation estimates.",
        },
        "results": results,
        "scientific_limitations": [
            "A passing additivity check is a mathematical consistency check, not evidence that explanations are causally correct or human-validated.",
            "The small background is diagnostic only; SHAP documentation recommends roughly 100-1,000 rows for interventional explanations and runtime scales with background size.",
            "No explanations, rankings or plots are published by this diagnostic.",
        ],
        "provenance_sha256": {
            "config": sha256(CONFIG_PATH),
            "training_data": sha256(ROOT / config["training_data"]),
            "official_test_data": sha256(ROOT / config["official_test_data"]),
            "v3_sample_diagnostic": sha256(diagnostic_path),
        },
    }
    (output_dir / "additivity_diagnostic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "results": [{"mode": r["mode"], "status": r["status"], "max_error": r.get("max_absolute_additivity_error_against_pipeline_predict_proba"), "seconds": r.get("seconds"), "error": r.get("error")} for r in results]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
