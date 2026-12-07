"""Isolate SHAP additivity on the full preserved 30-row UNSW sample."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/shap_v4.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/shap_v4/additivity_full_sample_diagnostic_v1.json"
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT / "scripts"))
from explain_unsw_shap_v2 import normalize_multiclass_values, select_unseen_rows  # noqa: E402


def run_mode(name, classifier, X, background, perturbation, output, classes):
    started = time.perf_counter()
    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_perturbation=perturbation,
        model_output=output,
    )
    raw = explainer.shap_values(X, check_additivity=False)
    values = normalize_multiclass_values(raw, len(X), X.shape[1], len(classes))
    expected = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    probability = classifier.predict_proba(X)
    reconstruction = values.sum(axis=1) + expected.reshape(1, -1)
    errors = np.abs(reconstruction - probability)
    row, class_index = np.unravel_index(int(np.argmax(errors)), errors.shape)
    internal = None
    internal_error = None
    try:
        internal = np.asarray(explainer.model.predict(X, output="probability"))
        if internal.ndim == 1 and len(classes) == 2:
            internal = np.column_stack((1 - internal, internal))
        if internal.shape == probability.shape:
            internal_error = float(np.max(np.abs(internal - probability)))
    except Exception as exc:
        internal = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "mode": name,
        "perturbation": perturbation,
        "model_output": output,
        "input_dtype": str(X.dtype),
        "background_rows": len(background) if background is not None else None,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "shap_shape": list(values.shape),
        "max_absolute_additivity_error": float(errors.max()),
        "max_error_by_class": {str(label): float(errors[:, i].max()) for i, label in enumerate(classes)},
        "worst_sample_row": int(row),
        "worst_source_test_row_index_zero_based": int(row_indices[row]),
        "worst_true_label": str(sample.iloc[row]["attack_cat"]),
        "worst_class": str(classes[class_index]),
        "worst_reconstructed_output": float(reconstruction[row, class_index]),
        "worst_sklearn_probability": float(probability[row, class_index]),
        "explainer_internal_model_probability_max_error": internal_error,
        "explainer_internal_prediction": internal.tolist() if isinstance(internal, np.ndarray) else internal,
    }


if OUT.exists():
    raise FileExistsError(OUT)
train = pd.read_csv(ROOT / CONFIG["training_data"], low_memory=False)
test = pd.read_csv(ROOT / CONFIG["official_test_data"], low_memory=False)
features = [column for column in train.columns if column not in {"id", "label", "attack_cat"}]
sample, sample_evidence = select_unseen_rows(train, test, features)
row_indices = sample_evidence["selected_source_row_indices_zero_based"]
model = joblib.load(ROOT / CONFIG["model"])
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]
X = preprocessor.transform(sample[features])
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
classes = np.asarray(classifier.classes_, dtype=object)
rng = np.random.default_rng(int(CONFIG["background"]["seed"]))
random100_indices = rng.choice(len(train), size=100, replace=False)
random100 = preprocessor.transform(train.iloc[random100_indices][features])
random100 = random100.toarray() if hasattr(random100, "toarray") else np.asarray(random100)
first10 = preprocessor.transform(train.iloc[:10][features])
first10 = first10.toarray() if hasattr(first10, "toarray") else np.asarray(first10)
results = [
    run_mode("path_dependent_raw_float64", classifier, X.astype(np.float64), None, "tree_path_dependent", "raw", classes),
    run_mode("interventional_probability_first10_float64", classifier, X.astype(np.float64), first10.astype(np.float64), "interventional", "probability", classes),
    run_mode("interventional_probability_random100_float64", classifier, X.astype(np.float64), random100.astype(np.float64), "interventional", "probability", classes),
    run_mode("interventional_probability_random100_float32", classifier, X.astype(np.float32), random100.astype(np.float32), "interventional", "probability", classes),
]
result = {
    "status": "DIAGNOSTIC_COMPLETE",
    "shap_version": shap.__version__,
    "sample_policy": sample_evidence,
    "class_order": [str(c) for c in classes],
    "background_random100_training_row_indices_zero_based": [int(i) for i in random100_indices],
    "background_first10_rows": 10,
    "results": results,
    "conclusion_limit": "This diagnostic tests implementation additivity on the existing selected vectors only; it does not authorize publication of explanations unless the full fixed protocol passes its tolerance.",
}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"output": str(OUT.relative_to(ROOT)), "modes": [{"mode": r["mode"], "max_error": r["max_absolute_additivity_error"], "error_by_class": r["max_error_by_class"], "internal_model_error": r["explainer_internal_model_probability_max_error"], "seconds": r["elapsed_seconds"]} for r in results]}, indent=2))
