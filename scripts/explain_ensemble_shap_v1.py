"""SHAP values for the app's whole classifier, not only one Random Forest (23 Dec 2026).

Asked by the project guide (point 43): extend the SHAP explanation to the complete ensemble. The app's classifier averages two
Random Forests and XGBoost and then applies one calibration power, the share of normal traffic and one factor per category.
TreeSHAP cannot explain that chain in one space, so this uses a model-agnostic SHAP method: the permutation explainer of the
shap library, which estimates Shapley values from the model's final answers only (Strumbelj and Kononenko 2014; Lundberg and
Lee 2017). It therefore explains exactly the probabilities that the app shows.

Plan     300 flows of the official test file, 30 per category (fewer where a category has fewer distinct flows), drawn with seed
         20261223. Background (the values a "missing" field takes): 100 flows drawn at random from the training file.
         max_evals 600 per flow (7 forward and backward permutations of the 42 fields). Explained output: the probability of
         the category the app predicts for that flow.
Measures mean absolute SHAP value per field, averaged with equal weight per true category (as for the single forest), with a
         95% bootstrap interval over flows (1,000 draws); the fields' rank; the additivity check (base value plus the sum of
         a flow's SHAP values must equal the model's probability); Spearman correlation and shared top ten with the single
         forest's SHAP ranking (results/shap_v6/stratified_500) and with the whole classifier's permutation importance
         (results/ensemble_importance_v1). Nothing is refitted or chosen.

Usage: python -I scripts/explain_ensemble_shap_v1.py [--smoke]   -> results/ensemble_shap_v1/ (--smoke: two flows, writes nothing)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_unsw_full_independent_v1 as ev  # noqa: E402

OUT = ROOT / "results/ensemble_shap_v1"
TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
SEED, PER_CATEGORY, BACKGROUND, MAX_EVALS, DRAWS = 20261223, 30, 100, 600, 1000


def main() -> None:
    smoke = "--smoke" in sys.argv  # two flows, nothing written: checks that the run works before the real one
    if (OUT / "summary.json").exists() and not smoke:
        sys.exit(f"{OUT / 'summary.json'} exists; it is written once")
    started = time.perf_counter()
    model, info = ev.load("app")
    columns, classes = list(info["feature_columns"]), list(info["classes"])
    test = pd.read_csv(ev.TEST, low_memory=False)
    train = pd.read_csv(TRAIN, low_memory=False)
    test["attack_cat"] = test["attack_cat"].astype(str).str.strip()
    distinct = test.drop_duplicates(subset=columns)
    rng = np.random.default_rng(SEED)
    picked = []
    for category in sorted(distinct["attack_cat"].unique()):
        rows = distinct.index[distinct["attack_cat"] == category].to_numpy()
        picked += list(rng.choice(rows, size=min(PER_CATEGORY, len(rows)), replace=False))
    sample = test.loc[sorted(picked)].reset_index(drop=True)
    if smoke:
        sample = sample.groupby("attack_cat").head(1).head(2).reset_index(drop=True)
    background = train.loc[rng.choice(len(train), size=BACKGROUND, replace=False), columns].reset_index(drop=True)
    dtypes = background.dtypes
    # The masker needs numbers, so the three text fields (proto, service, state) travel as codes and are turned back
    # into their text before the model sees them. This changes nothing the model receives.
    text = [c for c in columns if not pd.api.types.is_numeric_dtype(dtypes[c])]
    codes = {c: sorted(set(background[c].astype(str)) | set(sample[c].astype(str))) for c in text}

    def encode(frame: pd.DataFrame) -> np.ndarray:
        out = frame[columns].copy()
        for c in text:
            out[c] = out[c].astype(str).map({v: i for i, v in enumerate(codes[c])})
        return out.to_numpy(dtype=float)

    def probabilities(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(values, columns=columns)
        for c in text:
            frame[c] = np.asarray(codes[c], dtype=object)[frame[c].round().astype(int).to_numpy()]
        frame = frame.astype({c: dtypes[c] for c in columns if c not in text})
        return np.asarray(model.predict_proba(frame))

    explainer = shap.PermutationExplainer(probabilities, shap.maskers.Independent(encode(background), max_samples=BACKGROUND), seed=SEED)
    explanation = explainer(encode(sample), max_evals=MAX_EVALS, batch_size=MAX_EVALS, silent=True)
    values = np.asarray(explanation.values, dtype=float)          # flows x fields x classes
    base = np.asarray(explanation.base_values, dtype=float)       # flows x classes
    proba = probabilities(encode(sample))
    direct = np.asarray(model.predict_proba(sample[columns]))
    if not np.allclose(proba, direct, atol=1e-9):
        sys.exit("encoding the text fields changed the model's answers")
    predicted = proba.argmax(axis=1)
    own = values[np.arange(len(sample)), :, predicted]            # flows x fields, for the predicted category
    additivity = np.abs(base[np.arange(len(sample)), predicted] + own.sum(axis=1) - proba[np.arange(len(sample)), predicted])

    truth = sample["attack_cat"].to_numpy()
    groups = sorted(set(truth))

    def balanced(rows: np.ndarray) -> np.ndarray:
        part = np.abs(own[rows])
        return np.mean([part[truth[rows] == g].mean(axis=0) for g in groups if (truth[rows] == g).any()], axis=0)

    importance = balanced(np.arange(len(sample)))
    draws = []
    for _ in range(20 if smoke else DRAWS):
        rows = np.concatenate([rng.choice(np.flatnonzero(truth == g), size=(truth == g).sum(), replace=True) for g in groups])
        draws.append(balanced(rows))
    draws = np.asarray(draws)
    table = pd.DataFrame({"field": columns, "mean_abs_shap": importance, "ci95_low": np.percentile(draws, 2.5, axis=0),
                          "ci95_high": np.percentile(draws, 97.5, axis=0)}).sort_values("mean_abs_shap", ascending=False)
    table["rank"] = np.arange(1, len(table) + 1)

    single = pd.read_csv(ROOT / "results/shap_v6/stratified_500/global_feature_ranking.csv").set_index("original_input_feature")
    permutation = pd.read_csv(ROOT / "results/ensemble_importance_v1/permutation_importance.csv")
    permutation = permutation.set_index("field")
    drop = "macro_f1_drop"

    def compare(other: pd.Series) -> dict:
        shared = [f for f in table["field"] if f in other.index]
        mine = table.set_index("field").loc[shared, "mean_abs_shap"]
        rho = spearmanr(mine, other.loc[shared]).statistic
        top = set(table["field"].head(10))
        return {"fields_compared": len(shared), "spearman": round(float(rho), 3),
                "shared_top10": sorted(top & set(other.loc[shared].sort_values(ascending=False).head(10).index))}

    summary = {
        "experiment": "ensemble_shap_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
        "model": "models/unsw_nb15_blend_v3 (the app's classifier, artifact hash checked)", "shap_version": shap.__version__,
        "flows_explained": len(sample), "flows_per_category": {g: int((truth == g).sum()) for g in groups},
        "background_flows": BACKGROUND, "max_evals": MAX_EVALS,
        "additivity_max_abs_error": float(additivity.max()), "additivity_mean_abs_error": float(additivity.mean()),
        "top10": table.head(10)[["field", "mean_abs_shap", "ci95_low", "ci95_high"]].round(5).to_dict(orient="records"),
        "comparison": {"single_forest_shap": compare(single["class_balanced_mean_abs_shap"]),
                       "whole_classifier_permutation": compare(permutation[drop]), "permutation_column_used": drop},
        "seconds": round(time.perf_counter() - started, 1),
    }
    if smoke:
        print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(OUT / "global_feature_ranking.csv", index=False)
    pd.DataFrame(own, columns=columns).assign(true_category=truth, predicted=[classes[i] for i in predicted]).round(6).to_csv(
        OUT / "per_flow_shap_predicted_class.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
