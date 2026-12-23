"""Which fields does the app's whole classifier rely on? (22 Dec 2026)

Asked by the project guide: the SHAP analysis of Chapter 5 explains one Random Forest, not the app's classifier (the average
of two forests and XGBoost, with one calibration power and one factor per category). Exact TreeSHAP values of that whole
model do not exist in one space: the forests give probabilities, XGBoost log-odds, and the power and factors act after the
average. Permutation importance (Breiman 2001; Fisher et al. 2019) needs only the model's answers, so it covers the whole
classifier as the app uses it.

Plan   20,000 flows drawn at random (seed 20261222) from the official test file. For each of the 42 input fields, its
       values are shuffled among these flows (3 repetitions) and the fall in macro-F1 and accuracy is measured. Nothing is
       refitted. The ranking is compared with the single forest's SHAP ranking (results/shap_v6/stratified_500) and its
       permutation ranking (results/unsw_multiclass_permutation_importance_v1): Spearman correlation and shared top ten.
Usage: python scripts/explain_ensemble_v1.py   -> results/ensemble_importance_v1/
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402
from src.pipeline.flow_triage import set_forest_threads  # noqa: E402

MODEL = ROOT / "models/unsw_nb15_blend_v3"
SHAP = ROOT / "results/shap_v6/stratified_500/global_feature_ranking.csv"
FOREST_PERMUTATION = ROOT / "results/unsw_multiclass_permutation_importance_v1/permutation_importance.csv"
OUT = ROOT / "results/ensemble_importance_v1"
FLOWS, REPEATS, SEED = 20000, 3, 20261222


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    information = json.loads((MODEL / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODEL / information["artifact"])
    set_forest_threads(model, 8)
    fields, classes = information["feature_columns"], information["classes"]
    test = pd.read_csv(v3.TEST, low_memory=False)
    rng = np.random.default_rng(SEED)
    sample = test.iloc[np.sort(rng.choice(len(test), FLOWS, replace=False))].reset_index(drop=True)
    y = sample["attack_cat"].astype(str).str.strip().map({c: i for i, c in enumerate(classes)}).to_numpy()
    k = len(classes)
    frame = sample[fields]

    def score(data: pd.DataFrame) -> tuple[float, float]:
        pred = np.asarray(model.predict_proba(data)).argmax(axis=1)
        return v3.macro_f1_fast(y, pred, k), float((pred == y).mean())

    base = score(frame)
    rows = []
    for field in fields:
        drops = []
        for _ in range(REPEATS):
            shuffled = frame.copy()
            shuffled[field] = rng.permutation(shuffled[field].to_numpy())
            f1, accuracy = score(shuffled)
            drops.append((base[0] - f1, base[1] - accuracy))
        drops = np.asarray(drops)
        rows.append({"field": field, "macro_f1_drop": drops[:, 0].mean(), "macro_f1_drop_sd": drops[:, 0].std(ddof=1),
                     "accuracy_drop": drops[:, 1].mean(), "accuracy_drop_sd": drops[:, 1].std(ddof=1)})
        print(field, np.round(drops.mean(axis=0), 4), round(time.perf_counter() - started), "s", flush=True)
    table = pd.DataFrame(rows).sort_values("macro_f1_drop", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)

    shap = pd.read_csv(SHAP).set_index("original_input_feature")["class_balanced_rank"]
    forest = pd.read_csv(FOREST_PERMUTATION)
    name = next(c for c in forest.columns if c.lower() in ("feature", "field", "feature_name"))
    value = next(c for c in forest.columns if "mean" in c.lower())
    forest_rank = forest.sort_values(value, ascending=False).reset_index(drop=True)[name]
    forest_rank = pd.Series(np.arange(1, len(forest_rank) + 1), index=forest_rank.to_numpy())
    ours = table.set_index("field")["rank"]
    comparison = {}
    for label, other in (("single_forest_shap", shap), ("single_forest_permutation", forest_rank)):
        shared = ours.index.intersection(other.index)
        comparison[label] = {"fields_compared": len(shared), "spearman": float(spearmanr(ours[shared], other[shared]).statistic),
                             "shared_top10": sorted(set(ours[ours <= 10].index) & set(other[other <= 10].index)),
                             "top10_there": list(other.sort_values().index[:10])}
    summary = {"experiment": "ensemble_importance_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "model": str(MODEL.relative_to(ROOT).as_posix()), "flows": FLOWS, "repeats": REPEATS,
               "score_without_shuffling": {"macro_f1": base[0], "accuracy": base[1]},
               "top10": table.head(10)[["field", "macro_f1_drop", "accuracy_drop"]].round(4).to_dict(orient="records"),
               "fields_whose_shuffling_changes_macro_f1_by_less_than_0.001": table[table.macro_f1_drop.abs() < 0.001]["field"].tolist(),
               "comparison": comparison, "seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True)
    table.to_csv(OUT / "permutation_importance.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k2: summary[k2] for k2 in ("score_without_shuffling", "top10", "comparison")}, indent=1))


if __name__ == "__main__":
    main()
