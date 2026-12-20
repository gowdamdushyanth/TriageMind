"""Permutation importance for the UNSW-NB15 *multiclass* Random Forest (the model SHAP explains).

The older `generate_permutation_importance.py` measured the binary model
(models/unsw_nb15/random_forest.joblib). This script measures the multiclass model
(models/unsw_nb15_multiclass/random_forest.joblib) so that impurity, permutation and SHAP
importance refer to the same model.

Rows: official-test rows whose exact 42-feature vector never occurs in training (73,791).
Score: macro-F1 over all 10 classes. 5 repeats, random_state 42. Raw columns are permuted
before the saved preprocessing pipeline, so each categorical column is one feature.
No retraining, no tuning; refuses to overwrite.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from explain_unsw_shap_v5 import sha256  # noqa: E402

TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODEL = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUT = ROOT / "results/unsw_multiclass_permutation_importance_v1"
REPEATS, SEED = 5, 42


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    train = pd.read_csv(TRAIN, low_memory=False)
    test = pd.read_csv(TEST, low_memory=False)
    features = [c for c in train.columns if c not in {"id", "label", "attack_cat"}]
    train_groups, _ = make_exact_groups(train[features])
    test_groups, _ = make_exact_groups(test[features])
    seen = set(int(g) for g in train_groups.tolist())
    unseen = np.array([int(g) not in seen for g in test_groups.tolist()])
    rows = test.loc[unseen].reset_index(drop=True)
    x, y = rows[features], rows["attack_cat"].astype(str).to_numpy()

    model = joblib.load(MODEL)
    labels = [str(c) for c in model.named_steps["classifier"].classes_]
    scorer = make_scorer(f1_score, average="macro", labels=labels, zero_division=0)
    baseline = float(scorer(model, x, y))
    print(f"{len(rows)} train-disjoint rows; baseline macro-F1 {baseline:.4f}; permuting 42 features x {REPEATS}", flush=True)
    result = permutation_importance(model, x, y, scoring=scorer, n_repeats=REPEATS, random_state=SEED, n_jobs=1)

    OUT.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame({
        "feature": features,
        "macro_f1_decrease_mean": result.importances_mean,
        "macro_f1_decrease_std": result.importances_std,
        **{f"repeat_{i + 1}": result.importances[:, i] for i in range(REPEATS)},
    }).sort_values("macro_f1_decrease_mean", ascending=False)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.to_csv(OUT / "permutation_importance.csv", index=False)
    summary = {
        "experiment": "unsw_multiclass_permutation_importance_v1",
        "model": str(MODEL.relative_to(ROOT)).replace("\\", "/"),
        "model_sha256": sha256(MODEL),
        "training_csv_sha256": sha256(TRAIN),
        "test_csv_sha256": sha256(TEST),
        "rows": "official-test rows whose exact 42-feature vector never occurs in training",
        "n_rows": int(len(rows)),
        "class_support": pd.Series(y).value_counts().to_dict(),
        "scoring": "macro-F1 over all 10 classes (zero_division=0)",
        "baseline_macro_f1": baseline,
        "n_repeats": REPEATS,
        "random_state": SEED,
        "features_with_positive_mean_decrease": int((result.importances_mean > 0).sum()),
        "top10": table.head(10)[["feature", "macro_f1_decrease_mean", "macro_f1_decrease_std"]].to_dict(orient="records"),
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Measures reliance of this fitted model on each raw column, not causality.",
            "Correlated features share importance; permuting one can understate a group (for example the TTL and count features).",
            "Evaluated on the official test split restricted to train-disjoint vectors; used only for description, never for tuning.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"baseline_macro_f1": round(baseline, 4), "top10": [r["feature"] for r in summary["top10"]], "seconds": round(summary["elapsed_seconds"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
