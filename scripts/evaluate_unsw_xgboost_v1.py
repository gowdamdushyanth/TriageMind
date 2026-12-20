"""XGBoost under the same rules as the other UNSW-NB15 models (20 Dec 2026).

The synopsis lists XGBoost as optional. The project used scikit-learn's histogram gradient boosting, which is the same
kind of method, so this run checks whether the choice of package changes the result.

Plan, fixed before the run:
- Settings copied from the histogram gradient boosting runs: 100 rounds, learning rate 0.1, at most 31 leaves, no depth
  limit, no early stopping; L2 penalty 1.0 on the official split and 0.0 on the grouped folds, as there. One setting has
  no exact equivalent: scikit-learn needs 20 rows per leaf, XGBoost keeps its default minimum child weight of 1.
- Same 42 fields and the same one-hot coding, fitted on training rows only.
- Official split: equal or default class weights are chosen on the same grouped validation fold of the training file as
  in results/unsw_model_comparison_v1; the model is then fitted on the whole training file and scored once on the test file.
- Grouped five-fold: the saved folds of results/unsw_grouped_three_model_v1 (identical flows never cross folds), in
  three conditions: equal weights, default weights, and tuned in inner folds over 100 or 200 rounds and both weightings,
  the same choices histogram gradient boosting had.
- XGBoost minus each other model is tested with the same corrected resampled t-test on the five folds.
- The app's model does not change because of this run.

Usage: python scripts/evaluate_unsw_xgboost_v1.py    -> results/unsw_xgboost_v1/ (refuses to overwrite)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(folder))

from compare_grouped_three_model_folds_v1 import RUNS, corrected_t  # noqa: E402
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from evaluate_unsw_grouped_three_model_v1 import sha256_file, validate_inputs  # noqa: E402

OUT = ROOT / "results/unsw_xgboost_v1"
OTHERS = ROOT / "results/unsw_grouped_three_model_v1"
CONFIG = ROOT / "configs/unsw_grouped_three_model_balanced_v1.json"
TEST_CSV = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
WEIGHTS = ("default", "balanced")
ROUNDS = (100, 200)


def settings(l2: float, seed: int, rounds: int = 100) -> dict:
    return {"n_estimators": rounds, "learning_rate": 0.1, "max_leaves": 31, "max_depth": 0, "grow_policy": "lossguide",
            "tree_method": "hist", "reg_lambda": l2, "random_state": seed, "n_jobs": 4}


def encoder(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                              ("numeric", "passthrough", numeric)], sparse_threshold=0.0)


def fit_predict(train, y_train, others: list, weight: str, parameters: dict) -> list[np.ndarray]:
    """Fit on encoded training rows and predict every matrix in ``others``."""
    model = xgboost.XGBClassifier(**parameters)
    model.fit(train, y_train, sample_weight=compute_sample_weight("balanced", y_train) if weight == "balanced" else None)
    return [model.predict(x) for x in others]


def scores(true: np.ndarray, predicted: np.ndarray, classes: int) -> dict[str, float]:
    f1 = lambda average: float(f1_score(true, predicted, labels=range(classes), average=average, zero_division=0))  # noqa: E731
    return {"accuracy": float(accuracy_score(true, predicted)), "macro_f1": f1("macro"), "weighted_f1": f1("weighted"),
            "balanced_accuracy": float(balanced_accuracy_score(true, predicted))}


def best(candidates: list[dict], key: str) -> dict:
    """Highest score; ties go to default weights, then to fewer rounds."""
    return max(candidates, key=lambda c: (c[key], c["class_weight"] == "default", -c.get("rounds", 0)))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train_csv = ROOT / config["training_csv"]
    if sha256_file(train_csv) != config["expected_training_csv_sha256"]:
        raise ValueError("The training file is not the official one")
    frame = pd.read_csv(train_csv, low_memory=False)
    features, folds, classes = validate_inputs(
        frame, pd.read_csv(ROOT / config["fold_manifest_csv"], dtype={"feature_group_fingerprint_hex": str}), config)
    categorical = config["categorical_columns"]
    numeric = [c for c in features if c not in categorical]
    code = {name: i for i, name in enumerate(classes)}
    labels = lambda table: table[config["target_column"]].astype(str).str.strip().map(code).to_numpy()  # noqa: E731
    X, y = frame[features], labels(frame)

    def encoded(fit_rows, *other):
        prepare = encoder(categorical, numeric).fit(X.iloc[fit_rows])
        return [prepare.transform(table).astype(np.float32) for table in (X.iloc[fit_rows], *other)]

    # Official split
    groups, _ = make_exact_groups(X)
    fit_rows, check_rows = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    fit_x, check_x = encoded(fit_rows, X.iloc[check_rows])
    choice = [{"class_weight": w, "validation_macro_f1": scores(y[check_rows], fit_predict(
        fit_x, y[fit_rows], [check_x], w, settings(1.0, 42))[0], len(classes))["macro_f1"]} for w in WEIGHTS]
    chosen = best(choice, "validation_macro_f1")["class_weight"]
    del fit_x, check_x
    test = pd.read_csv(TEST_CSV, low_memory=False)
    all_x, test_x = encoded(np.arange(len(X)), test[features])
    prediction = fit_predict(all_x, y, [test_x], chosen, settings(1.0, 42))[0]
    y_test = labels(test)
    per_class = f1_score(y_test, prediction, labels=range(len(classes)), average=None, zero_division=0)
    official = {"class_weight_choice": choice, "class_weight": chosen, **scores(y_test, prediction, len(classes)),
                "f1_per_class": dict(zip(classes, map(float, per_class)))}
    del all_x, test_x
    print("official", {k: official[k] for k in ("class_weight", "accuracy", "macro_f1")}, flush=True)

    # Grouped five-fold
    rows = []
    for fold in config["folds"]:
        seed = int(config["seed_by_fold"][str(fold)])
        outer, held_out = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        inner_scores = {(w, r): [] for w in WEIGHTS for r in ROUNDS}
        for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X.iloc[outer], y[outer], groups[outer]):
            a_x, b_x = encoded(outer[a], X.iloc[outer[b]])
            for (w, r), found in inner_scores.items():
                found.append(scores(y[outer[b]], fit_predict(a_x, y[outer[a]], [b_x], w, settings(0.0, seed, r))[0], len(classes))["macro_f1"])
        tuned = best([{"class_weight": w, "rounds": r, "inner_macro_f1": float(np.mean(s))} for (w, r), s in inner_scores.items()], "inner_macro_f1")
        outer_x, held_x = encoded(outer, X.iloc[held_out])
        fitted = {}
        for condition, w, r in (("balanced", "balanced", 100), ("unweighted", "default", 100), ("tuned", tuned["class_weight"], tuned["rounds"])):
            if (w, r) not in fitted:
                fitted[w, r] = fit_predict(outer_x, y[outer], [held_x], w, settings(0.0, seed, r))[0]
            rows.append({"condition": condition, "fold": int(fold), "n": len(held_out), "class_weight": w, "rounds": r,
                         "inner_macro_f1": tuned["inner_macro_f1"] if condition == "tuned" else None,
                         **scores(y[held_out], fitted[w, r], len(classes))})
        print("fold", fold, tuned, {r["condition"]: round(r["macro_f1"], 4) for r in rows[-3:]}, flush=True)
    table = pd.DataFrame(rows)

    grouped = {}
    for condition, run in RUNS.items():
        mine = table[table["condition"] == condition].set_index("fold")
        others = pd.read_csv(OTHERS / run / "fold_metrics.csv").pivot(index="fold", columns="model", values="f1_macro")
        share = float(mine["n"].mean() / mine["n"].sum())
        grouped[condition] = {"mean_macro_f1": {"xgboost": float(mine["macro_f1"].mean()), **others.mean().to_dict()}, "xgboost_minus": {}}
        for name in others:
            difference = mine["macro_f1"] - others[name]
            grouped[condition]["xgboost_minus"][name] = {
                "mean": float(difference.mean()), "folds_where_xgboost_is_better": int((difference > 0).sum()), **corrected_t(difference, share)}

    OUT.mkdir(parents=True)
    table.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame({"source_test_row_index": np.arange(len(test)), "xgboost_prediction": np.array(classes)[prediction]}).to_csv(
        OUT / "test_predictions.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "experiment": "unsw_xgboost_v1", "plan": __doc__, "xgboost": xgboost.__version__, "settings": settings(1.0, 42),
        "training_sha256": sha256_file(train_csv), "test_sha256": sha256_file(TEST_CSV), "official_test": official,
        "grouped_five_fold": grouped, "seconds": round(time.perf_counter() - started)}, indent=2), encoding="utf-8")
    print(json.dumps(grouped, indent=1))


if __name__ == "__main__":
    main()
