"""Would other kinds of model, or more of them, improve the averaged classifier? (21 Dec 2026)

Training file only, with the folds and fields of select_unsw_classifier_v3.py. The test file is never opened.
Besides the three present members: extremely randomised trees, XGBoost with square-root class weights, LightGBM with and without
such weights, and CatBoost with them. Every average of one to five members is scored by (macro-F1 + accuracy) / 2.

Result: the best score is 0.747 against 0.742 for the present three. Balancing the categories (balance_categories_v1.py) brings
the present three to nearly the same level, so no member was added.

LightGBM and CatBoost are not in requirements.txt, because the app does not use them: pip install lightgbm catboost

Usage: python scripts/try_more_members_v1.py    -> results/more_members_v1/scores.csv    (about 25 minutes)
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402

OUT, THREADS = ROOT / "results/more_members_v1", 13


def candidates() -> dict:
    """Each model with the power of its class weights (0 = none, 0.5 = square root)."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier

    light = {"n_estimators": 350, "learning_rate": 0.05, "num_leaves": 95, "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
             "colsample_bytree": 0.5, "reg_lambda": 5, "random_state": v3.SEED, "n_jobs": THREADS, "verbose": -1}
    boosted = XGBClassifier(**v3.members()["xgboost"].get_params())
    return {**{name: (model.set_params(n_jobs=THREADS), 0) for name, model in v3.members().items()},
            "extra_balanced": (ExtraTreesClassifier(150, min_samples_leaf=2, max_features=0.4, class_weight="balanced", random_state=v3.SEED, n_jobs=THREADS), 0),
            "xgb_sqrt": (boosted.set_params(n_jobs=THREADS), 0.5), "lgbm": (LGBMClassifier(**light), 0), "lgbm_sqrt": (LGBMClassifier(**light), 0.5),
            "cat_sqrt": (CatBoostClassifier(iterations=700, learning_rate=0.12, depth=8, loss_function="MultiClass", random_seed=v3.SEED, thread_count=THREADS,
                                            verbose=False, allow_writing_files=False), 0.5)}


def weights(y: np.ndarray, power: float) -> np.ndarray:
    count = np.bincount(y)
    w = (len(y) / (len(count) * count)) ** power
    return w[y] / w[y].mean()


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    train = pd.read_csv(v3.TRAIN, low_memory=False)
    X, labels = train[[c for c in train.columns if c not in v3.NON_FEATURE_COLUMNS]], train["attack_cat"].astype(str).str.strip()
    classes = sorted(labels.unique())
    y, k = labels.map({c: i for i, c in enumerate(classes)}).to_numpy(), len(classes)
    groups, _ = v3.make_exact_groups(X)
    folds = list(StratifiedGroupKFold(v3.FOLDS, shuffle=True, random_state=v3.SEED).split(X, y, groups=groups))
    held_out = {name: np.zeros((len(y), k), np.float32) for name in candidates()}
    for fit, rest in folds:
        features = v3.FlowFeatures().fit(X.iloc[fit])
        a, b = features.transform(X.iloc[fit]), features.transform(X.iloc[rest])
        for name, (model, power) in candidates().items():
            held_out[name][rest] = model.fit(a, y[fit], sample_weight=weights(y[fit], power) if power else None).predict_proba(b)
    rows = []
    for size in range(1, 6):
        for chosen in itertools.combinations(held_out, size):
            pred = sum(held_out[n] for n in chosen).argmax(axis=1)
            f1 = np.mean([v3.macro_f1_fast(y[r], pred[r], k) for _, r in folds])
            accuracy = np.mean([(pred[r] == y[r]).mean() for _, r in folds])
            rows.append({"members": "+".join(sorted(chosen)), "macro_f1": f1, "accuracy": accuracy, "choice_score": (f1 + accuracy) / 2})
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).sort_values("choice_score", ascending=False).to_csv(OUT / "scores.csv", index=False)


if __name__ == "__main__":
    main()
