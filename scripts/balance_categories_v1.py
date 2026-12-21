"""Can the classifier gain macro-F1 by balancing its attack categories? Follow-up to set_normal_share_v1.py (21 Dec 2026).

Why: the most likely category is the best answer for accuracy, but not for macro-F1, where a rare category counts as much as a
common one. A usual remedy is one factor per category, multiplied into the probabilities.

What was known before this plan (training folds only, the test file was not opened)
  Members    five more members were tried: extremely randomised trees, XGBoost with square-root class weights, LightGBM with and
             without them, and CatBoost with them. All averages of one to five were scored. The best score was 0.747 against 0.742
             for the present three. With factors the present three reach 0.746 and the best average 0.748.
  Choice     the present three members plus factors: within 0.002 of the best, nothing is trained again and no library is added.
  The test file has been scored twice with this classifier, and test scores for other shares of normal traffic are known.

Plan
  Factors    for the nine attack categories, fitted on the held-out training probabilities as the app uses them (normal share
             0.38). Coordinate search for the highest (macro-F1 + accuracy) / 2. The factor of normal traffic is not touched.
  Score      cross-fitted: factors from four folds, scored on the fifth.
  Threshold  for sending a flow to an analyst: the app's rule (lowest error, at least 80% decided) on all held-out folds.
  Test       one look, the THIRD of this classifier: with factors against the app's present classifier.
  Adoption   macro-F1 and accuracy both higher with both 95% intervals above 0, and at most one percentage point fewer attacks found.

Usage: python scripts/balance_categories_v1.py          -> prints the training-fold scores only
       python scripts/balance_categories_v1.py --test   -> also results/category_balance_v1/summary.json (one time)
       python scripts/balance_categories_v1.py --save   -> models/unsw_nb15_blend_v3/ from the saved result, if it was adopted
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402

PRESENT, OUT = ROOT / "models/unsw_nb15_blend_v2", ROOT / "results/category_balance_v1"
BALANCED = ROOT / "models/unsw_nb15_blend_v3"
STEPS, MOST_ATTACKS_LOST = (0.5, 0.25, 0.12), 0.01


def score(pred: np.ndarray, y: np.ndarray, k: int) -> float:
    return (v3.macro_f1_fast(y, pred, k) + float((pred == y).mean())) / 2


def fit_factors(p: np.ndarray, y: np.ndarray, normal: int) -> np.ndarray:
    logs, k = np.log(np.clip(p, 1e-9, 1)), p.shape[1]
    shift, best = np.zeros(k), score(p.argmax(axis=1), y, k)
    for step in STEPS:
        for j in (c for c in range(k) if c != normal):
            others = logs + shift
            others[:, j] = -np.inf
            rival, level, keep = others.argmax(axis=1), others.max(axis=1), shift[j]
            for move in (-3, -2, -1, 1, 2, 3):
                trial = shift[j] + move * step
                value = score(np.where(logs[:, j] + trial > level, j, rival), y, k)
                if value > best + 1e-5:
                    best, keep = value, trial
            shift[j] = keep
    return np.exp(shift)


def apply(p: np.ndarray, factors: np.ndarray) -> np.ndarray:
    q = p * factors
    return q / q.sum(axis=1, keepdims=True)


def save() -> None:
    result = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if BALANCED.exists() or not result["official_test"]["adopted_by_the_rule"]:
        raise SystemExit("Already saved, or not adopted.")
    model = joblib.load(PRESENT / "classifier.joblib")
    model.factors = model.factors * np.array([result["factors"][c] for c in model.classes_])
    BALANCED.mkdir(parents=True)
    joblib.dump(model, BALANCED / "classifier.joblib", compress=3)
    metadata = {**json.loads((PRESENT / "metadata.json").read_text(encoding="utf-8")), "artifact_sha256": v3.sha256(BALANCED / "classifier.joblib"),
                "abstention_threshold": result["operating_point"]["threshold"], "category_factors": result["factors"],
                "built_by": "scripts/select_unsw_classifier_v3.py, scripts/set_normal_share_v1.py, scripts/balance_categories_v1.py",
                "results": "results/category_balance_v1/summary.json"}
    (BALANCED / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    if "--save" in sys.argv:
        return save()
    if OUT.exists():
        raise SystemExit("Already run: the test file is looked at once.")
    train = pd.read_csv(v3.TRAIN, low_memory=False)
    model = joblib.load(PRESENT / "classifier.joblib")
    classes, fields = list(model.classes_), list(model.feature_names_in_)
    k, normal, number = len(classes), classes.index("Normal"), {c: i for i, c in enumerate(classes)}
    y = train["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    groups, _ = v3.make_exact_groups(train[fields])
    folds = [rest for _, rest in StratifiedGroupKFold(v3.FOLDS, shuffle=True, random_state=v3.SEED).split(train[fields], y, groups=groups)]
    held_out = apply(np.load(v3.OUT / "training_held_out_scores.npz")["probabilities"].astype(float), model.factors)

    balanced, by_fold = np.zeros_like(held_out), []
    for rest in folds:
        others = np.setdiff1d(np.arange(len(y)), rest)
        balanced[rest] = apply(held_out[rest], fit_factors(held_out[others], y[others], normal))
        by_fold.append({n: {"macro_f1": v3.macro_f1_fast(y[rest], p[rest].argmax(axis=1), k), "accuracy": float((p[rest].argmax(axis=1) == y[rest]).mean())}
                        for n, p in (("present", held_out), ("with_factors", balanced))})
    folds_scores = {n: v3.measures(y, p, normal) for n, p in (("present", held_out), ("with_factors", balanced))}
    factors = fit_factors(held_out, y, normal)
    operating = v3.threshold_for(balanced.max(axis=1), balanced.argmax(axis=1) == y)
    shown = ("macro_f1", "accuracy", "balanced_accuracy", "attacks_found", "normal_kept", "calibration_error", "brier")
    print(json.dumps({"training_folds": {n: {m: round(v[m], 4) for m in shown} for n, v in folds_scores.items()},
                      "macro_f1_by_fold": [[round(f[n]["macro_f1"], 4) for n in ("present", "with_factors")] for f in by_fold],
                      "factors": dict(zip(classes, factors.round(3).tolist())), "threshold": operating}, indent=1), flush=True)
    if "--test" not in sys.argv:
        return

    test = pd.read_csv(v3.TEST, low_memory=False)
    truth = test["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    before = np.asarray(model.predict_proba(test[fields]))
    after = apply(before, factors)
    was, new = before.argmax(axis=1), after.argmax(axis=1)
    scores = {"with_factors": v3.measures(truth, after, normal), "present": v3.measures(truth, before, normal)}
    gap = v3.compare(truth, new, was, k)
    lost = scores["present"]["attacks_found"] - scores["with_factors"]["attacks_found"]
    adopt = all(gap[m]["ci95"][0] > 0 for m in ("macro_f1", "accuracy")) and lost <= MOST_ATTACKS_LOST
    sure = after.max(axis=1) >= operating["threshold"]
    per_class = {n: precision_recall_fscore_support(truth, p, labels=range(k), zero_division=0)[2] for n, p in (("with_factors", new), ("present", was))}
    summary = {"experiment": "category_balance_v1", "plan": __doc__, "classes": classes, "looks_at_the_test_file": 3,
               "training_folds_cross_fitted": folds_scores, "by_fold": by_fold, "factors": dict(zip(classes, factors.tolist())), "operating_point": operating,
               "official_test": {**scores, "difference": gap, "attacks_found_lost": lost, "adopted_by_the_rule": bool(adopt),
                                 "at_threshold": {"coverage": float(sure.mean()), "accuracy": float((new == truth)[sure].mean())},
                                 "f1_per_class": {n: dict(zip(classes, f.tolist())) for n, f in per_class.items()}}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"test": {n: {m: round(v[m], 4) for m in shown} for n, v in scores.items()}, "difference": gap, "attacks_found_lost": lost,
                      "at_threshold": summary["official_test"]["at_threshold"], "adopt": adopt,
                      "f1": {c: [round(per_class[n][i], 3) for n in ("present", "with_factors")] for i, c in enumerate(classes)}}, indent=1))


if __name__ == "__main__":
    main()
