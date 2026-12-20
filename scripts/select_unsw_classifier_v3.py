"""A more accurate attack-category classifier, chosen on the training file, with one look at the official test file.

Why: the app's forest (models/unsw_nb15_multiclass_calibrated_v1) learned from three of five folds of the training file,
and the v2 candidate gained macro-F1 but lost accuracy. The aim here is to raise both.

Plan, fixed on 20 Dec 2026 before the test file was touched
  Data       the official training file and the folds of select_unsw_classifier_v2.py (identical flows never cross folds).
  Before     a first comparison on the same training folds tried forests with and without class weights, extremely
             randomised trees, XGBoost and a small neural network, and all their averages. The best average and smaller
             versions of its members are the candidates here. No test flow was used.
  Members    balanced    forest, 100 trees, at least 3 flows per leaf, equal class weights
             unweighted  forest, 100 trees, at least 5 flows per leaf, 30% of the fields per split
             xgboost     400 rounds, learning rate 0.06, depth 9, rows 0.8, fields 0.6
             Fields: the 42 of the dataset and 5 ratios, without the two random TCP start numbers.
  Candidates every member alone and every average of two or three. The most likely category is the answer.
  Choice     highest (mean macro-F1 + mean accuracy) / 2 over the five held-out folds.
  Confidence one power, fitted on the held-out probabilities (log loss). It does not change any answer. The threshold for
             sending a flow to an analyst is the app's rule: lowest error among thresholds that keep at least 80%.
  Final      members fitted on the whole training file.
  Test       one look: the chosen model against the app's current one. Paired bootstrap (2,000) and McNemar's test.
  Adoption   only if macro-F1 and accuracy are both higher on the test file with both 95% intervals above 0.
  Also shown the chosen model after its class shares are adjusted to the test traffic (Saerens et al., 2002). That uses the
             test flows without their labels, so it is reported apart and is not the main result.
  The official test file has been used by earlier experiments of this project, so it is not a fresh test.

Usage: python scripts/select_unsw_classifier_v3.py    -> results/unsw_classifier_selection_v3/, models/unsw_nb15_blend_v1/
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from select_unsw_classifier_v2 import macro_f1_fast  # noqa: E402
from src.triage.flow_classifier import BlendedFlowClassifier, FlowFeatures, sharpen  # noqa: E402
from train_unsw_multiclass import NON_FEATURE_COLUMNS  # noqa: E402

TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
APP = ROOT / "models/unsw_nb15_multiclass_calibrated_v1"
OUT, MODEL = ROOT / "results/unsw_classifier_selection_v3", ROOT / "models/unsw_nb15_blend_v1"
SEED, FOLDS, BOOTSTRAP, THREADS, MIN_COVERAGE = 42, 5, 2000, 10, 0.80


def members() -> dict:
    return {"balanced": RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=THREADS),
            "unweighted": RandomForestClassifier(100, min_samples_leaf=5, max_features=0.3, random_state=SEED, n_jobs=THREADS),
            "xgboost": XGBClassifier(n_estimators=400, learning_rate=0.06, max_depth=9, min_child_weight=3, subsample=0.8,
                                     colsample_bytree=0.6, reg_lambda=2, tree_method="hist", random_state=SEED, n_jobs=THREADS)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_error(p: np.ndarray, right: np.ndarray, bins: int = 15) -> float:
    where = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[where == b].mean() - right[where == b].mean()) * (where == b).mean() for b in np.unique(where)))


def adjust_shares(p: np.ndarray, trained: np.ndarray, rounds: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Expectation maximisation for changed class shares (Saerens et al., 2002). Uses no labels."""
    shares = trained.copy()
    for _ in range(rounds):
        new = p * (shares / trained)
        new /= new.sum(axis=1, keepdims=True)
        if np.abs(new.mean(axis=0) - shares).max() < 1e-8:
            break
        shares = new.mean(axis=0)
    return new, shares


def measures(y: np.ndarray, p: np.ndarray, normal: int) -> dict:
    k, pred = p.shape[1], p.argmax(axis=1)
    second = np.argsort(-p, axis=1)[:, :2]
    one_hot = np.eye(k)[y]
    precision, recall, _, _ = precision_recall_fscore_support(y, pred, labels=range(k), average="macro", zero_division=0)
    return {"macro_f1": macro_f1_fast(y, pred, k), "accuracy": float((pred == y).mean()), "balanced_accuracy": float(recall),
            "precision_macro": float(precision), "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "right_in_first_two": float((second == y[:, None]).any(axis=1).mean()),
            "attack_or_normal_accuracy": float(((pred != normal) == (y != normal)).mean()),
            "attacks_found": float((pred[y != normal] != normal).mean()), "normal_kept": float((pred[y == normal] == normal).mean()),
            "roc_auc_ovr_macro": float(roc_auc_score(one_hot, p, average="macro")),
            "pr_auc_ovr_macro": float(average_precision_score(one_hot, p, average="macro")),
            "brier": float(((p - one_hot) ** 2).sum(axis=1).mean()), "calibration_error": calibration_error(p.max(axis=1), pred == y)}


def threshold_for(confidence: np.ndarray, right: np.ndarray) -> dict:
    """The app's rule: the lowest error among the thresholds that still decide at least 80% of the flows."""
    order = np.argsort(-confidence, kind="stable")
    c, errors = confidence[order], np.cumsum(~right[order])
    kept = np.arange(1, len(c) + 1)
    last = np.r_[c[1:] != c[:-1], True] & (kept >= MIN_COVERAGE * len(c))
    best = min(np.flatnonzero(last), key=lambda i: (errors[i] / kept[i], -kept[i]))
    return {"threshold": float(c[best]), "coverage": float(kept[best] / len(c)), "accuracy": float(1 - errors[best] / kept[best])}


def compare(y: np.ndarray, new: np.ndarray, old: np.ndarray, k: int) -> dict:
    rng, gaps = np.random.default_rng(SEED), {"macro_f1": [], "accuracy": []}
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(y), len(y))
        gaps["macro_f1"].append(macro_f1_fast(y[i], new[i], k) - macro_f1_fast(y[i], old[i], k))
        gaps["accuracy"].append(float((new[i] == y[i]).mean() - (old[i] == y[i]).mean()))
    point = {"macro_f1": macro_f1_fast(y, new, k) - macro_f1_fast(y, old, k), "accuracy": float((new == y).mean() - (old == y).mean())}
    b, c = int(((new == y) & (old != y)).sum()), int(((new != y) & (old == y)).sum())
    return {**{m: {"difference": point[m], "ci95": np.percentile(g, [2.5, 97.5]).tolist()} for m, g in gaps.items()},
            "mcnemar": {"only_new_right": b, "only_old_right": c, "p": float(binomtest(b, b + c, 0.5).pvalue)}}


def main() -> None:
    if OUT.exists() or MODEL.exists():
        raise SystemExit("Already run: the test file is looked at once.")
    started = time.perf_counter()
    train = pd.read_csv(TRAIN, low_memory=False)
    fields = [c for c in train.columns if c not in NON_FEATURE_COLUMNS]
    labels = train["attack_cat"].astype(str).str.strip()
    classes = sorted(labels.unique())
    k, normal = len(classes), classes.index("Normal")
    number = {c: i for i, c in enumerate(classes)}
    X, y = train[fields], labels.map(number).to_numpy()
    groups, _ = make_exact_groups(X)
    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, groups=groups))

    held_out = {name: np.zeros((len(y), k)) for name in members()}
    for number_of_fold, (fit, rest) in enumerate(folds, 1):
        features = FlowFeatures().fit(X.iloc[fit])
        a, b = features.transform(X.iloc[fit]), features.transform(X.iloc[rest])
        for name, model in members().items():
            held_out[name][rest] = model.fit(a, y[fit]).predict_proba(b)
        print(f"fold {number_of_fold} done after {time.perf_counter() - started:.0f} s", flush=True)

    rows = []
    for size in (1, 2, 3):
        for chosen in itertools.combinations(held_out, size):
            pred = np.mean([held_out[n] for n in chosen], axis=0).argmax(axis=1)
            f1 = [macro_f1_fast(y[r], pred[r], k) for _, r in folds]
            accuracy = [float((pred[r] == y[r]).mean()) for _, r in folds]
            rows.append({"members": "+".join(chosen), "macro_f1": np.mean(f1), "accuracy": np.mean(accuracy), "macro_f1_sd": np.std(f1, ddof=1),
                         "accuracy_sd": np.std(accuracy, ddof=1), "choice_score": (np.mean(f1) + np.mean(accuracy)) / 2})
    table = pd.DataFrame(rows).sort_values("choice_score", ascending=False).reset_index(drop=True)
    print(table.round(4).to_string(), flush=True)
    chosen = table.loc[0, "members"].split("+")

    blend = np.mean([held_out[n] for n in chosen], axis=0)
    power = float(minimize_scalar(lambda a: log_loss(y, sharpen(blend, a), labels=range(k)), bounds=(0.3, 4.0), method="bounded").x)
    calibrated = sharpen(blend, power)
    operating = threshold_for(calibrated.max(axis=1), calibrated.argmax(axis=1) == y)
    training = {**measures(y, calibrated, normal), "calibration_error_before": calibration_error(blend.max(axis=1), blend.argmax(axis=1) == y)}
    print("chosen", chosen, "power", round(power, 3), "threshold", operating, flush=True)

    features = FlowFeatures().fit(X)
    matrix = features.transform(X)
    final = BlendedFlowClassifier(features, {n: m.fit(matrix, y) for n, m in members().items() if n in chosen}, classes, power)

    test = pd.read_csv(TEST, low_memory=False)
    truth = test["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    old = joblib.load(APP / "calibrated_random_forest.joblib")
    probabilities = {"new": final.predict_proba(test[fields]),
                     "app_until_now": old.predict_proba(test[fields])[:, [list(map(str, old.classes_)).index(c) for c in classes]]}
    share = np.bincount(y, minlength=k) / len(y)
    adjusted, estimated = adjust_shares(probabilities["new"], share)
    scores = {n: measures(truth, p, normal) for n, p in probabilities.items()}
    pred = {n: p.argmax(axis=1) for n, p in probabilities.items()}
    gap = compare(truth, pred["new"], pred["app_until_now"], k)
    confident = probabilities["new"].max(axis=1) >= operating["threshold"]
    adopt = all(gap[m]["ci95"][0] > 0 for m in ("macro_f1", "accuracy"))
    per_class = {n: precision_recall_fscore_support(truth, p, labels=range(k), zero_division=0) for n, p in pred.items()}
    summary = {
        "experiment": "unsw_classifier_selection_v3", "plan": __doc__, "classes": classes,
        "inputs": {p.name: sha256(p) for p in (TRAIN, TEST)}, "members": chosen,
        "held_out_training_folds": {"table": table.to_dict("records"), "chosen": training, "power": power, "operating_point": operating},
        "official_test": {**scores, "difference": gap, "adopted_by_the_rule": adopt,
                          "at_threshold": {"coverage": float(confident.mean()), "accuracy": float((pred["new"] == truth)[confident].mean())},
                          "per_class": {n: {c: {"precision": float(v[0][i]), "recall": float(v[1][i]), "f1": float(v[2][i]), "flows": int(v[3][i])}
                                            for i, c in enumerate(classes)} for n, v in per_class.items()},
                          "confusion_rows_truth": np.bincount(truth * k + pred["new"], minlength=k * k).reshape(k, k).tolist()},
        "with_shares_adjusted_to_unlabelled_test_traffic": {
            **measures(truth, adjusted, normal), "estimated_shares": dict(zip(classes, estimated.round(4).tolist())),
            "training_shares": dict(zip(classes, share.round(4).tolist())), "true_shares": dict(zip(classes, (np.bincount(truth, minlength=k) / len(truth)).round(4).tolist()))},
    }
    MODEL.mkdir(parents=True)
    joblib.dump(final, MODEL / "classifier.joblib", compress=3)
    metadata = {"artifact": "classifier.joblib", "artifact_sha256": sha256(MODEL / "classifier.joblib"), "classes": classes, "normal_class": "Normal",
                "feature_columns": fields, "categorical_columns": ["proto", "service", "state"], "abstention_threshold": operating["threshold"],
                "members": chosen, "calibration_method": f"one power ({power:.4f}) fitted on held-out folds", "trained_on": "whole official training file",
                "training_sha256": sha256(TRAIN), "built_by": "scripts/select_unsw_classifier_v3.py", "results": "results/unsw_classifier_selection_v3/summary.json"}
    (MODEL / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    OUT.mkdir(parents=True)
    summary["seconds"] = round(time.perf_counter() - started)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table.to_csv(OUT / "held_out_scores.csv", index=False)
    np.savez_compressed(OUT / "training_held_out_scores.npz", probabilities=calibrated.astype(np.float32))
    print(json.dumps({"test": scores, "difference": gap, "adopt": adopt, "at_threshold": summary["official_test"]["at_threshold"],
                      "adjusted": {m: v for m, v in summary["with_shares_adjusted_to_unlabelled_test_traffic"].items() if not isinstance(v, dict)}}, indent=1))


if __name__ == "__main__":
    main()
