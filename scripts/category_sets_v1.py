"""A short list of possible attack categories instead of one forced answer (conformal prediction sets).

PLAN, written on 26 Dec 2026 before the first run.
Why     The classifier must name one of ten categories, but several UNSW-NB15 attack categories overlap: identical flows carry
        different labels, so no model can always name the right one. A list with a stated chance of holding the right category
        tells the analyst more than one uncertain name.
Classifier  the app's present one (models/unsw_nb15_blend_v3). It is not changed; the lists are built from its probabilities.
Lists   from the held-out training probabilities (five folds), aimed at holding the right category for 90% of flows:
          one_limit       a category is listed if its probability reaches one common limit
          running_sum     categories are listed from the most likely down until their probabilities add up to a limit
          own_limits      each category has its own limit, so that 90% of the flows of every category keep it
        A list is never empty: it always holds the classifier's own answer.
Choice  on the training folds only, cross-fitted (limits from four folds, scored on the fifth): of the ways that hold the right
        category for at least 90% of all flows and at least 80% of the flows of every category, the one with the shortest
        average list on attack flows. If none does, own_limits.
Test    one look at the official test file for the chosen way. It is the fourth look at that file and changes nothing in the
        classifier. The training and test files differ, so the 90% may not hold there; the measured share is what counts.
Measures    share of flows whose list holds the right category (all, per category, average over categories), length of the list,
        share of lists with one category; next to them the share right for the classifier's single answer and for its two most
        likely categories. 95% intervals from 2,000 bootstrap samples of flows.

Usage: python scripts/category_sets_v1.py          -> training folds only
       python scripts/category_sets_v1.py --test   -> also results/category_sets_v1/summary.json and the limits (one time)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402

MODEL, OUT = ROOT / "models/unsw_nb15_blend_v3", ROOT / "results/category_sets_v1"
TARGET, LOWEST_CATEGORY, WAYS = 0.90, 0.80, ("one_limit", "running_sum", "own_limits")


def lower_limit(scores: np.ndarray) -> float:
    """The limit that at least TARGET of ``scores`` reach, with the finite-sample correction of split conformal prediction."""
    rank = int(np.floor((1 - TARGET) * (len(scores) + 1)))  # this many of the smallest scores may fall below the limit
    return float(np.sort(scores)[rank - 1]) if rank >= 1 else 0.0


def running_sums(p: np.ndarray) -> np.ndarray:
    """For every category: the summed probability of the categories that are more likely than it."""
    order = np.argsort(-p, axis=1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=1)
    out = np.empty_like(p)
    np.put_along_axis(out, order, np.cumsum(ordered, axis=1) - ordered, axis=1)
    return out


def fit(way: str, p: np.ndarray, y: np.ndarray) -> list[float]:
    own = p[np.arange(len(y)), y]
    if way == "one_limit":
        return [lower_limit(own)] * p.shape[1]
    if way == "own_limits":
        return [lower_limit(own[y == c]) for c in range(p.shape[1])]
    return [-lower_limit(-running_sums(p)[np.arange(len(y)), y])] * p.shape[1]


def lists(way: str, p: np.ndarray, limits: list[float]) -> np.ndarray:
    held = running_sums(p) <= np.array(limits) if way == "running_sum" else p >= np.array(limits)
    held[np.arange(len(p)), p.argmax(axis=1)] = True
    return held


def measures(held: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    normal, right, size = classes.index("Normal"), held[np.arange(len(y)), y], held.sum(axis=1)
    each = {c: float(right[y == i].mean()) for i, c in enumerate(classes)}
    return {"holds_right": float(right.mean()), "holds_right_attacks": float(right[y != normal].mean()),
            "holds_right_category_average": float(np.mean(list(each.values()))), "holds_right_each": each,
            "length": float(size.mean()), "length_attacks": float(size[y != normal].mean()),
            "one_category": float((size == 1).mean()), "one_category_attacks": float((size[y != normal] == 1).mean()),
            "longest": int(size.max())}


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run: the test file is looked at once.")
    model = joblib.load(MODEL / "classifier.joblib")
    classes, fields = list(model.classes_), list(model.feature_names_in_)
    number = {c: i for i, c in enumerate(classes)}
    train = pd.read_csv(v3.TRAIN, low_memory=False)
    y = train["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    p = np.load(v3.OUT / "training_held_out_scores.npz")["probabilities"].astype(float) * model.factors
    p /= p.sum(axis=1, keepdims=True)
    groups, _ = v3.make_exact_groups(train[fields])
    crossed = {way: np.zeros(p.shape, dtype=bool) for way in WAYS}
    for others, rest in StratifiedGroupKFold(v3.FOLDS, shuffle=True, random_state=v3.SEED).split(train[fields], y, groups=groups):
        for way in WAYS:
            crossed[way][rest] = lists(way, p[rest], fit(way, p[others], y[others]))
    folds = {way: measures(held, y, classes) for way, held in crossed.items()}
    good = [w for w in WAYS if folds[w]["holds_right"] >= TARGET and min(folds[w]["holds_right_each"].values()) >= LOWEST_CATEGORY]
    chosen = min(good, key=lambda w: folds[w]["length_attacks"]) if good else "own_limits"
    limits = fit(chosen, p, y)
    show = lambda m: {k: round(v, 3) for k, v in m.items() if not isinstance(v, dict)}  # noqa: E731
    print(json.dumps({"training_folds": {w: {**show(m), "lowest_category": round(min(m["holds_right_each"].values()), 3)} for w, m in folds.items()},
                      "chosen": chosen, "limits": dict(zip(classes, np.round(limits, 4).tolist()))}, indent=1), flush=True)
    if "--test" not in sys.argv:
        return

    test = pd.read_csv(v3.TEST, low_memory=False)
    truth = test["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    q = np.asarray(model.predict_proba(test[fields]))
    held, attack = lists(chosen, q, limits), truth != number["Normal"]
    rank = (q > q[np.arange(len(q)), truth][:, None]).sum(axis=1)
    right = {"list": held[np.arange(len(q)), truth], "single_answer": q.argmax(axis=1) == truth, "two_most_likely": rank < 2}
    rng, n = np.random.default_rng(42), len(truth)
    draws = [rng.integers(0, n, n) for _ in range(2000)]
    interval = lambda v: np.percentile([v[d].mean() for d in draws], [2.5, 97.5]).tolist()  # noqa: E731
    attack_only = lambda v: np.percentile([v[d][attack[d]].mean() for d in draws], [2.5, 97.5]).tolist()  # noqa: E731
    summary = {"experiment": "category_sets_v1", "plan": __doc__, "classes": classes, "looks_at_the_test_file": 4, "target": TARGET,
               "training_folds_cross_fitted": folds, "chosen": chosen, "limits": dict(zip(classes, limits)),
               "official_test": {"lists": measures(held, truth, classes),
                                 "right": {k: {"all": float(v.mean()), "all_ci95": interval(v), "attacks": float(v[attack].mean()),
                                               "attacks_ci95": attack_only(v),
                                               "each": {c: float(v[truth == i].mean()) for i, c in enumerate(classes)}} for k, v in right.items()}}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"test": show(summary["official_test"]["lists"]),
                      "right": {k: {"all": round(v["all"], 3), "attacks": round(v["attacks"], 3), "ci": np.round(v["attacks_ci95"], 3).tolist(),
                                    "each": {c: round(x, 2) for c, x in v["each"].items()}} for k, v in summary["official_test"]["right"].items()}}, indent=1))


if __name__ == "__main__":
    main()
