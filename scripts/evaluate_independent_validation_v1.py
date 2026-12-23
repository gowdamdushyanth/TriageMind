"""Two checks of the classifier's test score that the project guide asked for (22 Dec 2026). Nothing is chosen or changed here.

1 REPEATED FLOWS   10.4% of the official test flows have exactly the same 42 field values as a training flow, and 10.7% have a
                   twin in the test file with another category (results/unsw_limits_v1). Does the app's classifier score
                   differently on test flows whose values never occur in training? Scores on: all flows; flows whose values
                   occur in training; flows whose values do not; one copy of each distinct (values, category) of the test file.

2 REUSE OF THE     The official test file was scored three times to decide whether a change was adopted:
  TEST FILE          look 1  models/unsw_nb15_blend_v1 against the earlier app  -> not adopted (accuracy interval included 0)
                     look 2  models/unsw_nb15_blend_v2 against the earlier app  -> adopted
                     look 3  models/unsw_nb15_blend_v3 against blend_v2         -> adopted (the app's classifier)
                   Every change was chosen on the training file; the rule was: macro-F1 and accuracy both higher, both 95%
                   intervals above 0. Choosing with a test file makes its score optimistic (Cawley and Talbot, JMLR 11, 2010).
                   How much? Bootstrap estimate of the optimism of the whole sequence (Efron and Tibshirani 1993; Harrell et al.
                   1996): on each of 2,000 resamples of the test file the three looks are run again with the same rule, and
                   the score of the model chosen on the resample is compared with that model's score on the whole file.
                   The rule's intervals are approximated by the difference minus 1.96 standard errors (standard errors from
                   the same resamples). Also shown: the worst case, keeping whichever of the four models scores highest.
                   Not covered: that the plan of a later change could follow what an earlier look showed (look 2 followed
                   the many normal flows called attacks in look 1). The report says so.

Usage: python scripts/evaluate_independent_validation_v1.py   -> results/independent_validation_v1/summary.json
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
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402

OUT = ROOT / "results/independent_validation_v1"
MODELS = {  # in the order of the looks; each with the summary that recorded its test score when it was chosen
    "earlier_app": ("models/unsw_nb15_multiclass_calibrated_v1", "calibrated_random_forest.joblib",
                    ("unsw_classifier_selection_v3", "app_until_now")),
    "look_1": ("models/unsw_nb15_blend_v1", "classifier.joblib", ("unsw_classifier_selection_v3", "new")),
    "look_2": ("models/unsw_nb15_blend_v2", "classifier.joblib", ("unsw_normal_share_v1", "new")),
    "look_3_app": ("models/unsw_nb15_blend_v3", "classifier.joblib", ("category_balance_v1", "with_factors")),
}
LOOKS = (("look_1", "incumbent"), ("look_2", "incumbent"), ("look_3_app", "incumbent"))
RESAMPLES, SEED = 2000, 20261222


def scores(y: np.ndarray, pred: np.ndarray, confidence: np.ndarray, tau: float, classes: list[str]) -> dict:
    k, normal = len(classes), classes.index("Normal")
    present = np.isin(np.arange(k), np.unique(y))
    f1 = precision_recall_fscore_support(y, pred, labels=range(k), zero_division=0)[2]
    kept = confidence >= tau
    return {"flows": int(len(y)), "macro_f1": float(f1[present].mean()), "accuracy": float((pred == y).mean()),
            "attacks_found": float((pred[y != normal] != normal).mean()) if (y != normal).any() else None,
            "normal_kept": float((pred[y == normal] == normal).mean()) if (y == normal).any() else None,
            "decided": float(kept.mean()), "accuracy_of_decided": float((pred == y)[kept].mean()) if kept.any() else None,
            "f1_per_class": {c: round(float(f), 4) for c, f, p in zip(classes, f1, present) if p},
            "flows_per_class": {c: int((y == i).sum()) for i, c in enumerate(classes) if present[i]}}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    train, test = pd.read_csv(v3.TRAIN, low_memory=False), pd.read_csv(v3.TEST, low_memory=False)
    fields = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    truth = test["attack_cat"].astype(str).str.strip()
    classes = sorted(truth.unique())
    k, y = len(classes), truth.map({c: i for i, c in enumerate(classes)}).to_numpy()

    predicted, confidence, thresholds = {}, {}, {}
    for name, (folder, artifact, (source, key)) in MODELS.items():
        information = json.loads((ROOT / folder / "metadata.json").read_text(encoding="utf-8"))
        model = joblib.load(ROOT / folder / artifact)
        p = np.asarray(model.predict_proba(test[information["feature_columns"]]))[:, [information["classes"].index(c) for c in classes]]
        predicted[name], confidence[name], thresholds[name] = p.argmax(axis=1), p.max(axis=1), float(information["abstention_threshold"])
        recorded = json.loads((ROOT / "results" / source / "summary.json").read_text(encoding="utf-8"))["official_test"][key]
        for measure in ("macro_f1", "accuracy"):
            now = v3.macro_f1_fast(y, predicted[name], k) if measure == "macro_f1" else float((predicted[name] == y).mean())
            if abs(now - recorded[measure]) > 1e-9:
                raise SystemExit(f"{name}: {measure} {now} differs from the recorded {recorded[measure]}")
        print(name, "loaded and checked", round(time.perf_counter() - started), "s", flush=True)

    # 1 Repeated flows ------------------------------------------------------------------------------------------------
    v_train, v_test = (pd.util.hash_pandas_object(f[fields], index=False) for f in (train, test))
    seen = v_test.isin(set(v_train)).to_numpy()
    conflict = (v_test.map(truth.groupby(v_test).nunique()) > 1).to_numpy()
    first_copy = ~pd.DataFrame({"v": v_test, "y": truth}).duplicated().to_numpy()
    app = "look_3_app"
    subsets = {"all": np.ones(len(y), bool), "values_seen_in_training": seen, "values_not_in_training": ~seen,
               "one_copy_of_each_test_flow": first_copy, "no_conflicting_twin_in_test": ~conflict,
               "not_in_training_and_no_conflicting_twin": ~seen & ~conflict}
    repeated = {name: scores(y[m], predicted[app][m], confidence[app][m], thresholds[app], classes) for name, m in subsets.items()}
    repeated["share_of_test_flows"] = {name: float(m.mean()) for name, m in subsets.items()}
    repeated["earlier_app_for_comparison"] = {name: scores(y[m], predicted["earlier_app"][m], confidence["earlier_app"][m],
                                                           thresholds["earlier_app"], classes)
                                              for name, m in subsets.items() if name in ("all", "values_not_in_training")}

    # 2 Reuse of the test file -----------------------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    names = list(MODELS)
    full = {n: (v3.macro_f1_fast(y, predicted[n], k), float((predicted[n] == y).mean())) for n in names}
    on_resample = np.zeros((RESAMPLES, len(names), 2))
    for b in range(RESAMPLES):
        i = rng.integers(0, len(y), len(y))
        for j, n in enumerate(names):
            on_resample[b, j] = (v3.macro_f1_fast(y[i], predicted[n][i], k), float((predicted[n][i] == y[i]).mean()))
    index = {n: j for j, n in enumerate(names)}
    pairs = {("look_1", "earlier_app"), ("look_2", "earlier_app"), ("look_2", "look_1"), ("look_3_app", "look_2"),
             ("look_3_app", "look_1"), ("look_3_app", "earlier_app")}
    standard_error = {pair: (on_resample[:, index[pair[0]]] - on_resample[:, index[pair[1]]]).std(axis=0, ddof=1) for pair in pairs}

    def passes(b: int, new: str, old: str) -> bool:
        gap = on_resample[b, index[new]] - on_resample[b, index[old]]
        return bool(np.all(gap - 1.96 * standard_error[(new, old)] > 0))

    chosen, worst_case = [], []
    for b in range(RESAMPLES):
        incumbent = "earlier_app"
        for candidate, _ in LOOKS:
            if passes(b, candidate, incumbent):
                incumbent = candidate
        chosen.append(incumbent)
        worst_case.append(names[int(np.argmax(on_resample[b, :, 0] + on_resample[b, :, 1]))])
    chosen_rows = np.array([index[n] for n in chosen])
    worst_rows = np.array([index[n] for n in worst_case])
    whole = np.array([full[n] for n in names])
    optimism = on_resample[np.arange(RESAMPLES), chosen_rows] - whole[chosen_rows]
    optimism_worst = on_resample[np.arange(RESAMPLES), worst_rows] - whole[worst_rows]
    reported = np.array(full[app])
    reuse = {
        "scores_on_the_whole_test_file": {n: {"macro_f1": full[n][0], "accuracy": full[n][1]} for n in names},
        "sequence_on_the_whole_file": "look 1 not adopted, look 2 adopted, look 3 adopted -> look_3_app",
        "resamples": RESAMPLES,
        "how_often_each_model_ends_the_sequence": {n: chosen.count(n) / RESAMPLES for n in names},
        "optimism_of_the_sequence": {"macro_f1": float(optimism[:, 0].mean()), "accuracy": float(optimism[:, 1].mean())},
        "reported_minus_optimism": {"macro_f1": float(reported[0] - optimism[:, 0].mean()), "accuracy": float(reported[1] - optimism[:, 1].mean())},
        "worst_case_best_of_four": {"how_often_each_model_wins": {n: worst_case.count(n) / RESAMPLES for n in names},
                                    "optimism": {"macro_f1": float(optimism_worst[:, 0].mean()), "accuracy": float(optimism_worst[:, 1].mean())}},
        "standard_error_of_differences": {f"{a} - {b}": se.tolist() for (a, b), se in standard_error.items()},
        "untouched_estimate": "look_1 was chosen on the training file alone and scored once: macro-F1 0.528, accuracy 0.746",
    }
    summary = {"experiment": "independent_validation_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "classes": classes, "repeated_flows": repeated, "reuse_of_the_test_file": reuse,
               "seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shown = ("flows", "macro_f1", "accuracy", "attacks_found", "normal_kept", "decided", "accuracy_of_decided")
    print(json.dumps({n: {m: (round(v[m], 4) if isinstance(v[m], float) else v[m]) for m in shown} for n, v in repeated.items() if n in subsets}, indent=1))
    print(json.dumps({k2: v for k2, v in reuse.items() if k2 not in ("standard_error_of_differences",)}, indent=1))


if __name__ == "__main__":
    main()
