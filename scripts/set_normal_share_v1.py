"""How much normal traffic should the classifier expect? Follow-up to select_unsw_classifier_v3.py (20 Dec 2026).

Why: in the training file only 32% of the flows are normal, so a model trained on it expects attacks too often. The first look
at the test file showed the cost: 29% of normal flows were called attacks, and accuracy did not rise.

What was known before this plan: the first test look, and a curve of the test scores for shares from 32% to 87%.
The share is therefore NOT chosen from the test file. This is the SECOND look of this classifier at the test file.

Plan
  Choice     held-out training flows only. Fold 2 of 5 was never used to fit the app's current model or its calibration, and
             the new model's probabilities there are held out as well. In steps of 1%, take the largest share of normal
             traffic with which the new model still finds at least as many attacks in that fold as the current app does.
  Threshold  for sending a flow to an analyst: the app's rule (lowest error, at least 80% decided), on all held-out folds.
  Test       the new model with that share against the app's current one, with the same measures as before.
  Adoption   the rule of select_unsw_classifier_v3.py: macro-F1 and accuracy both higher, both 95% intervals above 0.
  Curve      test scores for other shares, as information. A network with more normal traffic gains more accuracy and misses
             more attacks.

Usage: python scripts/set_normal_share_v1.py    -> results/unsw_normal_share_v1/summary.json, models/unsw_nb15_blend_v2/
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
from src.triage.flow_classifier import share_factors  # noqa: E402

FIRST, OUT, MODEL = ROOT / "models/unsw_nb15_blend_v1", ROOT / "results/unsw_normal_share_v1", ROOT / "models/unsw_nb15_blend_v2"
CLEAN_FOLD = 1  # fold 0 calibrated the app's model, folds 2 to 4 trained it (scripts/build_calibrated_flow_model_v1.py)
STEPS = np.round(np.arange(0.32, 0.91, 0.01), 2)


def with_share(p: np.ndarray, trained: np.ndarray, normal: int, share: float) -> np.ndarray:
    q = p * share_factors(trained, normal, share)
    return q / q.sum(axis=1, keepdims=True)


def main() -> None:
    if OUT.exists() or MODEL.exists():
        raise SystemExit("Already run.")
    train, test = pd.read_csv(v3.TRAIN, low_memory=False), pd.read_csv(v3.TEST, low_memory=False)
    model = joblib.load(FIRST / "classifier.joblib")
    classes, fields = list(model.classes_), list(model.feature_names_in_)
    k, normal = len(classes), classes.index("Normal")
    number = {c: i for i, c in enumerate(classes)}
    y, truth = (f["attack_cat"].astype(str).str.strip().map(number).to_numpy() for f in (train, test))
    trained = np.bincount(y, minlength=k) / len(y)
    old = joblib.load(v3.APP / "calibrated_random_forest.joblib")
    reorder = [list(map(str, old.classes_)).index(c) for c in classes]

    groups, _ = v3.make_exact_groups(train[fields])
    folds = [rest for _, rest in StratifiedGroupKFold(v3.FOLDS, shuffle=True, random_state=v3.SEED).split(train[fields], y, groups=groups)]
    held_out = np.load(v3.OUT / "training_held_out_scores.npz")["probabilities"].astype(float)
    held_out /= held_out.sum(axis=1, keepdims=True)
    clean = folds[CLEAN_FOLD]
    attack = y[clean] != normal
    found = lambda p: float((p.argmax(axis=1)[attack] != normal).mean())  # noqa: E731
    target = found(old.predict_proba(train[fields].iloc[clean])[:, reorder])
    steps = {float(s): found(with_share(held_out[clean], trained, normal, s)) for s in STEPS}
    share = max(s for s, value in steps.items() if value >= target)
    adjusted = with_share(held_out, trained, normal, share)
    operating = v3.threshold_for(adjusted.max(axis=1), adjusted.argmax(axis=1) == y)
    print(f"attacks found by the app in the clean fold {target:.4f}; chosen share {share} finds {steps[share]:.4f}; threshold {operating}", flush=True)

    model.factors = share_factors(trained, normal, share)
    raw = np.asarray(model.predict_proba(test[fields]))
    before = old.predict_proba(test[fields])[:, reorder]
    new, was = raw.argmax(axis=1), before.argmax(axis=1)
    gap = v3.compare(truth, new, was, k)
    sure = raw.max(axis=1) >= operating["threshold"]
    first = with_share(raw, trained * model.factors / (trained * model.factors).sum(), normal, float(trained[normal]))  # share undone
    curve = []
    for s in (float(trained[normal]), share, 0.5, 0.6, 0.7, 0.8, 0.87):
        m = v3.measures(truth, with_share(first, trained, normal, s), normal)
        curve.append({"normal_share": round(s, 4), **{n: m[n] for n in ("accuracy", "macro_f1", "attacks_found", "normal_kept", "attack_or_normal_accuracy")}})
    per_class = {n: precision_recall_fscore_support(truth, p, labels=range(k), zero_division=0) for n, p in (("new", new), ("app_until_now", was))}
    adopt = all(gap[m]["ci95"][0] > 0 for m in ("macro_f1", "accuracy"))
    summary = {
        "experiment": "unsw_normal_share_v1", "plan": __doc__, "classes": classes, "looks_at_the_test_file": 2,
        "choice_on_held_out_training_flows": {"attacks_found_by_the_app": target, "share": share, "attacks_found_with_it": steps[share],
                                              "attacks_found_by_share": steps, "all_folds": v3.measures(y, adjusted, normal), "operating_point": operating},
        "official_test": {"new": v3.measures(truth, raw, normal), "app_until_now": v3.measures(truth, before, normal), "difference": gap,
                          "adopted_by_the_rule": adopt, "at_threshold": {"coverage": float(sure.mean()), "accuracy": float((new == truth)[sure].mean())},
                          "normal_flows_called_attacks": {"new": int(((new != normal) & (truth == normal)).sum()), "app_until_now": int(((was != normal) & (truth == normal)).sum())},
                          "per_class": {n: {c: {"precision": float(v[0][i]), "recall": float(v[1][i]), "f1": float(v[2][i]), "flows": int(v[3][i])}
                                            for i, c in enumerate(classes)} for n, v in per_class.items()},
                          "confusion_rows_truth": np.bincount(truth * k + new, minlength=k * k).reshape(k, k).tolist()},
        "test_scores_for_other_shares": curve}
    MODEL.mkdir(parents=True)
    joblib.dump(model, MODEL / "classifier.joblib", compress=3)
    metadata = {**json.loads((FIRST / "metadata.json").read_text(encoding="utf-8")), "artifact_sha256": v3.sha256(MODEL / "classifier.joblib"),
                "abstention_threshold": operating["threshold"], "expected_share_of_normal_traffic": share,
                "built_by": "scripts/select_unsw_classifier_v3.py, then scripts/set_normal_share_v1.py", "results": "results/unsw_normal_share_v1/summary.json"}
    (MODEL / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({n: summary["official_test"][n] for n in ("new", "app_until_now", "difference", "adopted_by_the_rule", "at_threshold", "normal_flows_called_attacks")}, indent=1))
    print(pd.DataFrame(curve).round(4).to_string())


if __name__ == "__main__":
    main()
