"""Can the severity score catch more of the serious alerts? (20 Dec 2026, after the independent test)

Why: in the test on 150 new alerts the app's settings (v3) rated 10 of 23 High or Critical alerts too low.

Design, written before any result of this script was seen
  Labels      people's severity labels, used as given. No label is changed. Only the formula's weights and cut-offs are searched.
  Formula     R(x) with the same five parts as v3. Classes Low / Medium / High+ (High and Critical merged).
  Choice      on the 300 older alerts only: stratified 5-fold, 10 repeats, the folds of evaluate_severity_final_labels_cv_v1.
              Candidates differ in what the search rewards: macro-F1 + b * High+ recall, with b = 0, 0.25, 0.5, 1, 2, 4.
  Rule        take the candidate with the highest cross-validated High+ recall among those whose cross-validated
              macro-F1 is at most 0.03 below b = 0. Ties: the higher macro-F1.
  Check       the chosen candidate, fitted on all 300, is scored once on the 150 alerts. This is a SECOND look at them:
              the weakness it repairs was found there, so it is weaker evidence than the first test of v3.
  Reading     adopt only if, on the 150, it catches more serious alerts than v3 and its macro-F1 is not lower.

Usage: python scripts/evaluate_severity_recall_v1.py      -> results/severity_recall_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import severity_fresh150_v1 as fresh  # noqa: E402

OUT = ROOT / "results/severity_recall_v1"
BONUS, TOLERANCE = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), 0.03
CLASSES = cv.SCHEMES["three_class"]


class Search(cv.JointSearch):
    def fit_all(self, y: np.ndarray, train: np.ndarray) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        """Best weights and cut-offs on the training cases for every bonus."""
        one_hot = (y[train][:, None] == np.arange(3)).astype(np.float32)
        totals = one_hot.sum(axis=0).astype(float)
        above = (self.reached[:, :, train] @ one_hot).astype(float)
        medium, high = above[:, self.cuts[:, 0]], above[:, self.cuts[:, 1]]
        groups = (totals - medium, medium - high, high)
        f1 = sum(2 * g[:, :, k] / (g.sum(axis=2) + totals[k]) for k, g in enumerate(groups)) / 3
        recall = high[:, :, 2] / totals[2]
        best = {}
        for b in BONUS:
            w, c = np.unravel_index(int(np.argmax(np.round(f1 + b * recall, 12))), f1.shape)
            best[b] = cv.WEIGHTS[w], cv.GRID[self.cuts[c]]
        return best


def choose(scores: dict[float, dict]) -> float:
    floor = scores[0.0]["macro_f1"]["mean"] - TOLERANCE
    allowed = [b for b in scores if scores[b]["macro_f1"]["mean"] >= floor]
    return max(allowed, key=lambda b: (scores[b]["recall_High+"]["mean"], scores[b]["macro_f1"]["mean"]))


def fresh_components(cases: list[str]) -> np.ndarray:
    from src.pipeline.flow_triage import FlowTriagePipeline, load_pipeline_config
    from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config

    config = load_pipeline_config(fresh.PIPELINE)
    pipeline = FlowTriagePipeline(config, retriever=None, mapping_estimator=None, mitigation_index={})
    scorer = FlowRiskScorer(load_bounds(ROOT / config["artifacts"]["component_bounds"]), load_flow_risk_config(fresh.RISK["v3"]))
    test, key, rows = pd.read_csv(cv.TEST, low_memory=False).set_index("id"), fresh.key(), []
    for case in cases:
        frame = pipeline.validate_row(test.loc[int(key.loc[case, "official_test_id"])].drop(["label", "attack_cat"]).to_dict())
        probabilities = dict(zip(pipeline.classes, map(float, pipeline.classifier.predict_proba(frame)[0])))
        parts = scorer.assess(frame.iloc[0].to_dict(), probabilities).components
        rows.append([parts[n] for n in cv.NAMES])
    return np.asarray(rows, float)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    table, configs = cv.load()
    data, y, folds = cv.matrices(table)["both"], cv.targets(table, "three_class"), cv.folds_of(table)
    search = Search(data, 3)
    runs = {b: [np.full(len(y), -1) for _ in range(cv.REPEATS)] for b in BONUS}
    for i, (train, test) in enumerate(folds):
        for b, (w, t) in search.fit_all(y, train).items():
            runs[b][i // cv.FOLDS][test] = cv.bands(data[test], w, t)
    scores = {b: cv.report(y, r, CLASSES) for b, r in runs.items()}
    for b, s in scores.items():
        print(f"bonus {b:<4} CV macro-F1 {s['macro_f1']['mean']:.3f} High+ recall {s['recall_High+']['mean']:.3f} precision {s['precision_High+']['mean']:.3f}", flush=True)
    chosen = choose(scores)
    w, t = search.fit_all(y, np.arange(len(y)))[chosen]

    saved = pd.read_csv(fresh.OUT / "per_case.csv")
    truth = np.minimum(saved["label"].map(cv.SEVERITY_ORDER.index).to_numpy(), 2)
    parts = fresh_components(list(saved["case_id"]))
    v3 = configs["v3"]
    now = np.minimum(cv.bands(parts, [v3["weights"][n] for n in cv.NAMES], [v3["severity_thresholds"][k] for k in ("low_medium", "medium_high")]), 2)
    if not np.array_equal(now, np.minimum(saved["pred_v3"].map(cv.SEVERITY_ORDER.index).to_numpy(), 2)):
        raise RuntimeError("v3 is not reproduced on the 150 alerts")
    new = cv.bands(parts, w, t)
    sample = np.random.default_rng(fresh.SEED).integers(0, len(truth), (fresh.BOOTSTRAPS, len(truth)))
    gap = cv.macro_f1(truth, new, sample) - cv.macro_f1(truth, now, sample)
    second = {"v3": cv.report(truth, [now], CLASSES), "candidate": cv.report(truth, [new], CLASSES),
              "macro_f1_candidate_minus_v3": {"mean": float(gap.mean()), "interval": np.percentile(gap, [2.5, 97.5]).tolist()}}
    better = second["candidate"]["recall_High+"]["mean"] > second["v3"]["recall_High+"]["mean"] and \
        second["candidate"]["macro_f1"]["mean"] >= second["v3"]["macro_f1"]["mean"]
    summary = {"experiment": "severity_recall_v1", "design": __doc__, "cross_validated_on_300": {str(b): s for b, s in scores.items()},
               "chosen_bonus": chosen, "weights": dict(zip(cv.NAMES, w.tolist())), "cut_offs": t.tolist(),
               "second_look_at_150": second, "adoption_rule_met": bool(better), "app_configuration_changed": False}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("chosen", chosen, summary["weights"], summary["cut_offs"])
    for k in ("v3", "candidate"):
        print(k, "macro-F1", round(second[k]["macro_f1"]["mean"], 3), "accuracy", round(second[k]["accuracy"]["mean"], 3), second[k]["confusion_mean_rows_truth"])
    print("gap", second["macro_f1_candidate_minus_v3"], "rule met:", better)


if __name__ == "__main__":
    main()
