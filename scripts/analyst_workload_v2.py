"""Where the alerts of the official test file go with the present decision rule, and what the two thresholds cost (29 Dec 2026).

results/analyst_workload_v1 describes the decisions before the ratings were used for the techniques. This script gives the same table for the present
rule. It reads saved answers only: category, confidence and C(x) from results/analyst_workload_v1, the ranking from results/feedback_ranking_v2.
Check       with the present thresholds, the decision of every flow equals the saved one
Thresholds  tau from its present value upwards (below it, no ranking was saved), and tau_map in both directions
This is a count on data that was used before. Nothing is chosen with it.

Usage: python -I scripts/analyst_workload_v2.py   -> results/analyst_workload_v2/summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/analyst_workload_v2"


def decide(d: pd.DataFrame, tau: float, tau_map: float) -> np.ndarray:
    """review_category, review_technique, closed or recommendation for each flow."""
    by_search = d.category_rated & (d["first"] == d.search_first) & (d.mapping >= tau_map)
    return np.select([d.classifier_confidence < tau, d.predicted == "Normal", (d.reason == "ratings") | by_search],
                     ["review_category", "closed", "recommendation"], "review_technique")


def outcome(d: pd.DataFrame, result: np.ndarray) -> dict:
    attack, right = d.attack_cat != "Normal", d.attack_cat == d.predicted
    table = {}
    for name in ("review_category", "review_technique", "closed", "recommendation"):
        here = result == name
        table[name] = {"flows": int(here.sum()), "share": float(here.mean()), "attacks": int(attack[here].sum()),
                       "attack_share": float(attack[here].mean()), "right_category": float(right[here].mean())}
    review = np.isin(result, ["review_category", "review_technique"])
    return {**table, "review_share": float(review.mean()), "false_dismissal_rate": float((attack & (result == "closed")).sum() / attack.sum()),
            "attacks_recommended": float((result == "recommendation")[attack].mean()), "attacks_reviewed": float(review[attack].mean()),
            "normal_reviewed": float(review[~attack].mean())}


def main() -> None:
    first = pd.read_csv(ROOT / "results/analyst_workload_v1/per_flow.csv.gz", keep_default_na=False)
    saved = pd.read_csv(ROOT / "results/feedback_ranking_v2/effect_per_flow.csv.gz", keep_default_na=False)
    d = saved.merge(first[["official_test_id", "classifier_confidence", "mapping_confidence", "top5"]], on="official_test_id", validate="one_to_one")
    config = json.loads((ROOT / "configs/technique_feedback_v1.json").read_text(encoding="utf-8"))
    decision = json.loads((ROOT / "results/analyst_workload_v1/summary.json").read_text(encoding="utf-8"))
    d["mapping"] = pd.to_numeric(d.mapping_confidence, errors="coerce").fillna(0.0)
    d["search_first"], d["category_rated"] = d.top5.str.split("|").str[0], d.predicted.isin(list(config["techniques"]))
    tau, tau_map = decision["tau"], decision["tau_map"]
    now = decide(d, tau, tau_map)
    names = {"review_category": "Human Analyst Review Required", "review_technique": "Human Analyst Review Required",
             "closed": "No attack indicated", "recommendation": "Recommendation"}
    different = int((pd.Series(now).map(names) != d.new_decision).sum())
    if different:
        raise SystemExit(f"{different} decisions differ from the saved ones")
    technique = d[now == "review_technique"]
    result = {"experiment": "analyst_workload_v2", "plan": __doc__, "flows": len(d), "tau": tau, "tau_map": tau_map, "same_decisions_as_saved": True,
              "present": outcome(d, now), "review_technique_by_category": technique.predicted.value_counts().to_dict(),
              "generic_flows_reviewed": float(np.isin(now, ["review_category", "review_technique"])[d.attack_cat == "Generic"].mean()),
              "tau_changed": {str(t): outcome(d, decide(d, t, tau_map)) for t in (tau, 0.6, 0.7, 0.8, 0.9)},
              "tau_map_changed": {str(t): outcome(d, decide(d, tau, t)) for t in (0.2, 0.3, tau_map, 0.5, 0.7)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
