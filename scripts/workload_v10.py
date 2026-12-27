"""How much an analyst has to look at with pipeline v10 (27 Dec 2026).

Both parts were tested on their own: the rule for recommending a technique (results/feedback_ranking_v2) and the grouped review
(results/alert_groups_v2). Here they work together on the official test file. Nothing is chosen.
  one by one   the share of flows sent to an analyst: with pipeline v9 and with v10
  in groups    the share of flows that the analyst has to open if alerts that look the same are checked together (nothing is closed unseen)
The analyst's answers are the labels of the dataset, so the groups' figures hold for right answers. No person has worked with the groups yet: this is
a count of alerts, not of minutes.

Usage: python -I scripts/workload_v10.py   -> results/workload_v10/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_alert_groups_v1 import group_numbers, members, queue, review, shown  # noqa: E402

OUT, EFFECT, REVIEW = ROOT / "results/workload_v10", ROOT / "results/feedback_ranking_v2/effect_per_flow.csv.gz", "Human Analyst Review Required"


def main() -> None:
    flows, predicted, chance = queue("test")
    decided = pd.read_csv(EFFECT, keep_default_na=False).set_index("official_test_id")
    attack, total = (flows["attack_cat"].astype(str).str.strip() != "Normal").to_numpy(), len(decided)
    if len(flows) != (decided.decision == REVIEW).sum():
        raise SystemExit("The queue of v9 differs")
    still = (decided.new_decision.loc[flows["id"]] == REVIEW).to_numpy()
    more = int(((decided.new_decision == REVIEW) & (decided.decision != REVIEW)).sum())  # recommended by v9, reviewed by v10: not in the v9 queue
    if more:
        test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False)
        extra = test[test["id"].isin(decided.index[(decided.new_decision == REVIEW) & (decided.decision != REVIEW)])]
        from src.model_file import load_beside
        model = load_beside(ROOT / "models/unsw_nb15_blend_v3/classifier.joblib")
        names = [c for c in test.columns if c not in ("id", "attack_cat", "label")]
        p = np.asarray(model.predict_proba(extra[names]), float)
        flows = pd.concat([flows[still], extra[flows.columns]], ignore_index=True)
        predicted = np.concatenate([np.asarray(predicted)[still], decided.predicted.loc[extra["id"]].to_numpy()])
        chance = np.concatenate([np.asarray(chance)[still], 1 - p[:, [str(c) for c in model.classes_].index("Normal")]])
        attack = (flows["attack_cat"].astype(str).str.strip() != "Normal").to_numpy()
    groups = members(group_numbers(flows, predicted))
    in_groups = shown(review(groups, chance, attack, attack, close_unopened=False))
    before = json.loads((ROOT / "results/alert_groups_v2/summary.json").read_text(encoding="utf-8"))["grouped_queue"]
    result = {"experiment": "workload_v10", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "flows": total,
              "one_by_one": {"v9": {"alerts": before["alerts"], "share": before["alerts"] / total}, "v10": {"alerts": len(flows), "share": len(flows) / total}},
              "in_groups": {"v9": {"opened": before["opened"], "share": before["opened"] / total}, "v10": {"opened": in_groups["opened"], "share": in_groups["opened"] / total}},
              "v10_queue": in_groups}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
