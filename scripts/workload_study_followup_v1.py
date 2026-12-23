"""Workload study: follow-up to the single evaluation (written 22 Dec 2026, after results/human_study_v1/workload_v1/summary.json).

Why: the evaluation measured "following TriageMind" by comparing the reviewer's category with TriageMind's. The form's
answer for normal traffic is "not an attack" and TriageMind's is "Normal", so agreement on normal traffic never counted and
followed_when_wrong / followed_when_right in summary.json are wrong. The other measures there do not use this comparison.
summary.json and per_answer.csv are not changed; this script only reads per_answer.csv.

Adds   1 following TriageMind on the main choice, attack or normal: TriageMind suggests "normal" when its category is
         Normal and "attack" otherwise; it is wrong when this differs from the dataset label. An answer "cannot tell"
         follows neither.
       2 the same measures per reviewer and per part, because the two conditions were done by different people and in
         a different order.
       3 the decision right or wrong per alert in both conditions (each alert was triaged once alone and once with
         TriageMind) and an exact McNemar test. This test was not in the plan and is descriptive.

Usage: python scripts/workload_study_followup_v1.py   -> results/human_study_v1/workload_v1/followup.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/human_study_v1/workload_v1"
OUT = FOLDER / "followup.json"


def main() -> dict:
    answers = pd.read_csv(FOLDER / "per_answer.csv")
    assert len(answers) == 80 and answers.groupby("case_id").size().eq(2).all()
    tm_says = answers["tm_category"].map(lambda c: "normal" if c == "Normal" else "attack")
    truth = answers["dataset_label"].map({0: "normal", 1: "attack"})
    answers = answers.assign(tm_says=tm_says, tm_right=tm_says == truth, follows_tm=answers["attack"] == tm_says)

    with_tm = answers[answers["condition"] == "with"]
    following = {}
    for name, part in (("when TriageMind was wrong", with_tm[~with_tm["tm_right"]]), ("when TriageMind was right", with_tm[with_tm["tm_right"]])):
        following[name] = {"answers": len(part), "followed": int(part["follows_tm"].sum()),
                           "went_against": int(((part["attack"] != part["tm_says"]) & (part["attack"] != "cannot tell")).sum()),
                           "cannot_tell": int((part["attack"] == "cannot tell").sum())}

    def measures(part: pd.DataFrame) -> dict:
        attacks = part[part["dataset_label"] == 1]
        return {"answers": len(part), "median_seconds": float(part["seconds"].median()), "decision_right": int(part["decision_right"].sum()),
                "cannot_tell": int((part["attack"] == "cannot tell").sum()), "attacks_closed": [int((attacks["action"] == "close").sum()), len(attacks)]}

    per_reviewer = {f"reviewer {s}, part {p} ({c})": measures(q) for (s, p, c), q in answers.groupby(["slot", "part", "condition"])}

    pairs = answers.pivot_table(index="case_id", columns="condition", values="decision_right", aggfunc="first").astype(bool)
    only_with, only_alone = int((pairs["with"] & ~pairs["alone"]).sum()), int((pairs["alone"] & ~pairs["with"]).sum())
    mcnemar = binomtest(only_with, only_with + only_alone, 0.5).pvalue if only_with + only_alone else None

    summary = {"experiment": "workload_v1 follow-up", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "triagemind_attack_or_normal_right": [int(answers.drop_duplicates("case_id")["tm_right"].sum()), int(answers["case_id"].nunique())],
               "following_triagemind_on_attack_or_normal": following,
               "per_reviewer_and_part": per_reviewer,
               "decision_by_alert": {"right_in_both": int((pairs["with"] & pairs["alone"]).sum()), "right_only_with": only_with,
                                     "right_only_alone": only_alone, "wrong_in_both": int((~pairs["with"] & ~pairs["alone"]).sum()),
                                     "exact_mcnemar_p_two_sided_not_planned": mcnemar}}
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
    return summary


if __name__ == "__main__":
    main()
