"""Third reviewer of the second timed study (plan fixed 27 Dec 2026, before this person's answers were compared with the dataset).

Why: the planned evaluation (scripts/workload_study_v2.py) used reviewers 1 and 2 and ran once on 26 Dec. It stays the planned
result. Reviewer 3 returned the form on 27 Dec. The design takes reviewers 3 and 4 only as a pair, and there is no reviewer 4,
so the three people are reported here as an addition, not as a new planned test.
Known when this was written: the form is complete, the order of the parts is right, no time is under 8 s or over 240 s, which
answer values occur, and how often the four answers equal those of reviewers 1 and 2. Nothing was compared with the dataset.
What is reported
  1 Reviewer 3 alone: the measures of the plan with and without TriageMind.
  2 The same paired test with another person: reviewer 3 followed the plan of reviewer 1, so reviewers 3 and 2 form a pair like
    reviewers 1 and 2 (exact McNemar per alert). The two tests share reviewer 2, so they are not independent.
  3 All three people: for each person, the share right with TriageMind minus the share right without it. Reviewers 1 and 3 had
    block B with TriageMind and reviewer 2 had block A, so a difference in how hard the blocks are has the opposite sign in the
    two orders. The estimate is therefore the mean of (mean of reviewers 1 and 3) and (reviewer 2). 95% interval: 10,000
    resamples of the alerts inside each block and class, all answers to an alert kept together (seed 20261227). The interval
    covers other alerts, not other people: three people are too few for that.
    Measures: attack or normal right (main one), close or escalate right, attacks closed, and the time (ratio of geometric means).
  4 The same without unusual times (under 5 s or over 200 s, the rule of scripts/workload_study_v2_times.py).
  5 Agreement of reviewers 1 and 3, who saw every alert under the same condition (attack, normal or cannot tell; Cohen's kappa).
  6 Following TriageMind when it was right and when it was wrong, three people.
How it is read: "TriageMind helped" is written for the three people only if the interval of the main measure is above 0;
otherwise the text says that the third person does not confirm it. Runs once.

Usage: python scripts/workload_study_v2_third.py -> results/human_study_v1/workload_v2_third/summary.json, per_answer.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "results/human_study_v1/workload_v2_third"
SHORT, LONG, SEED, RESAMPLES = 5.0, 200.0, 20261227, 10_000
ORDERS = ((1, 3), (2,))  # reviewers who had block B with TriageMind, and those who had block A with it
MEASURES = ("decision_right", "action_right", "attack_closed", "log_seconds")


def score(answers: pd.DataFrame) -> pd.DataFrame:
    """The measures of the plan for each answer (the same definitions as scripts/workload_study_v2.py)."""
    a = answers.copy()
    a["seconds"] = a["seconds"].astype(float)
    attack = a["dataset_label"] == 1
    a["decision_right"] = np.where(attack, a["attack"] == "attack", a["attack"] == "normal").astype(float)
    a["action_right"] = np.where(attack, a["action"] == "escalate", a["action"] == "close").astype(float)
    a["attack_closed"] = np.where(attack, (a["action"] == "close").astype(float), np.nan)
    a["category_right"] = (a["category"] == a["dataset_attack_cat"]).astype(float)
    a["log_seconds"] = np.log(a["seconds"])
    a["tm_says"] = np.where(a["tm_category"] == "Normal", "normal", "attack")
    a["tm_right"] = a["tm_says"] == np.where(attack, "attack", "normal")
    return a


def effect(a: pd.DataFrame, measure: str) -> float:
    """With minus without TriageMind, each person against themself, the two orders counted equally."""
    means = a.groupby(["slot", "condition"])[measure].mean().unstack()
    each = means["with"] - means["alone"]
    return float(np.mean([each.loc[list(order)].mean() for order in ORDERS]))


def interval(a: pd.DataFrame, measure: str, resamples: int = RESAMPLES) -> dict:
    """Resample alerts inside each block and class. Works on sums per alert, so it is fast."""
    rng, table = np.random.default_rng(SEED), a.dropna(subset=[measure])
    slots = sorted(table["slot"].unique())
    alerts = table.drop_duplicates("case_id").set_index("case_id")[["block", "dataset_label"]]
    position = {c: i for i, c in enumerate(alerts.index)}
    total, count = np.zeros((2, len(slots), 2, len(alerts)))
    for case, slot, condition, value in table[["case_id", "slot", "condition", measure]].itertuples(index=False):
        where = slots.index(slot), int(condition == "with"), position[case]
        total[where] += value
        count[where] += 1
    groups = [np.flatnonzero((alerts["block"] == b) & (alerts["dataset_label"] == y)) for b, y in alerts.drop_duplicates().itertuples(index=False)]
    draws = np.empty(resamples)
    for i in range(resamples):
        weight = np.zeros(len(alerts))
        for g in groups:
            weight += np.bincount(rng.choice(g, len(g)), minlength=len(alerts))
        with np.errstate(invalid="ignore", divide="ignore"):
            means = (total @ weight) / (count @ weight)
        each = means[:, 1] - means[:, 0]
        draws[i] = np.mean([np.mean([each[slots.index(s)] for s in order]) for order in ORDERS])
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"estimate": effect(table, measure), "low": float(low), "high": float(high)}


def summarise(a: pd.DataFrame) -> dict:
    result = {m: interval(a, m) for m in MEASURES}
    result["time_ratio_with_over_without"] = {k: float(np.exp(v)) for k, v in result.pop("log_seconds").items()}
    return result


def mcnemar(a: pd.DataFrame, pair: tuple[int, int]) -> dict:
    right = a[a["slot"].isin(pair)].pivot(index="case_id", columns="condition", values="decision_right").dropna().astype(bool)
    only_with, only_alone = int((right["with"] & ~right["alone"]).sum()), int((right["alone"] & ~right["with"]).sum())
    changed = only_with + only_alone
    return {"alerts": len(right), "right_with": int(right["with"].sum()), "right_alone": int(right["alone"].sum()), "right_only_with": only_with,
            "right_only_alone": only_alone, "exact_p_two_sided": float(binomtest(only_with, changed, 0.5).pvalue) if changed else None}


def measures(part: pd.DataFrame) -> dict:
    attacks = part[part["dataset_label"] == 1]
    return {"answers": len(part), "median_seconds": float(part["seconds"].median()), "total_minutes": float(part["seconds"].sum() / 60),
            "decision_right": int(part["decision_right"].sum()), "cannot_tell": int((part["attack"] == "cannot tell").sum()),
            "action_right": int(part["action_right"].sum()), "attacks_closed": [int((attacks["action"] == "close").sum()), len(attacks)],
            "category_right_on_attacks": [int(attacks["category_right"].sum()), len(attacks)]}


def evaluate(a: pd.DataFrame) -> dict:
    kept = a[(a["seconds"] >= SHORT) & (a["seconds"] <= LONG)]
    same = a[a["slot"].isin((1, 3))].pivot(index="case_id", columns="slot", values="attack")
    condition = a[a["slot"] == 1].set_index("case_id")["condition"].reindex(same.index)
    shown = a[a["condition"] == "with"]
    follow = {}
    for right, part in shown.groupby("tm_right"):
        said = part["attack"]
        follow["triagemind_right" if right else "triagemind_wrong"] = {
            "answers": len(part), "followed": int((said == part["tm_says"]).sum()), "cannot_tell": int((said == "cannot tell").sum()),
            "went_against": int(((said != part["tm_says"]) & (said != "cannot tell")).sum())}
    return {"by_condition": {c: measures(p) for c, p in a.groupby("condition")},
            "by_reviewer": {f"reviewer {s}": {c: measures(q) for c, q in p.groupby("condition")} for s, p in a.groupby("slot")},
            "paired_test_reviewers_1_and_2_planned": mcnemar(a, (1, 2)), "paired_test_reviewers_3_and_2": mcnemar(a, (3, 2)),
            "three_people": summarise(a), "unusual_times": int(len(a) - len(kept)), "three_people_without_unusual_times": summarise(kept),
            "agreement_1_and_3": {c: {"alerts": len(p), "same": int((p[1] == p[3]).sum()), "kappa": float(cohen_kappa_score(p[1], p[3]))}
                                  for c, p in [*same.groupby(condition), ("both", same)]},
            "following_triagemind": follow}


def load() -> tuple[pd.DataFrame, dict]:
    import workload_study_v2 as study

    frames, hashes = [], {}
    for slot in (1, 2, 3):
        rows = study.read_csv(study.returned(slot))
        if found := study.problems(rows, slot):
            raise SystemExit(f"reviewer {slot}: {found[:5]}")
        frames.append(pd.DataFrame(rows).assign(slot=slot))
        hashes[study.returned(slot).name] = study.sha256(study.returned(slot))
    if len({f["reviewer_id"].iloc[0].strip().lower() for f in frames}) != 3:
        raise SystemExit("Two files have the same reviewer ID")
    return score(pd.concat(frames, ignore_index=True).join(study.key(), on="case_id")), hashes


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    table, returned_sha256 = load()
    summary = {"experiment": "workload_v2_third", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               **evaluate(table), "returned_sha256": returned_sha256}
    OUT.mkdir(parents=True)
    table.drop(columns=["reviewer_id"]).to_csv(OUT / "per_answer.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
