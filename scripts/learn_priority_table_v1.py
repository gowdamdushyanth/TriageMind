"""A priority table learned from people instead of one fixed by hand (plan of 27 Dec 2026, guide's point 18).

Why        The app combines the severity of the flow with the importance of the target. Its table was fixed by hand, and the study with two reviewers
           (scripts/priority_validation_v1.py, 48 cases) showed that people raise the level less often than the table does. The answers were known
           when this plan was written. So the new table is judged on cases it has not learned from.
Learned    for each of the 16 pairs (severity, importance) the lower median of the reviewers' answers
Tests      left out   each case is judged by the table learned from the other 47 cases (both reviewers' answers to the case are left out)
           other person   the table learned from reviewer 1 alone, judged on reviewer 2, and the other way round
           Beside it: the present table, severity alone, and one simple rule without any learning, "the average of the two levels, rounded down"
           (this rule was noticed in the same answers, so its score is not independent).
Measure    cases with exactly the reviewer's answer. Difference from the present table with a paired bootstrap interval over cases (2,000 draws).
Adoption   the learned table replaces the present one if it agrees more often with BOTH reviewers in the left-out test and both 95% intervals lie above 0.
Limits     48 cases of an imagined company and two people. New cases from a real company would be the proper next test.

Usage: python scripts/learn_priority_table_v1.py    -> results/learned_priority_v1/summary.json, configs/priority_table_v2.json if adopted
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from src.risk.priority import IMPORTANCE, LEVELS  # noqa: E402

CASES, OUT, TABLE = ROOT / "results/human_study_v1/priority_v1/per_case.csv", ROOT / "results/learned_priority_v1", ROOT / "configs/priority_table_v2.json"
PEOPLE, SEED, DRAWS = ("reviewer_1", "reviewer_2"), 20261227, 2000


def learned(rows: pd.DataFrame, people: tuple[str, ...] = PEOPLE) -> dict[tuple[str, str], str]:
    table = {}
    for pair, group in rows.groupby(["flow_severity", "importance"]):
        answers = sorted(LEVELS.index(a) for p in people for a in group[p])
        table[pair] = LEVELS[answers[(len(answers) - 1) // 2]]
    return table


def use(table: dict, rows: pd.DataFrame) -> list[str]:
    return [table[r.flow_severity, r.importance] for r in rows.itertuples()]


def average_down(rows: pd.DataFrame) -> list[str]:
    return [LEVELS[(LEVELS.index(r.flow_severity) + IMPORTANCE.index(r.importance)) // 2] for r in rows.itertuples()]


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    cases = pd.read_csv(CASES)
    answers = {"present table": list(cases["table"]), "severity alone": list(cases.flow_severity), "average rounded down": average_down(cases),
               "learned, left out": [use(learned(cases.drop(index=i)), cases.loc[[i]])[0] for i in cases.index],
               "learned, same cases (too good)": use(learned(cases), cases)}
    rng = np.random.default_rng(SEED)
    draws, scores, gaps = rng.integers(0, len(cases), (DRAWS, len(cases))), {}, {}
    for name, said in answers.items():
        scores[name] = {p: int((cases[p] == said).sum()) for p in PEOPLE}
        scores[name]["within one level"] = {p: int(sum(abs(LEVELS.index(a) - LEVELS.index(b)) <= 1 for a, b in zip(cases[p], said))) for p in PEOPLE}
    for p in PEOPLE:
        gain = (cases[p] == answers["learned, left out"]).astype(float).to_numpy() - (cases[p] == answers["present table"]).astype(float).to_numpy()
        gaps[p] = {"difference": float(gain.mean()), "ci95": np.percentile(gain[draws].mean(axis=1), [2.5, 97.5]).tolist()}
    crossed = {f"learned from {a}, judged on {b}": int((cases[b] == use(learned(cases, (a,)), cases)).sum()) for a, b in (PEOPLE, PEOPLE[::-1])}
    adopted, final = all(g["ci95"][0] > 0 for g in gaps.values()), learned(cases)
    table = {s: {i: final[s, i] for i in IMPORTANCE} for s in LEVELS}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "learned_priority_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "cases": len(cases), "exact_agreement": scores,
                                                  "learned_from_one_person": crossed, "reviewers_agree_with_each_other": int((cases.reviewer_1 == cases.reviewer_2).sum()),
                                                  "gain_over_the_present_table": gaps, "adopted": adopted, "table": table}, indent=2), encoding="utf-8")
    if adopted:
        TABLE.write_text(json.dumps({"built_by": "scripts/learn_priority_table_v1.py", "learned_from": "48 cases judged by two reviewers (scripts/priority_validation_v1.py)", "table": table}, indent=2), encoding="utf-8")
    print(json.dumps({"agreement of 48": {n: [s[p] for p in PEOPLE] for n, s in scores.items()}, "crossed": crossed, "gain": gaps, "adopted": adopted, "table": table}, indent=1))


if __name__ == "__main__":
    main()
