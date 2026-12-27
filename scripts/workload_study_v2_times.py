"""Time check for the second timed study (rule fixed 26 Dec 2026, before the study was scored).

Why: the returned files hold answers saved after less than 3 seconds and answers with more than 20 minutes on screen, with no
pause recorded. Both files are kept unchanged, and the planned evaluation (scripts/workload_study_v2.py) uses every answer.
This script only shows whether the result depends on those answers.
Rule: an answer counts as unusual when its time is under 5 s (no answer of version 1 was that fast) or over 200 s. The rule was
chosen after looking at the times, but before any answer was compared with the dataset or between the two conditions' accuracy.
Reported: how many answers are unusual; and, without them, the median time, decision right and action right per condition, with
the planned paired tests on the alerts for which both answers remain. Reviewers 1 and 2.

Usage: python scripts/workload_study_v2_times.py   (after evaluate) -> results/human_study_v1/workload_v2/time_check.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, wilcoxon

OUT = Path(__file__).resolve().parents[1] / "results/human_study_v1/workload_v2"
SHORT, LONG = 5.0, 200.0


def time_check(answers: pd.DataFrame) -> dict:
    unusual = (answers["seconds"] < SHORT) | (answers["seconds"] > LONG)
    kept = answers[~unusual]
    pairs = kept.pivot(index="case_id", columns="condition", values=["seconds", "decision_right"]).dropna()
    seconds, right = pairs["seconds"].astype(float), pairs["decision_right"].astype(bool)
    only_with = int((right["with"] & ~right["alone"]).sum())
    only_alone = int((right["alone"] & ~right["with"]).sum())
    return {"rule_seconds": [SHORT, LONG], "answers": len(answers), "under_3_s": int((answers["seconds"] < 3).sum()),
            "under_5_s": int((answers["seconds"] < SHORT).sum()), "over_200_s": int((answers["seconds"] > LONG).sum()),
            "unusual_by_reviewer_and_condition": {f"{s} {c}": int(n) for (s, c), n in unusual.groupby([answers["slot"], answers["condition"]]).sum().items()},
            "without_unusual": {c: {"answers": len(p), "median_seconds": float(p["seconds"].median()),
                                    "decision_right": int(p["decision_right"].sum()), "action_right": int(p["action_right"].sum())}
                                for c, p in kept.groupby("condition")},
            "pairs_left": len(pairs),
            "median_alone_minus_with": float((seconds["alone"] - seconds["with"]).median()),
            "wilcoxon_p_two_sided": float(wilcoxon(seconds["alone"], seconds["with"]).pvalue),
            "right_only_with": only_with, "right_only_alone": only_alone,
            "mcnemar_exact_p": float(binomtest(only_with, only_with + only_alone, 0.5).pvalue) if only_with + only_alone else None}


if __name__ == "__main__":
    frame = pd.read_csv(OUT / "per_answer.csv")
    result = time_check(frame[frame["slot"].isin((1, 2))])
    (OUT / "time_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
