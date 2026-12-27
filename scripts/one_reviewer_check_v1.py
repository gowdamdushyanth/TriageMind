"""Would the project's conclusions be the same if only one of the reviewers had rated? (27 Dec 2026, guide's point 26)

Why        The reviewers were chosen by a contact, without written criteria. That cannot be changed afterwards. What can be checked is whether a result
           depends on ONE person. Every main result that uses people's answers is counted again with the answers of reviewer 1 alone and of
           reviewer 2 alone. Nothing is rated again, nothing is chosen, and all answers were known before.
Reading    a conclusion "holds for each" if it has the same direction with reviewer 1 alone, with reviewer 2 alone and with the final label
Also       how often each person was right when working WITHOUT TriageMind in the timed study, where the dataset knows the answer. This says how hard
           the task is for them, not only whether they agree with each other.

Usage: python scripts/one_reviewer_check_v1.py    -> results/one_reviewer_check_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_feedback_ranking_v1 as ranking  # noqa: E402
import grounding_strict_v1 as statements  # noqa: E402

DATA, RESULTS, OUT = ROOT / "data/human_study_v1", ROOT / "results/human_study_v1", ROOT / "results/one_reviewer_check_v1"
LEVELS = ["Low", "Medium", "High", "Critical"]


def severity(name: str) -> pd.DataFrame:
    """The final label and both reviewers' own answers for each alert of a round."""
    table = pd.read_csv(RESULTS / f"severity_{name}" / "per_case.csv").set_index("case_id")
    for n in (1, 2):
        table[f"r{n}"] = pd.read_csv(DATA / f"severity_{name}/returned/reviewer_{n}_{name}.csv").set_index("case_id")["severity"]
    return table.rename(columns={"label": "final"})


def result(values: dict, holds: bool, note: str = "") -> dict:
    return {"values": values, "holds_for_each": bool(holds), **({"note": note} if note else {})}


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    people, found = ("final", "r1", "r2"), {}
    strong = pd.concat([severity("round5"), severity("round6")])
    counts = {p: [int((strong[p] == "Critical").sum()), len(strong)] for p in people}
    found["Alerts of the strong rule are Critical (rounds 5 and 6)"] = result(counts, all(a / b > .5 for a, b in counts.values()), "holds = more than half are Critical")
    third = severity("critical80")
    counts = {p: [int((third[p] == third.pred_app).sum()), int((third[p] == "Low").sum()), len(third)] for p in people}
    found["The severity level of the app is right more often than always saying Low (round 3)"] = result(counts, all(a > b for a, b, _ in counts.values()), "[app right, always Low right, alerts]")
    fresh = severity("fresh150")
    scores = {p: {c: round(float(f1_score(fresh[p], fresh[c], labels=LEVELS, average="macro", zero_division=0)), 3) for c in ("pred_v3", "pred_initial", "pred_always_low")} for p in people}
    found["The learned severity formula beats the first one set by hand (round 2, macro-F1)"] = result(scores, all(s["pred_v3"] > s["pred_initial"] for s in scores.values()))

    alerts = {a["case"]: a for a in ranking.rated_alerts()}
    first = pd.read_csv(ROOT / "results/feedback_ranking_v2/per_alert.csv")
    counts = {p: {"with the ratings": int(sum(alerts[c][k].get(t, False) for c, t in zip(first.case, first["first"]))), "search alone": int(sum(alerts[c][k].get(t, False) for c, t in zip(first.case, first.search_first))),
                  "alerts": len(first)} for p, k in (("final", "rated"), ("r1", "one"), ("r2", "two"))}
    found["The first technique is right more often with the ranking that learned from ratings"] = result(counts, all(c["with the ratings"] > c["search alone"] for c in counts.values()), "final = accepted by both reviewers")

    claims = pd.concat(statements.check().values())
    claims = claims[(claims.claim_type != "recommendation") & claims.condition.isin(statements.CONDITIONS)]  # without the 43 repeated ones of the side test on citations
    shares = {p: {c: [int((part[k] == "yes").sum()), len(part)] for c, part in claims.groupby("condition")} for p, k in (("final", "final"), ("r1", "one"), ("r2", "two"))}
    found["At least 95% of Gemini's statements are supported by their cited lines (second study)"] = result(shares, all(a / b >= .95 for s in shares.values() for a, b in s.values()))

    learned = json.loads((ROOT / "results/learned_priority_v1/summary.json").read_text(encoding="utf-8"))["exact_agreement"]
    counts = {f"r{n}": {k: learned[k][f"reviewer_{n}"] for k in ("learned, left out", "present table")} for n in (1, 2)}
    found["The learned priority table agrees with people more often than the one set by hand (48 cases)"] = result(counts, all(c["learned, left out"] > c["present table"] for c in counts.values()))

    timed = pd.read_csv(RESULTS / "workload_v2/per_answer.csv")
    counts = {r.lower(): {c: [int(part.decision_right.sum()), len(part)] for c, part in rows.groupby("condition")} for r, rows in timed.groupby("reviewer_id")}
    found["More right decisions with TriageMind than alone (timed study)"] = result(counts, all(c["with"][0] / c["with"][1] > c["alone"][0] / c["alone"][1] for c in counts.values()))

    alone = timed[timed.condition == "alone"]
    skill = {r.lower(): {"right attack or normal": [int(p.decision_right.sum()), len(p)], "could not tell": int((p.attack == "cannot tell").sum()) if (p.attack == "cannot tell").any() else None} for r, p in alone.groupby("reviewer_id")}
    third_file = pd.read_csv(RESULTS / "workload_v2_third/per_answer.csv")
    p = third_file[third_file.condition == "alone"]
    skill["r3"] = {"right attack or normal": [int(p.decision_right.sum()), len(p)]}
    answers = sorted(timed.attack.unique())
    summary = {"experiment": "one_reviewer_check_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "conclusions": found,
               "hold_for_each": [int(sum(f["holds_for_each"] for f in found.values())), len(found)], "without_the_app_in_the_timed_study": skill, "possible_answers": answers}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, f in found.items():
        print("HOLDS " if f["holds_for_each"] else "NOT   ", name, json.dumps(f["values"]))
    print(summary["hold_for_each"], json.dumps(skill), answers)


if __name__ == "__main__":
    main()
