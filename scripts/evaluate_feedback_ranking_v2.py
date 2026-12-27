"""When may the better ATT&CK ranking recommend a technique? The second version of the threshold (27 Dec 2026).

Why     The ranking of scripts/evaluate_feedback_ranking_v1.py puts an accepted technique first for 34 of 60 alerts, the search for 19. It met the
        rule fixed beforehand, but it was NOT adopted: of the 47 alerts that passed its threshold, 5 were Generic and none of these was right.
        The rule asked only for 70% right over all alerts together, and Generic is the most common attack type in real use. The rule had a gap.
Rule    the ranking stays as it is. A technique may be recommended if one of these holds:
          ratings  the chance that people accept it, as the ranking computes it from the ratings of earlier alerts, is at least 0.70. This is
                   the share that the present threshold was chosen for, so no new number is chosen.
          present  the ranking agrees with the search about the first technique, and the present confidence C(x) passes its present threshold.
        No model is fitted.
Check   leave one alert out for the ranking and for the chance. The present confidence and its threshold are the saved leave-one-out values
        (results/flow_mapping_confidence_v3/per_flow.csv), so the comparison is fair to both.
Adoption (pipeline v10) if more alerts pass than today, at least 70% of them have an accepted first technique, AND in every category with at least
        three passing alerts at least 70% are right.
Limit   the rule was written after the result of the first version was seen, for the same 60 alerts and the same two reviewers. The figure is
        therefore optimistic. New alerts would be a harder test.
Effect  if adopted, the decisions for the official test file are made again with it. No label is used for a choice. Reported: the share of alerts sent to
        an analyst, and how many of the recommendations are for real attacks and for the right category.

Usage: python -I scripts/evaluate_feedback_ranking_v2.py          once -> results/feedback_ranking_v2/summary.json, per_alert.csv
       python -I scripts/evaluate_feedback_ranking_v2.py build    if adopted: configs/technique_feedback_v1.json
       The effect on the whole test file: scripts/evaluate_feedback_effect_v1.py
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
from evaluate_feedback_ranking_v1 import APP, first, paired, rated_alerts, without  # noqa: E402
from src.retrieval.feedback_ranking import learn, may_recommend, rank  # noqa: E402

OUT, FEEDBACK = ROOT / "results/feedback_ranking_v2", ROOT / "configs/technique_feedback_v1.json"
PRESENT = ROOT / "results/flow_mapping_confidence_v3/per_flow.csv"
LEAST, SMALLEST = 0.70, 3


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    alerts, saved, rows = rated_alerts(), pd.read_csv(PRESENT).set_index("case_id"), []
    for i, a in enumerate(alerts):
        top = rank(learn(without(alerts, i)), a["category"], a["ranked"])[0]
        now = saved.loc[a["case"]]
        reason = may_recommend(top, a["ranked"][0], bool(now["loo_accepted"]), LEAST)
        rows.append({"case": a["case"], "category": a["category"], "first": top["technique_id"], "search_first": a["ranked"][0], "chance": top["chance"],
                     "right": a["rated"].get(top["technique_id"], False), "search_right": a["rated"].get(a["ranked"][0], False), "passes": reason is not None, "reason": reason or "",
                     "passes_today": bool(now["loo_accepted"])})
    f = pd.DataFrame(rows)
    point, today = first.operating_point(f.passes.to_numpy(bool), f.right.to_numpy(int)), first.operating_point(f.passes_today.to_numpy(bool), f.search_right.to_numpy(int))
    groups = {c: {"alerts": len(p), "pass_today": int(p.passes_today.sum()), "right_today": int((p.passes_today & p.search_right).sum()),
                  "pass": int(p.passes.sum()), "right": int((p.passes & p.right).sum()), "first_right": int(p.right.sum()), "search_right": int(p.search_right.sum())}
              for c, p in f.groupby("category")}
    rules = {"more_alerts_pass": point["accepted"] > today["accepted"], "at_least_70_percent_right": (point["accepted_top1_precision"] or 0) >= LEAST,
             "at_least_70_percent_right_in_every_category": all(g["right"] >= LEAST * g["pass"] for g in groups.values() if g["pass"] >= SMALLEST)}
    summary = {"experiment": "feedback_ranking_v2", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "alerts": len(f), "least_chance": LEAST,
               "first_technique_accepted": paired(f.right.to_numpy(bool), f.search_right.to_numpy(bool)), "today": today, "with_the_ratings": point,
               "reasons": f.reason[f.passes].value_counts().to_dict(), "per_category": groups, "adoption": {"rules": rules, "adopted": all(rules.values())}}
    OUT.mkdir(parents=True)
    f.to_csv(OUT / "per_alert.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1, default=float))


def adopted() -> dict:
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if not summary["adoption"]["adopted"]:
        raise SystemExit("The ranking was not adopted.")
    return summary


def build() -> None:
    adopted()
    if FEEDBACK.exists():
        raise SystemExit(f"Already built: {FEEDBACK}")
    learned = {"source": "60 alerts rated by two independent reviewers, accepted = both; scripts/evaluate_feedback_ranking_v2.py build",
               "evidence": "results/feedback_ranking_v2/summary.json", "least_chance": LEAST, **learn(rated_alerts())}
    FEEDBACK.write_text(json.dumps(learned, indent=1), encoding="utf-8")
    print(f"Wrote {FEEDBACK}")


if __name__ == "__main__":
    {"": main, "build": build}[sys.argv[1] if len(sys.argv) > 1 else ""]()
