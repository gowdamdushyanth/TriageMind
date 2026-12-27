"""The techniques that reviewers accepted before, per predicted attack type (27 Dec 2026).

Why: on the 60 rated alerts, a list learned from the ratings of the other alerts of the same predicted type puts an accepted
technique first more often than the text search does (results/attack_mapping_baselines_v2: MRR at least 0.84 against 0.53). The app
now shows this list next to the search results. It is for the analyst only: the decision, C(x) and Gemini do not use it, and it
is not a fixed table written by hand, but a count of what two people accepted.
Rule: strict (both reviewers rated the technique relevant); only types with at least 3 rated alerts; only techniques accepted for
at least 2 alerts of the type; at most 5, the most often accepted first. The rule was written after the comparison was known.

Usage: python scripts/build_accepted_techniques_v1.py   -> configs/accepted_techniques_v1.json (needs the returned ratings)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_flow_retrieval_queries_v1 as q  # noqa: E402
import relevance_app_top10_v1 as top10  # noqa: E402

APP, OUT = ROOT / "results/analyst_workload_v1/per_flow.csv.gz", ROOT / "configs/accepted_techniques_v1.json"
MIN_ALERTS, MIN_ACCEPTED, MOST = 3, 2, 5


def accepted_lists(predicted: dict[str, str], relevant: dict[str, set], names: dict[str, str]) -> dict[str, dict]:
    result = {}
    for kind, alerts in sorted(Counter(predicted.values()).items()):
        counts = Counter(t for case, c in predicted.items() if c == kind for t in relevant[case])
        best = [t for t in sorted(counts, key=lambda t: (-counts[t], t)) if counts[t] >= MIN_ACCEPTED][:MOST]
        if alerts >= MIN_ALERTS and best:
            result[kind] = {"alerts": alerts, "techniques": [{"technique_id": t, "name": names[t], "accepted": counts[t]} for t in best]}
    return result


def main() -> None:
    s1, s2 = top10.study_ratings()
    r1, r2 = {**s1, **top10.new_ratings(1)}, {**s2, **top10.new_ratings(2)}
    cases = list(json.loads((top10.PACK / "PRIVATE_app_rankings.json").read_text(encoding="utf-8")))
    key, app = pd.read_csv(q.KEY).set_index("case_id"), pd.read_csv(APP).set_index("official_test_id")
    predicted = {c: str(app.loc[int(key.loc[c, "official_test_id"]), "predicted"]) for c in cases}
    relevant = {c: {t for (case, t), v in r1.items() if case == c and v >= 1 and r2.get((c, t), 0) >= 1} for c in cases}
    names = {r["technique_id"]: r["technique_name"] for f in (top10.STUDY / "reviewer_1_relevance.csv", top10.returned(1)) for r in top10.read_csv(f)}
    lists = accepted_lists(predicted, relevant, names)
    OUT.write_text(json.dumps({"source": "60 alerts, two independent reviewers, strict (both accept); scripts/build_accepted_techniques_v1.py",
                               "evidence": "results/attack_mapping_baselines_v2/summary.json", "min_alerts": MIN_ALERTS, "min_accepted": MIN_ACCEPTED,
                               "categories": lists}, indent=1) + "\n", encoding="utf-8")
    print(sum(bool(v) for v in relevant.values()), "alerts with an accepted technique")
    print(json.dumps(lists, indent=1))


if __name__ == "__main__":
    main()
