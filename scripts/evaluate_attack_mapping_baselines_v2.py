"""Search against a fixed list per attack category, with the ratings down to rank 10 (27 Dec 2026).

Why: the first comparison (scripts/evaluate_attack_mapping_baselines_v1.py) used the lists of the study pipeline and the 615
pairs rated then. Since 27 Dec 2026 every technique that the app itself lists for the 60 flows, down to rank 10, has been rated.
Nothing is chosen or changed here. The analysis was written after the relevance result was known, so it is a check, not a test.

Data        60 attack flows, 846 rated (flow, technique) pairs, two reviewers; relevant = strict (both at least 1) or lenient
            (either at least 1). The predicted category is the app's (results/analyst_workload_v1/per_flow.csv.gz).
Conditions  app_search             the app's saved lists, first 5 (data/human_study_v1/relevance_app_top10_v1)
            category_description   the fixed list per category of the first comparison (its summary.json)
            category_from_ratings  a list per predicted category learned from the ratings of the OTHER flows (leave one out)
Measures    Recall@1, @3, @5 and MRR over the flows with a relevant technique, as a lower and an upper bound where a technique
            was not rated; paired test of the reciprocal ranks, app_search minus each list.

Usage: python scripts/evaluate_attack_mapping_baselines_v2.py   -> results/attack_mapping_baselines_v2/summary.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_flow_retrieval_queries_v1 as q  # noqa: E402
import relevance_app_top10_v1 as top10  # noqa: E402
from src.evaluation.flow_studies import paired_reciprocal_rank_test  # noqa: E402
from src.retrieval.ranking import bounded_relevance_metrics  # noqa: E402

OUT, FIRST = ROOT / "results/attack_mapping_baselines_v2", ROOT / "results/attack_mapping_baselines_v1/summary.json"
APP = ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
CONDITIONS = ("app_search", "category_description", "category_from_ratings")


def learned_lists(cases: list[str], predicted: dict[str, str], relevant: dict[str, set]) -> dict[str, list[str]]:
    """For each flow, the techniques accepted most often for the other flows of its predicted category."""
    lists = {}
    for case in cases:
        others = [o for o in cases if o != case]
        same = Counter(t for o in others if predicted[o] == predicted[case] for t in relevant[o])
        everywhere = Counter(t for o in others for t in relevant[o])
        lists[case] = sorted(everywhere, key=lambda t: (-same[t], -everywhere[t], t))[: q.TOP_K]
    return lists


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    s1, s2 = top10.study_ratings()
    r1, r2 = {**s1, **top10.new_ratings(1)}, {**s2, **top10.new_ratings(2)}
    lists = json.loads((top10.PACK / "PRIVATE_app_rankings.json").read_text(encoding="utf-8"))
    cases = list(lists)
    key, app = pd.read_csv(q.KEY).set_index("case_id"), pd.read_csv(APP).set_index("official_test_id")
    predicted = {c: str(app.loc[int(key.loc[c, "official_test_id"]), "predicted"]) for c in cases}
    fixed = json.loads(FIRST.read_text(encoding="utf-8"))["fixed_lists"]
    judged = {c: {t for (case, t) in r1 if case == c} for c in cases}
    summary = {"experiment": "attack_mapping_baselines_v2", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "flows": len(cases), "rated_pairs": len(r1), "predicted_categories": dict(Counter(predicted.values())), "results": {}, "paired_tests": {}}
    for rule, accept in q.RULES.items():
        relevant = {c: {t for t in judged[c] if accept(r1[(c, t)], r2[(c, t)])} for c in cases}
        ranked = {"app_search": {c: lists[c][: q.TOP_K] for c in cases}, "category_description": {c: fixed[predicted[c]] for c in cases},
                  "category_from_ratings": learned_lists(cases, predicted, relevant)}
        scored = [c for c in cases if relevant[c]]
        summary["results"][rule] = {"scored_flows": len(scored)}
        for name in CONDITIONS:
            m = bounded_relevance_metrics([ranked[name][c] for c in cases], [relevant[c] for c in cases], [judged[c] for c in cases])
            m["distinct_techniques_in_top5"] = len({t for c in cases for t in ranked[name][c]})
            summary["results"][rule][name] = m
        own = q.reciprocal_ranks(ranked["app_search"], relevant, judged, scored, False)
        summary["paired_tests"][rule] = {f"app_search minus {name} ({bound} bound)": paired_reciprocal_rank_test(
            own, q.reciprocal_ranks(ranked[name], relevant, judged, scored, unjudged))
            for name in CONDITIONS[1:] for bound, unjudged in (("lower", False), ("upper", True))}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for rule in q.RULES:
        print(rule, summary["results"][rule]["scored_flows"], "flows")
        for name in CONDITIONS:
            m = summary["results"][rule][name]
            print(f"  {name:22s} MRR {m['lower']['mrr']:.3f}-{m['upper']['mrr']:.3f}  R@5 {m['lower']['recall_at_5']:.3f}-{m['upper']['recall_at_5']:.3f}  "
                  f"judged@5 {m['judged_at_k']['judged_at_5']:.2f}  techniques {m['distinct_techniques_in_top5']}")
        for name, t in summary["paired_tests"][rule].items():
            print("  ", name, round(t["mean_difference"], 3), [round(x, 3) for x in t["ci95"]], "p", t.get("wilcoxon_p"))


if __name__ == "__main__":
    main()
