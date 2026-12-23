"""Can the framework send fewer alerts to an analyst without making it less safe? (23 Dec 2026)

Asked by the project guide (point 41): investigate ways to reduce unnecessary human intervention without compromising security.
On the whole official test file, 41.3% of all flows go to review only because no ATT&CK technique passes the mapping check,
although the classifier is confident of the category (results/analyst_workload_v1). Two options for exactly those flows are
compared here, on the app's own saved decisions (results/analyst_workload_v1/per_flow.csv.gz, 82,332 flows; pipeline v6 has
the same classifier, search and decision rule as v5 there, only severity changed). Nothing else is changed: flows the
classifier is unsure about still go to review, and flows it calls Normal are closed exactly as before.

Options (fixed here, before any is computed)
  A  category_only     a confident attack whose technique is uncertain is answered "Attack confirmed; technique not verified":
                       the category is reported, no technique is proposed, and every action still needs an analyst's approval.
  B  generic_list      only flows predicted Generic get a fixed list instead of review: the techniques that any reviewer judged
                       relevant for a Generic alert in the relevance study (data/human_study_v1/relevance): T1190 and T1499.
                       Every other flow is handled as now.
Measures for each option
  workload   share of all flows sent to review, before and after
  safety     (1) attacks closed as "No attack indicated" (must stay the same); (2) of the alerts newly answered without review:
             how many are really attacks and how many have the right category, with 95% Wilson intervals, against the app's
             present recommendations; (3) the true categories of the newly answered alerts
  list (B)   on the five rated Generic alerts: how many have a technique of the list judged relevant by both reviewers (strict)
             or by either (lenient). Their reviewers' judgements are the source of the list, so this is a best case.
Rule (fixed here) An option "does not compromise security" if (1) holds and the newly answered alerts are really attacks and of
             the right category at least as often as the present recommendations (93.8% and 81.5%). A technique list is
             "supported by the ratings" if its techniques are relevant for both reviewers on at least half of the rated alerts.
             The app's default does not change in either case: accepting alerts without a verified technique is a choice for the
             SOC that runs the system, so an option that passes is offered as a setting (configs/flow_pipeline_v6.json,
             "confident_category_without_technique"), off by default.

Usage: python scripts/evaluate_review_reduction_v1.py   -> results/review_reduction_v1/summary.json, by_true_category.csv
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

SAVED = ROOT / "results/analyst_workload_v1"
OUT = ROOT / "results/review_reduction_v1"
REVIEW, NO_ATTACK, RECOMMEND = "Human Analyst Review Required", "No attack indicated", "Recommendation"
GENERIC_LIST = ["T1190", "T1499"]


def wilson(hits: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z, p = 1.959964, hits / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def share(mask: pd.Series, of: pd.Series) -> dict:
    hits, n = int((mask & of).sum()), int(of.sum())
    return {"count": hits, "of": n, "share": round(hits / n, 4) if n else None, "ci95": wilson(hits, n)}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    saved = json.loads((SAVED / "summary.json").read_text(encoding="utf-8"))
    tau = float(saved["tau"])
    flows = pd.read_csv(SAVED / "per_flow.csv.gz")
    attack = flows["attack_cat"] != "Normal"
    right = flows["attack_cat"] == flows["predicted"]
    confident = flows["classifier_confidence"] >= tau
    technique_uncertain = (flows["decision"] == REVIEW) & confident & (flows["predicted"] != "Normal")
    if int(technique_uncertain.sum()) != saved["whole_test_file"]["counts"]["review_technique_uncertain"]:
        raise SystemExit("The saved decisions do not match results/analyst_workload_v1")
    present = flows["decision"] == RECOMMEND
    baseline = {"review_share": round(float((flows["decision"] == REVIEW).mean()), 4),
                "attacks_closed_as_no_attack": int(((flows["decision"] == NO_ATTACK) & attack).sum()),
                "present_recommendations_really_attacks": share(attack, present),
                "present_recommendations_right_category": share(right, present)}

    # Relevance of the Generic list on the rated Generic alerts (the source of the list).
    import evaluate_flow_retrieval_queries_v1 as q
    r1, r2, _ = q.load_ratings()
    study, _, _, _ = q.rankings_for_study()
    generic_cases = list(study.loc[study["predicted"] == "Generic", "case_id"])
    judged = {c: {t for (cc, t) in r1 if cc == c} for c in generic_cases}
    strict = sum(any(t in judged[c] and r1[(c, t)] >= 1 and r2[(c, t)] >= 1 for t in GENERIC_LIST) for c in generic_cases)
    lenient = sum(any(t in judged[c] and (r1[(c, t)] >= 1 or r2[(c, t)] >= 1) for t in GENERIC_LIST) for c in generic_cases)
    per_technique = {t: {"strict": sum(t in judged[c] and r1[(c, t)] >= 1 and r2[(c, t)] >= 1 for c in generic_cases),
                         "lenient": sum(t in judged[c] and (r1[(c, t)] >= 1 or r2[(c, t)] >= 1) for c in generic_cases),
                         "judged": sum(t in judged[c] for c in generic_cases)} for t in GENERIC_LIST}

    options = {"A_category_only": technique_uncertain, "B_generic_list": technique_uncertain & (flows["predicted"] == "Generic")}
    results, tables = {}, []
    for name, newly in options.items():
        after_review = (flows["decision"] == REVIEW) & ~newly
        attacks_ok = share(attack, newly)
        category_ok = share(right, newly)
        safe = (attacks_ok["share"] >= baseline["present_recommendations_really_attacks"]["share"]
                and category_ok["share"] >= baseline["present_recommendations_right_category"]["share"])
        results[name] = {
            "newly_answered_without_review": int(newly.sum()), "share_of_all_flows": round(float(newly.mean()), 4),
            "review_share_after": round(float(after_review.mean()), 4),
            "attacks_closed_as_no_attack_after": baseline["attacks_closed_as_no_attack"],
            "newly_answered_really_attacks": attacks_ok, "newly_answered_right_category": category_ok,
            "normal_flows_newly_answered_as_attacks": int((newly & ~attack).sum()),
            "does_not_compromise_security_by_the_rule": bool(safe)}
        counts = flows.loc[newly].groupby("attack_cat").size().rename(name)
        tables.append(counts)
    results["B_generic_list"]["list"] = GENERIC_LIST
    results["B_generic_list"]["rated_generic_alerts"] = len(generic_cases)
    results["B_generic_list"]["alerts_with_a_relevant_listed_technique"] = {"strict": strict, "lenient": lenient}
    results["B_generic_list"]["per_technique"] = per_technique
    results["B_generic_list"]["supported_by_the_ratings"] = bool(strict >= len(generic_cases) / 2)
    summary = {"experiment": "review_reduction_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "flows": len(flows), "attacks": int(attack.sum()), "tau": tau, "technique_uncertain_reviews": int(technique_uncertain.sum()),
               "baseline": baseline, "options": results}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.concat(tables, axis=1).fillna(0).astype(int).rename_axis("true_category").to_csv(OUT / "by_true_category.csv")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
    print(pd.concat(tables, axis=1).fillna(0).astype(int))


if __name__ == "__main__":
    main()
