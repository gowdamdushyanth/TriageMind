"""Can the ratings that people have already given make the ATT&CK ranking better? No new forms (27 Dec 2026).

Asked by the guide (points 35, 36, 41). 41% of the official test flows go to an analyst only because no technique passes the mapping check.
The search often lists the right technique, but not in the first place, and only the first place can be recommended.
The rule is in src/retrieval/feedback_ranking.py: the search gives a starting chance, and ratings of earlier alerts with the same predicted
category correct it.

What was known before this plan: the counts of accepted techniques per category, and that a list learned from the ratings puts an accepted
technique first for 34 of 43 alerts and the search for 19 (results/attack_mapping_baselines_v2). So a gain is expected, and this is a check of
the rule, not a surprise test. The weight of the search (2 ratings) and the three groups of places were fixed before the first run. The results
for the threshold and for one reviewer against the other were not known.

Data        60 alerts, 846 pairs of alert and technique, two reviewers, down to rank 10 of the app's search. Accepted = both reviewers said
            relevant (strict).
Check       leave one alert out: everything (places, counts, confidence, threshold) is learned from the other 59 alerts.
Ranking     alerts whose first technique is accepted, for the search and for the new ranking, exact McNemar test; also the mean reciprocal
            rank over the 43 alerts with an accepted technique.
Reviewers   learned from reviewer 1 alone and judged by reviewer 2, and the other way round (always for other alerts).
Confidence  C(x) = chance that the first technique is accepted: logistic regression (scikit-learn defaults) on two values, the log-odds of the
            chance above and the classifier's confidence. In the 59 alerts of a round the chance is itself computed without the alert in question.
            Threshold as before: the lowest value with at least 70% accepted first techniques in the 59 alerts.
Adoption    the app uses the new ranking and confidence (pipeline v10) if (1) the McNemar p-value is below 0.05 in favour of the new ranking, and
            (2) more alerts pass the threshold than with the present confidence, and at least 70% of them have an accepted first technique.
            Otherwise nothing changes.
Effect      if adopted: the decisions for the official test file with the new ranking. No label is used for a choice; reported are the share
            of alerts sent to an analyst, and how many of the recommendations are for real attacks and for the right category.
Limits      the same two reviewers and the same 60 alerts as before; they saw the dataset's attack category; some categories have 3 or 4 alerts.
            New alerts rated by other people would be a harder test.

Usage: python -I scripts/evaluate_feedback_ranking_v1.py          once -> results/feedback_ranking_v1/summary.json, per_alert.csv
       python -I scripts/evaluate_feedback_ranking_v1.py build    if adopted: configs/technique_feedback_v1.json and models/flow_mapping_confidence_v4/
       python -I scripts/evaluate_feedback_ranking_v1.py effect   if adopted: results/feedback_ranking_v1/effect.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_flow_retrieval_queries_v1 as q  # noqa: E402
import fit_flow_mapping_confidence_v1 as first  # noqa: E402
import relevance_app_top10_v1 as top10  # noqa: E402
from src.retrieval.feedback_ranking import learn, rank  # noqa: E402

OUT, APP = ROOT / "results/feedback_ranking_v1", ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
FEEDBACK, MODEL = ROOT / "configs/technique_feedback_v1.json", ROOT / "models/flow_mapping_confidence_v4"
OLD_CONFIDENCE = ROOT / "results/flow_mapping_confidence_v3/summary.json"
NAMES = ["feedback_log_odds", "classifier_confidence"]


def rated_alerts() -> list[dict]:
    s1, s2 = top10.study_ratings()
    r1, r2 = {**s1, **top10.new_ratings(1)}, {**s2, **top10.new_ratings(2)}
    lists = json.loads((top10.PACK / "PRIVATE_app_rankings.json").read_text(encoding="utf-8"))
    key, app = pd.read_csv(q.KEY).set_index("case_id"), pd.read_csv(APP).set_index("official_test_id")
    alerts = []
    for case, ranked in lists.items():
        row = app.loc[int(key.loc[case, "official_test_id"])]
        pairs = [t for (c, t) in r1 if c == case]
        alerts.append({"case": case, "category": str(row["predicted"]), "sure": float(row["classifier_confidence"]), "ranked": ranked,
                       "one": {t: r1[(case, t)] >= 1 for t in pairs}, "two": {t: r2[(case, t)] >= 1 for t in pairs}})
    for a in alerts:
        a["rated"] = {t: a["one"][t] and a["two"][t] for t in a["one"]}
    return alerts


def without(alerts: list[dict], *left_out: int) -> list[dict]:
    return [a for i, a in enumerate(alerts) if i not in left_out]


def best(alerts: list[dict], target: dict) -> dict:
    return rank(learn(alerts), target["category"], target["ranked"])[0]


def values(chance: float, sure: float) -> list[float]:
    return [float(np.log(chance / (1 - chance))), float(sure)]


def reciprocal(order: list[str], rated: dict[str, bool]) -> float:
    return next((1 / i for i, t in enumerate(order, start=1) if rated.get(t)), 0.0)


def paired(new: np.ndarray, old: np.ndarray) -> dict:
    better, worse = int((new & ~old).sum()), int((old & ~new).sum())
    return {"new_right": int(new.sum()), "search_right": int(old.sum()), "only_new_right": better, "only_search_right": worse,
            "mcnemar_exact_p": float(binomtest(better, better + worse).pvalue) if better + worse else 1.0}


def training_rows(alerts: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """For each alert, its first technique by the ratings of the others, and whether people accepted it."""
    tops = [best(without(alerts, i), a) for i, a in enumerate(alerts)]
    return (np.array([values(t["chance"], a["sure"]) for t, a in zip(tops, alerts)]),
            np.array([int(a["rated"].get(t["technique_id"], False)) for t, a in zip(tops, alerts)]))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    alerts, rows = rated_alerts(), []
    for i, a in enumerate(alerts):
        others = without(alerts, i)
        ranking = rank(learn(others), a["category"], a["ranked"])
        x, y = training_rows(others)
        model = first.new_model().fit(x, y)
        limit = first.choose_tau(model.predict_proba(x)[:, 1], y)
        chance = float(model.predict_proba([values(ranking[0]["chance"], a["sure"])])[0, 1])
        order = [r["technique_id"] for r in ranking]
        rows.append({"case": a["case"], "category": a["category"], "search_first": a["ranked"][0], "new_first": order[0], "new_first_was_rated": order[0] in a["rated"],
                     "search_right": a["rated"].get(a["ranked"][0], False), "new_right": a["rated"].get(order[0], False), "has_accepted": any(a["rated"].values()),
                     "search_rr": reciprocal(a["ranked"], a["rated"]), "new_rr": reciprocal(order[:10], a["rated"]),
                     "confidence": chance, "limit": limit, "passes": chance >= limit})
    f = pd.DataFrame(rows)
    scored = f[f.has_accepted]
    crossed = {}
    for teacher, judge in (("one", "two"), ("two", "one")):
        new = np.array([a[judge].get(best([{**o, "rated": o[teacher]} for o in without(alerts, i)], a)["technique_id"], False) for i, a in enumerate(alerts)])
        crossed[f"learned from reviewer {teacher}, judged by reviewer {judge}"] = paired(new, np.array([a[judge][a["ranked"][0]] for a in alerts]))
    old = json.loads(OLD_CONFIDENCE.read_text(encoding="utf-8"))
    present = json.loads((ROOT / "models/flow_mapping_confidence_v3/metadata.json").read_text(encoding="utf-8"))["leave_one_out"]
    ranking_test = paired(f.new_right.to_numpy(bool), f.search_right.to_numpy(bool))
    point = first.operating_point(f.passes.to_numpy(bool), f.new_right.to_numpy(int))
    rules = {"ranking_better": ranking_test["mcnemar_exact_p"] < 0.05 and ranking_test["new_right"] > ranking_test["search_right"],
             "more_alerts_pass": point["accepted"] > present["operating_point"]["accepted"], "at_least_70_percent_right": (point["accepted_top1_precision"] or 0) >= 0.70}
    summary = {"experiment": "feedback_ranking_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "alerts": len(f),
               "alerts_with_an_accepted_technique": len(scored), "first_technique_accepted": ranking_test,
               "first_technique_nobody_rated": int((~f.new_first_was_rated).sum()),
               "mean_reciprocal_rank": {"search": float(scored.search_rr.mean()), "new": float(scored.new_rr.mean())},
               "per_category": {c: {"alerts": len(p), "search_right": int(p.search_right.sum()), "new_right": int(p.new_right.sum()), "pass": int(p.passes.sum())}
                                for c, p in f.groupby("category")},
               "one_reviewer_teaches_the_other_judges": crossed,
               "confidence": {"auc": float(roc_auc_score(f.new_right, f.confidence)), "operating_point": point,
                              "present": {"auc": present["auc"], "operating_point": present["operating_point"]}},
               "adoption": {"rules": rules, "adopted": all(rules.values())}, "present_experiment": old["experiment"]}
    OUT.mkdir(parents=True)
    f.to_csv(OUT / "per_alert.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1, default=float))


if __name__ == "__main__":
    main()
