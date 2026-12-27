"""What the technique ratings change for the whole official test file (plan of 27 Dec 2026).

The rule of scripts/evaluate_feedback_ranking_v2.py was adopted on 60 rated alerts. This script applies it, as the app will, to every flow of the
official test file. Nothing is chosen here. Category, confidence, C(x) and the first five techniques are the saved answers of
results/analyst_workload_v1; only the places 6 to 10 of the search are computed again, once per distinct evidence card.
Check     the first five techniques computed here equal the saved ones for every flow.
Reported  the share of flows sent to an analyst before and after; how many recommendations are for real attacks, and for the right category;
          the same by predicted category and by reason ("ratings" or "present").
Added     (27 Dec 2026, after the first count) The count showed 117 recommendations for alerts that the app calls Analysis, and 96.6% of these are normal
          traffic. The app of today makes them too. None of the 60 rated alerts was called Analysis, so neither the ratings nor C(x) say anything
          about this type. Since then an alert of a type that nobody rated goes to an analyst. The reason does not depend on the labels, but
          the gap was noticed on this file. Both counts are saved: "with_the_ratings" as the app does it, "without_the_condition" as first counted.
Limit     whether the recommended technique itself is right is known only for the 60 rated alerts. For the other flows the test file gives the
          attack type, not the technique.

Usage: python -I scripts/evaluate_feedback_effect_v1.py part I N   the ten techniques of part I of N (parts can run side by side)
       python -I scripts/evaluate_feedback_effect_v1.py sum        -> results/feedback_ranking_v2/effect.json, effect_per_flow.csv.gz
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.retrieval.feedback_ranking import load, may_recommend, rank  # noqa: E402

TEST, SAVED = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
OUT, FEEDBACK = ROOT / "results/feedback_ranking_v2", ROOT / "configs/technique_feedback_v1.json"
PARTS = ROOT / "data/derived/feedback_effect_parts"  # intermediate, can be deleted
RECOMMEND, REVIEW, THREADS = "Recommendation", "Human Analyst Review Required", 5


def part(number: str, of: str) -> None:
    """Rank ten techniques for every alert that the classifier is sure of; the others go to an analyst whatever the technique is."""
    began = time.perf_counter()
    import torch

    from src.pipeline.flow_triage import FlowTriagePipeline, format_flow_evidence_card, set_forest_threads
    from src.retrieval import ranking

    torch.set_num_threads(THREADS)
    pipe = FlowTriagePipeline.from_defaults(load_retriever=True)
    set_forest_threads(pipe.classifier, THREADS)
    test, saved = pd.read_csv(TEST, low_memory=False), pd.read_csv(SAVED, keep_default_na=False, na_values=[""])
    if list(test.id) != list(saved.official_test_id):
        raise SystemExit("The order of the flows differs")
    needed = np.flatnonzero((saved.predicted != "Normal") & (saved.classifier_confidence >= pipe.tau_classifier - 1e-6))
    # equal flows go to the same part, so that no card is encoded twice
    keys = pd.util.hash_pandas_object(test.loc[needed, pipe.feature_names].astype(str), index=False).to_numpy() % int(of)
    mine = needed[keys == int(number)]
    rows = [pipe.validate_row(r).iloc[0].to_dict() for r in test.loc[mine, pipe.feature_names].drop_duplicates().to_dict("records")]
    chances = np.asarray(pipe.classifier.predict_proba(pd.DataFrame(rows, columns=pipe.feature_names)), float)
    first = test.loc[mine, pipe.feature_names].drop_duplicates().index
    predicted = np.asarray(pipe.classes)[chances.argmax(axis=1)]
    if (predicted != saved.predicted.to_numpy()[first]).any():
        raise SystemExit("The categories differ from the saved ones")
    cards = []
    for row, p, category in zip(rows, chances, predicted):
        attack = pipe.risk_scorer.assess(row, dict(zip(pipe.classes, map(float, p)))).components["P_A"]
        cards.append("\n".join(format_flow_evidence_card(row, pipe.feature_names, predicted_category=category, attack_probability=attack)))
    distinct, which = np.unique(np.asarray(cards, dtype=object), return_inverse=True)
    print(number, len(mine), "flows,", len(distinct), "cards", round(time.perf_counter() - began), "s", flush=True)
    encoded = pipe.retriever.encoder.encode(list(distinct), batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    ids = [t["id"] for t in pipe.retriever.techniques]
    ten = np.asarray(["|".join(ids[int(t)] for t in np.argsort(ranking.ranks_from_scores(pipe.retriever.embeddings @ e), kind="stable")[:10]) for e in encoded], dtype=object)
    lists = dict(zip(map(tuple, test.loc[first, pipe.feature_names].astype(str).to_numpy()), ten[which]))
    found = [lists[tuple(r)] for r in test.loc[mine, pipe.feature_names].astype(str).to_numpy()]
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"position": mine, "ten": found}).to_csv(PARTS / f"part_{number}_of_{of}.csv.gz", index=False)
    print(number, "done", round(time.perf_counter() - began), "s")


def shares(f: pd.DataFrame, decision: str) -> dict:
    advised, attack = f[decision] == RECOMMEND, f.attack_cat != "Normal"
    return {"flows": len(f), "review": float((f[decision] == REVIEW).mean()), "recommendation": float(advised.mean()), "recommendations": int(advised.sum()),
            "recommendations_really_attacks": float(attack[advised].mean()) if advised.any() else None,
            "recommendations_right_category": float((f.predicted == f.attack_cat)[advised].mean()) if advised.any() else None,
            "attacks_recommended": float((advised & attack).sum() / max(attack.sum(), 1))}


def total() -> None:
    learned = load(FEEDBACK)
    f = pd.read_csv(SAVED, keep_default_na=False, na_values=[""])
    parts = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("*.csv.gz"))])
    if parts.position.duplicated().any():
        raise SystemExit("A flow is in two parts")
    f["ten"] = parts.set_index("position").ten.reindex(f.index)
    sure = f.ten.notna()
    if (f.ten[sure].str.split("|").str[:5].str.join("|") != f.top5[sure]).any():
        raise SystemExit("The first five techniques differ from the saved ones")
    if ((f.decision == RECOMMEND) & ~sure).any():
        raise SystemExit("A recommendation of today has no techniques here")
    known, rows, rated = {}, [], learned["techniques"]
    for category, ten, today in zip(f.predicted[sure], f.ten[sure], f.decision[sure] == RECOMMEND):
        key = (category, ten, today)
        if key not in known:
            top = rank(learned, category, ten.split("|"))[0]
            why = [may_recommend(top, ten.split("|")[0], bool(today), learned["least_chance"], c) or "" for c in (category in rated, True)]
            known[key] = (top["technique_id"], round(top["chance"], 6), *why)
        rows.append(known[key])
    columns = ["first", "chance", "reason", "reason_without"]
    f.loc[sure, columns] = pd.DataFrame(rows, index=f.index[sure], columns=columns)
    for name, column in (("new_decision", "reason"), ("decision_without", "reason_without")):
        f[name] = f.decision.where(~sure, np.where(f[column].fillna("") != "", RECOMMEND, REVIEW))
    advised = f.new_decision == RECOMMEND
    summary = {"experiment": "feedback_effect_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "today": shares(f, "decision"), "with_the_ratings": shares(f, "new_decision"), "without_the_condition": shares(f, "decision_without"),
               "attacks_only": {"today": shares(f[f.attack_cat != "Normal"], "decision"), "with_the_ratings": shares(f[f.attack_cat != "Normal"], "new_decision")},
               "by_reason": {r: shares(f[advised & (f.reason == r)], "new_decision") for r in ("ratings", "present")},
               "by_predicted_category": {c: {"flows": len(p), "recommended_today": int((p.decision == RECOMMEND).sum()), "recommended": int((p.new_decision == RECOMMEND).sum()),
                                             "really_attacks": float((p.attack_cat != "Normal")[p.new_decision == RECOMMEND].mean()) if (p.new_decision == RECOMMEND).any() else None}
                                         for c, p in f[f.predicted != "Normal"].groupby("predicted")},
               "recommended_today_but_not_any_more": int(((f.decision == RECOMMEND) & ~advised).sum()),
               "recommended_techniques": f["first"][advised].value_counts().to_dict()}
    (OUT / "effect.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    f[["official_test_id", "attack_cat", "predicted", "decision", "new_decision", "reason", "first", "chance", "ten"]].to_csv(OUT / "effect_per_flow.csv.gz", index=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    {"part": part, "sum": total}[sys.argv[1]](*sys.argv[2:])
