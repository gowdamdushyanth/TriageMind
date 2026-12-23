"""Does the evidence-card search find better ATT&CK techniques than a fixed list per attack category? (22 Dec 2026)

Asked by the project guide: compare Sentence-BERT with a category-to-ATT&CK mapping baseline. Nothing is chosen or changed.

Data       the relevance study (data/human_study_v1/relevance and its supplement): 60 attack flows, two reviewers, relevance
           0/1/2 per (flow, technique); relevant = strict (both >= 1) or lenient (either >= 1); flows with at least one
           judged relevant technique are scored (36 strict). The pipeline of the study (configs/flow_pipeline_v3.json) gives
           the predicted category, as when the flows were rated; the rated lists must be reproduced exactly.
Conditions, top 5 each
  card_semantic          the app's search: Sentence-BERT over the evidence card (rated condition A3)
  category_description   a fixed list per predicted category, as a rule table would give: Sentence-BERT over one sentence that
                         describes the category, following the data set's paper (Moustafa and Slay 2015). Every flow of a
                         category gets the same five techniques.
  category_from_ratings  a fixed list per predicted category learned from the ratings themselves, leave-one-flow-out: the
                         techniques judged relevant most often for the OTHER flows of the same predicted category (ties: most
                         often relevant for all other flows, then the identifier). The best case for a category table.
  card_hybrid            the hybrid search of pipeline v1 (rated condition A5), for reference
Unjudged techniques: lower bound (not relevant) and upper bound (relevant), as in evaluate_flow_retrieval_queries_v1.py.
Paired test of the reciprocal ranks (card_semantic minus each baseline), both bounds of the baseline.

Usage: python scripts/evaluate_attack_mapping_baselines_v1.py   -> results/attack_mapping_baselines_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_flow_retrieval_queries_v1 as q  # noqa: E402
from src.evaluation.flow_studies import paired_reciprocal_rank_test  # noqa: E402
from src.retrieval.ranking import bounded_relevance_metrics  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

OUT = ROOT / "results/attack_mapping_baselines_v1"
DESCRIPTIONS = {  # one sentence per category, after the attack descriptions of Moustafa and Slay (2015)
    "Analysis": "port scans, spam and penetration through HTML files",
    "Backdoor": "bypassing the security of a system stealthily to gain access to a computer or its data",
    "DoS": "making a server or a network resource unavailable to its users by interrupting or suspending its services",
    "Exploits": "using a known vulnerability of an operating system or a piece of software to attack it",
    "Fuzzers": "feeding a program or a network randomly generated data to make it crash or stop",
    "Generic": "an attack against block ciphers that works whatever the structure of the cipher",
    "Normal": "ordinary network traffic without an attack",
    "Reconnaissance": "attacks that gather information about hosts and networks",
    "Shellcode": "a small piece of code used as the payload when a software vulnerability is exploited",
    "Worms": "malicious code that copies itself to spread to other computers over the network",
}
SHOWN = ("card_semantic", "category_description", "category_from_ratings", "card_hybrid")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    r1, r2, supplement = q.load_ratings()
    flows, rankings, names, cases = q.rankings_for_study()
    predicted = dict(zip(flows["case_id"], flows["predicted"]))
    judged = {c: set() for c in cases}
    for case, technique in r1:
        judged[case].add(technique)

    retriever = MitreRetriever()
    fixed = {category: [r["id"] for r in retriever.retrieve(f"Network attack category {category}: {text}.", top_k=q.TOP_K, method="semantic")]
             for category, text in DESCRIPTIONS.items()}
    rankings["category_description"] = {c: fixed[predicted[c]] for c in cases}

    summary = {"experiment": "attack_mapping_baselines_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "flows": len(cases), "supplement": supplement, "fixed_lists": fixed,
               "predicted_categories": dict(Counter(predicted.values())), "results": {}, "paired_tests": {}}
    for rule, relevant_if in q.RULES.items():
        relevant = {c: {t for t in judged[c] if relevant_if(r1[(c, t)], r2[(c, t)])} for c in cases}
        learned = {}
        for case in cases:
            others = [o for o in cases if o != case]
            same = Counter(t for o in others if predicted[o] == predicted[case] for t in relevant[o])
            everywhere = Counter(t for o in others for t in relevant[o])
            learned[case] = sorted(everywhere, key=lambda t: (-same[t], -everywhere[t], t))[: q.TOP_K]
        rankings[f"category_from_ratings_{rule}"] = learned
        scored = [c for c in cases if relevant[c]]
        summary["results"][rule] = {"scored_flows": len(scored)}
        for condition in SHOWN:
            ranked = rankings[f"category_from_ratings_{rule}" if condition == "category_from_ratings" else condition]
            metrics = bounded_relevance_metrics([ranked[c] for c in cases], [relevant[c] for c in cases], [judged[c] for c in cases])
            metrics["distinct_techniques_in_top5"] = len({t for c in cases for t in ranked[c]})
            summary["results"][rule][condition] = metrics
        own = q.reciprocal_ranks(rankings["card_semantic"], relevant, judged, scored, False)
        summary["paired_tests"][rule] = {
            f"card_semantic minus {condition} ({bound} bound)": paired_reciprocal_rank_test(
                own, q.reciprocal_ranks(rankings[f"category_from_ratings_{rule}" if condition == "category_from_ratings" else condition],
                                        relevant, judged, scored, unjudged))
            for condition in ("category_description", "category_from_ratings") for bound, unjudged in (("lower", False), ("upper", True))}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for rule in q.RULES:
        print(f"\n{rule}: MRR lower / upper, Recall@5 lower / upper, distinct techniques")
        for condition in SHOWN:
            m = summary["results"][rule][condition]
            print(f"  {condition:24s} {m['lower']['mrr']:.3f} / {m['upper']['mrr']:.3f}   {m['lower']['recall_at_5']:.3f} / "
                  f"{m['upper']['recall_at_5']:.3f}   {m['distinct_techniques_in_top5']}")
        print(json.dumps(summary["paired_tests"][rule], indent=1, default=float))
    print(json.dumps(fixed, indent=1))


if __name__ == "__main__":
    main()
