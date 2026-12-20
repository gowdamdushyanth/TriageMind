"""Puts saved results together for two synopsis requirements. Trains nothing and changes no earlier result.

  Section 24  one ablation table, A1 to A5, with every measure the synopsis lists
  Section 28  effect sizes for the main comparisons, and the spread over random seeds

  python scripts/build_synopsis_evidence_v1.py      -> results/synopsis_evidence_v1/{summary.json,ablation_table.csv,effect_sizes.csv}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/synopsis_evidence_v1"
SOURCES = {
    "ablation": "results/ablation_v8/run_001/summary.json",
    "ablation_hybrid": "results/ablation_v5/run_001/summary.json",
    "severity": "results/severity_settings_v1/summary.json",
    "severity_cases": "results/human_study_v1/severity_fresh150/per_case.csv",
    "relevance": "results/flow_mapping_confidence_v2/summary.json",
    "relevance_v3": "results/human_study_v1/relevance/run_20261212_193333/summary.json",
    "grounding": "results/human_study_v1/grounding/run_20261220_095937/summary.json",
    "grounding_conditions": "results/grounding_conditions_v1/summary.json",
    "generation": "results/generation_evaluation_v1/gemini_20261213_102830/summary.json",
    "app_classifier": "results/unsw_normal_share_v1/summary.json",
    "levels": "results/severity_model_v4/held_out_levels.csv",
    "typed_search": "results/example_search_splunk_v1/per_rule.csv",
    "folds": "results/unsw_grouped_three_model_v1/run_balanced/fold_metrics.csv",
    "seeds": "results/unsw_nb15_multiclass/random_forest_seed_results.csv",
    "procedure_queries": "results/attack_procedure_retrieval_v1/run_003_shared_module_parity/test_per_query_metrics.csv",
}


def read(name: str):
    path = ROOT / SOURCES[name]
    return pd.read_csv(path) if path.suffix == ".csv" else json.loads(path.read_text(encoding="utf-8"))


def rank_biserial(a, b) -> float:
    """Matched-pairs rank-biserial correlation: +1 when a is always higher, -1 when b is. Ties between a and b are dropped."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    ranks = rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for the difference between two shares (0.2 small, 0.5 medium, 0.8 large)."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def ablation_table() -> list[dict]:
    """None means the measure does not exist for that configuration; the reason is in NOTES."""
    run, hybrid, generation = read("ablation"), read("ablation_hybrid"), read("generation")["conditions"]
    severity, rates = read("severity")["settings"], read("grounding")["rates"]
    arms = run["arms"]
    f1 = arms["A1"]["classification"]["macro_f1"]
    semantic = read("relevance")["candidates"]["strict"]["v4"]["lower"]
    fused = read("relevance_v3")["strict_both_raters_ge_1"]["A5_hybrid_with_classifier_context"]
    a1 = arms["A1"]["latency_seconds"]["p50"]
    a2 = a1 + arms["A2"]["latency_seconds_representation"]["p50"]
    a3 = a2 + arms["A3"]["latency_seconds_retrieval"]["p50"]
    call = generation["rag"]["generation_latency_seconds_median"]

    def row(name, parts, *, retrieval=None, rate=None, fabricated=None, risk=None, offline, gemini=None, decisions=None):
        four = severity[risk]["four_levels"] if risk else None
        return {"configuration": name, "components": parts, "classification_macro_f1": f1,
                "severity_macro_f1_three_class": severity[risk]["three_levels"]["macro_f1"]["mean"] if risk else None,
                "severity_high_recall": four["recall_High"]["mean"] if four else None,
                "severity_critical_recall": four["recall_Critical"]["mean"] if four else None,
                **{k: retrieval[k] if retrieval else None for k in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr")},
                "grounded_claim_rate_percent": rates[rate]["grounded_claim_rate_percent"] if rate else None,
                "unsupported_action_rate_percent": rates[rate]["unsupported_action_rate_percent"] if rate else None,
                "fabricated_id_rate_percent": generation[fabricated]["fabricated_id"]["fabricated_id_rate_percent"] if fabricated else None,
                "offline_ms_per_flow": offline * 1000, "gemini_seconds_per_call": gemini, "decisions": decisions}

    return [
        row("A1", "Classifier only (two Random Forests and XGBoost, averaged)", offline=a1),
        row("A2", "A1 + contextual representation", offline=a2),
        row("A3", "A2 + Sentence-BERT retrieval", retrieval=semantic, offline=a3),
        row("A4", "A3 + Gemini explanation (RAG)", retrieval=semantic, rate="rag", fabricated="rag", offline=a3, gemini=call),
        row("A5 (as built)", "A4 + severity model + verifier + abstention, Sentence-BERT retrieval", retrieval=semantic, risk="v4",
            rate="complete_framework", fabricated="complete_framework", offline=arms["A5"]["latency_seconds_total"]["p50"], gemini=call,
            decisions=arms["A5"]["decision_distribution"]),
        row("A5 (synopsis)", "The same with hybrid retrieval and the starting severity settings", retrieval=fused, risk="initial",
            offline=hybrid["arms"]["A5"]["latency_seconds_total"]["p50"], decisions=hybrid["arms"]["A5"]["decision_distribution"]),
    ]


NOTES = [
    "Classification is the same in every row because every configuration uses the same classifier. The 913 flows are balanced over the ten traffic types and have no identical copy in training; on the full official test file the macro-F1 is 0.53.",
    "Severity comes from the 450 alerts rated by people. High and Critical are merged in the macro-F1. A5 (as built) is cross-validated: every alert is scored by a model trained without it. Only four alerts are Critical, so Critical recall says little.",
    "Retrieval comes from the 36 of 60 rated flows with a technique both reviewers called relevant. The ratings were made with the earlier classifier's cards. A technique that only the new cards bring up, and that nobody rated, counts as wrong. Only the top five were rated, so Recall@10 exists only for the ATT&CK procedure benchmark (hybrid 0.69).",
    "The Gemini run and its human ratings were made with the earlier classifier's cards (pipeline v3). The grounding rates of A5 (as built) rest on 11 answers.",
    "A5 (synopsis) was run offline only, so it has no grounding rates. Its time was measured with an earlier, slower version of the code and cannot be compared with the rows above.",
    "Offline times of A2 to A4 are sums of the median stage times.",
]


def effect_sizes() -> list[dict]:
    rows = []
    folds = read("folds").pivot(index="fold", columns="model", values="f1_macro")
    for first, second, text in (("random_forest", "decision_tree", "Random Forest minus Decision Tree"),
                                ("hist_gradient_boosting", "random_forest", "Gradient boosting minus Random Forest")):
        d = folds[first] - folds[second]
        # d / sd is corrected for five folds (Hedges); folds share training rows, so it overstates the certainty.
        rows.append({"comparison": text, "measure": "macro-F1, 5 grouped training folds, balanced class weights", "difference": d.mean(),
                     "effect_size_name": "standardised paired difference (Hedges)",
                     "effect_size": d.mean() / d.std(ddof=1) * (1 - 3 / (4 * (len(d) - 1) - 1)), "n": len(d)})
    test = read("app_classifier")["official_test"]["difference"]
    wins, losses = test["mcnemar"]["only_new_right"], test["mcnemar"]["only_old_right"]
    rows.append({"comparison": "The app's three averaged models minus its earlier Random Forest", "measure": "accuracy, official test flows",
                 "difference": test["accuracy"]["difference"], "effect_size_name": "matched odds ratio", "effect_size": wins / losses, "n": wins + losses})
    queries = read("procedure_queries").pivot(index="query_id", columns="method", values="reciprocal_rank")
    for other, text in (("semantic", "Hybrid minus Sentence-BERT"), ("bm25", "Hybrid minus BM25")):
        rows.append({"comparison": text, "measure": "reciprocal rank, ATT&CK procedure descriptions",
                     "difference": (queries["hybrid"] - queries[other]).mean(), "effect_size_name": "rank-biserial correlation",
                     "effect_size": rank_biserial(queries["hybrid"], queries[other]), "n": len(queries)})
    typed = 1 / read("typed_search").query("half == 'test'")[["form_B", "form_D", "form_H"]]
    for other, text in (("form_B", "Search with real attacks minus hybrid"), ("form_D", "Search with Sigma rules minus the search without them")):
        rows.append({"comparison": text, "measure": "reciprocal rank, Splunk's detection rules", "difference": (typed["form_H"] - typed[other]).mean(),
                     "effect_size_name": "rank-biserial correlation", "effect_size": rank_biserial(typed["form_H"], typed[other]), "n": len(typed)})
    flows = flow_reciprocal_ranks()
    if flows is not None:
        a, b = flows["A3_semantic_with_classifier_context"], flows["A5_hybrid_with_classifier_context"]
        rows.append({"comparison": "Sentence-BERT minus hybrid", "measure": "reciprocal rank, network flows rated by two reviewers",
                     "difference": float(np.mean(a) - np.mean(b)), "effect_size_name": "rank-biserial correlation",
                     "effect_size": rank_biserial(a, b), "n": len(a)})
    levels = read("levels")
    formula = levels["v3_as_the_app_had_it"] == levels["label"].replace({"Critical": "High"})
    learned = [levels[c] == levels["label"].replace({"Critical": "High"}) for c in levels if c.startswith("held_out_repeat")]
    only_learned, only_formula = (np.mean([(a & ~b).sum() for a, b in pairs]) for pairs in ([(x, formula) for x in learned], [(formula, x) for x in learned]))
    rows.append({"comparison": "Severity model minus the formula R(x)", "measure": "share of 450 rated alerts right, cross-validated",
                 "difference": np.mean([x.mean() for x in learned]) - formula.mean(), "effect_size_name": "matched odds ratio",
                 "effect_size": only_learned / only_formula, "n": int(round(only_learned + only_formula))})
    cases = read("severity_cases").replace({"High": "High+", "Critical": "High+"})
    right, start = cases["pred_v3"] == cases["label"], cases["pred_initial"] == cases["label"]
    rows.append({"comparison": "Learned weights of R(x) minus the starting settings", "measure": "share of 150 new alerts rated right",
                 "difference": right.mean() - start.mean(), "effect_size_name": "matched odds ratio",
                 "effect_size": (right & ~start).sum() / (start & ~right).sum(), "n": int((right != start).sum())})
    judged = read("grounding_conditions")
    for key, text in (("claims", "Grounded claims"), ("recommendations", "Supported actions")):
        rag, alone = judged[key]["rag"], judged[key]["llm_only"]
        rows.append({"comparison": f"{text}: RAG minus LLM-only", "measure": "share supported", "effect_size_name": "Cohen's h",
                     "difference": (rag["supported_percent"] - alone["supported_percent"]) / 100,
                     "effect_size": cohens_h(rag["supported_percent"] / 100, alone["supported_percent"] / 100), "n": rag["statements"] + alone["statements"]})
    return [{**r, "difference": float(r["difference"]), "effect_size": float(r["effect_size"])} for r in rows]


def flow_reciprocal_ranks() -> dict[str, list[float]] | None:
    """Per-flow reciprocal ranks behind the relevance study, from the local rating forms (not in git)."""
    from src.evaluation.flow_studies import _rankings_and_relevant, parse_relevance_form

    folder = ROOT / "data/human_study_v1/relevance"
    if not (folder / "PRIVATE_conditions.csv").is_file():
        return None

    def form(name):
        return pd.read_csv(folder / name, dtype=str, keep_default_na=False, encoding="utf-8-sig").to_dict("records")

    one, two = (parse_relevance_form(form(f"reviewer_{i}_relevance.csv"), f"reviewer {i}") for i in (1, 2))
    cases, relevant, rankings = _rankings_and_relevant(sorted(one), lambda k: one[k] >= 1 and two[k] >= 1, form("PRIVATE_conditions.csv"))
    result = {}
    for condition, by_case in rankings.items():
        result[condition] = [next((1 / (i + 1) for i, t in enumerate(by_case.get(c, [])) if t in relevant[c]), 0.0) for c in cases if relevant[c]]
        if not math.isclose(np.mean(result[condition]), read("relevance_v3")["strict_both_raters_ge_1"][condition]["mrr"]):
            raise ValueError(f"{condition}: the rating forms no longer give the saved MRR")
    return result


def main() -> None:
    table, effects = ablation_table(), effect_sizes()
    seeds = read("seeds").drop(columns="seed")
    summary = {"experiment": "synopsis_evidence_v1", "note": "Assembled from saved results; nothing was trained or rated here.",
               "ablation": table, "ablation_notes": NOTES, "effect_sizes": effects,
               "random_forest_seeds": {"seeds": len(seeds), "test": "official UNSW-NB15 test file",
                                       **{c: {"mean": seeds[c].mean(), "sd": seeds[c].std(ddof=1)} for c in seeds.columns}},
               "sources": SOURCES}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(table).to_csv(OUT / "ablation_table.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "effect_sizes.csv", index=False)
    print(pd.DataFrame(table).drop(columns=["components", "decisions"]).round(3).to_string())
    print(pd.DataFrame(effects).round(4).to_string())
    print(json.dumps(summary["random_forest_seeds"], indent=1))


if __name__ == "__main__":
    main()
