"""Does the classifier's output help the ATT&CK step? (20 Dec 2026)

The app joins the two parts: the classifier's predicted category and attack probability are written into the evidence
card, and Sentence-BERT searches ATT&CK with that card. This script removes those two lines and searches again.

Design, written before any result of this script was seen
  Flows       the 60 attack flows of the relevance study, with the two reviewers' ratings (nothing is rated again).
  With        the app's card and ranking. The reviewers rated this list completely.
  Without     the same card without the two classifier lines, same ranking method.
  Relevant    strict = both reviewers rated >= 1; lenient = either did. Flows with no relevant technique are left out.
  Not judged  "without" may bring up techniques nobody rated. They are counted once as wrong (lower bound) and once as
              right (upper bound); the truth lies between.
  Reading     the classifier helps if "with" beats even the upper bound of "without", with a 95% interval above zero.
              If it beats only the lower bound, the answer is open until the unrated techniques are rated.
  Limit       the reviewers' cards showed the dataset's own attack category, so a technique that suits the category is
              likely to be rated relevant. The gain is partly the category itself, which is what the classifier adds.
              Flows the classifier got right and wrong are therefore also reported apart.

Added after the first run
  Worst case  the 24 flows with no relevant technique were left out, but "without" could have found one there that nobody
              rated. This check keeps all 60 flows, gives "with" zero on those 24, and counts every unrated technique of
              "without" as right.
  Use         how often Gemini's saved RAG answers rely on the two classifier lines, and how often the reviewers judged
              those statements supported. This shows that the explanation uses the classifier, not that it is better for it.

Usage: python scripts/evaluate_classifier_context_v1.py    -> results/classifier_context_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_grounding_conditions_v1 as grounding  # noqa: E402
import evaluate_flow_retrieval_queries_v1 as study  # noqa: E402
from src.evaluation.flow_studies import paired_reciprocal_rank_test, parse_relevance_form, read_csv  # noqa: E402
from src.pipeline.flow_triage import STUDY_CONFIG, FlowTriagePipeline  # noqa: E402
from src.retrieval.ranking import bounded_relevance_metrics  # noqa: E402

OUT = ROOT / "results/classifier_context_v1"
CLASSIFIER_LINES = {"LOG-L000002", "LOG-L000003"}  # predicted attack category, attack probability


def summarise(cases, rankings, judged, relevant) -> dict:
    scored = [c for c in cases if relevant[c]]
    result = {"flows_scored": len(scored)}
    for name, ranking in rankings.items():
        result[name] = bounded_relevance_metrics([ranking[c] for c in cases], [relevant[c] for c in cases], [judged[c] for c in cases])
    with_ = study.reciprocal_ranks(rankings["with_classifier"], relevant, judged, scored, False)
    result["mrr_with_minus_without"] = {
        bound: paired_reciprocal_rank_test(with_, study.reciprocal_ranks(rankings["without_classifier"], relevant, judged, scored, unjudged))
        for bound, unjudged in (("without_lower_bound", False), ("without_upper_bound", True))}
    return result


def use_in_explanations() -> dict:
    """Statements of the 60 judged RAG answers that cite a classifier line of the evidence card."""
    read = lambda name: pd.read_csv(grounding.FOLDER / name, keep_default_na=False)  # noqa: E731
    one = read("reviewer_1_claims.csv")
    final = grounding.final_judgements(one, read("reviewer_2_claims.csv"), read("adjudication.csv"))
    rows = one.merge(read("PRIVATE_conditions.csv")[["item_id", "condition"]], on="item_id")
    rows = rows[rows["condition"] == "rag"]
    cites = rows["cited_refs"].map(lambda refs: bool(CLASSIFIER_LINES & set(refs.split("|"))))
    supported = rows["item_id"].map(final) == "yes"
    return {"answers": int(rows["case_id"].nunique()), "answers_citing_the_classifier": int(rows.loc[cites, "case_id"].nunique()),
            "statements": len(rows), "statements_citing_the_classifier": int(cites.sum()),
            "of_those_supported": int((cites & supported).sum())}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    r1, r2 = (parse_relevance_form(read_csv(study.STUDY / f"reviewer_{i}_relevance.csv"), f"reviewer {i}") for i in (1, 2))
    key = pd.read_csv(study.KEY).set_index("case_id")
    rated: dict[str, list] = {}
    for row in read_csv(study.STUDY / "PRIVATE_conditions.csv"):
        if row["condition"] == study.RATED["card_semantic"]:
            rated.setdefault(row["case_id"], []).append((int(row["rank"]), row["technique_id"]))
    cases = [row["case_id"] for row in read_csv(study.STUDY / "relevance_cases.csv")]
    judged = {c: {t for case, t in r1 if case == c} for c in cases}
    test = pd.read_csv(study.TEST, low_memory=False).set_index("id")
    pipeline = FlowTriagePipeline.from_defaults(config_path=STUDY_CONFIG)
    rankings, right, rows = {"with_classifier": {}, "without_classifier": {}}, {}, []
    for case in cases:
        record = test.loc[int(key.loc[case, "official_test_id"])]
        flow = record.drop(["label", "attack_cat"]).to_dict()
        for name, joined in (("with_classifier", True), ("without_classifier", False)):
            report = pipeline.triage(flow, flow_id=case, include_classifier_in_query=joined)
            rankings[name][case] = [c["technique_id"] for c in report["mitre_candidates"]]
        if rankings["with_classifier"][case] != [t for _, t in sorted(rated[case])]:
            raise RuntimeError(f"{case}: the app's list is not the one the reviewers rated")
        predicted = report["attack_category"]["predicted"]
        right[case] = predicted == record["attack_cat"]
        rows.append({"case_id": case, "dataset_category": record["attack_cat"], "predicted": predicted,
                     **{name: ";".join(by_case[case]) for name, by_case in rankings.items()}})
    summary = {"experiment": "classifier_context_v1", "design": __doc__, "flows": len(cases),
               "flows_classified_correctly": sum(right.values()),
               "flows_whose_top5_changes": sum(rankings["with_classifier"][c] != rankings["without_classifier"][c] for c in cases),
               "unjudged_pairs_without_classifier": sum(t not in judged[c] for c in cases for t in rankings["without_classifier"][c]),
               "results": {}}
    for rule, test_ in study.RULES.items():
        relevant = {c: {t for t in judged[c] if test_(r1[(c, t)], r2[(c, t)])} for c in cases}
        summary["results"][rule] = {"all": summarise(cases, rankings, judged, relevant)}
        for name, group in (("classified_correctly", [c for c in cases if right[c]]), ("misclassified", [c for c in cases if not right[c]])):
            if sum(bool(relevant[c]) for c in group) >= 5:
                summary["results"][rule][name] = summarise(group, rankings, judged, relevant)
        everywhere = [study.reciprocal_ranks(rankings[name], relevant, judged, cases, unjudged)
                      for name, unjudged in (("with_classifier", False), ("without_classifier", True))]
        summary["results"][rule]["all"]["worst_case_all_60_flows"] = {
            "mrr_with": sum(everywhere[0]) / len(cases), "mrr_without": sum(everywhere[1]) / len(cases),
            "with_minus_without": paired_reciprocal_rank_test(*everywhere)}
    summary["use_in_explanations"] = use_in_explanations()
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT / "per_flow.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print({k: v for k, v in summary.items() if k not in ("design", "results")})
    print(summary["use_in_explanations"])
    for rule, groups in summary["results"].items():
        print(rule, "worst case", groups["all"]["worst_case_all_60_flows"])
        for group, block in groups.items():
            print(rule, group, "flows", block["flows_scored"])
            for name in rankings:
                print("  ", name, {b: {k: round(v, 3) for k, v in block[name][b].items() if isinstance(v, float)} for b in ("lower", "upper", "judged_at_k")})
            for bound, t in block["mrr_with_minus_without"].items():
                print("   difference vs", bound, t)


if __name__ == "__main__":
    main()
