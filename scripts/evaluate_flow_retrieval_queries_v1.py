"""ATT&CK retrieval for network flows: evidence card vs. plain-language description.

Scored with the two reviewers' relevance ratings (data/human_study_v1/relevance).

Plan, fixed before the first run:
- Flows: the 60 attack flows of the relevance study, in study order.
- Conditions, top 5 each, all with the classifier's predicted category as context:
    card_hybrid       rated condition A5 (pipeline v1 default); must reproduce the rated list exactly
    card_semantic     rated condition A3; must reproduce the rated list exactly
    context_semantic  PRIMARY new condition: src/pipeline/flow_context.py description + Sentence-BERT
    context_hybrid    secondary: the same description with the hybrid BM25 + Sentence-BERT ranking
    context_semantic_without_category   diagnostic: the description without the category sentence
- Relevant: strict = both reviewers rated >= 1; lenient = either reviewer rated >= 1.
- Scored flows: those with at least one judged relevant technique, the same flows for every condition.
- Techniques the reviewers never judged: lower bound (count as not relevant), upper bound (count as
  relevant), condensed list (removed before scoring). The true value lies between the bounds.
- Pipeline default, decided by these rules only:
    1. card_semantic replaces card_hybrid: the reviewers already rated it better (paired test in the study).
    2. context_semantic replaces card_semantic only if its strict MRR lower bound is at least
       card_semantic's strict MRR. Otherwise card_semantic stays the default until the techniques the new
       description retrieves have been rated (supplementary form below).
    The secondary and diagnostic conditions are reported, never adopted on this data.
- Added after the first run (12 Dec 2026, run_20261212_225054), so post hoc: attack_context_semantic, the
  short v2 description (attack type, service, application activity; src/pipeline/flow_context.py). The first
  run showed v1's traffic sentences pulling flows towards denial-of-service techniques. v2 is reported with
  the same bounds and cannot become the default on this data, whatever its scores.
- --write-supplement-form writes a blank form with every unjudged (flow, technique) pair in the top 5 of
  context_semantic and attack_context_semantic. (Until the second run it covered context_semantic and
  context_hybrid; context_hybrid was dropped because its upper bounds were below context_semantic's, and
  attack_context_semantic, whose upper bounds were the highest, took its place.) When both reviewers return
  it, re-running this script merges their ratings and reports complete (no longer bounded) figures for those
  conditions. The rules above still apply: attack_context_semantic would need confirming on flows that did
  not shape it.

Usage:
    python scripts/evaluate_flow_retrieval_queries_v1.py [--write-supplement-form]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.agreement import cohen_kappa  # noqa: E402
from src.evaluation.flow_studies import (  # noqa: E402
    IncompleteAnnotationError,
    paired_reciprocal_rank_test,
    parse_relevance_form,
    read_csv,
)
from src.pipeline.flow_context import CONTEXT_V2_VERSION, CONTEXT_VERSION, describe_attack_context, describe_flow  # noqa: E402
from src.pipeline.flow_triage import STUDY_CONFIG, FlowTriagePipeline, format_flow_evidence_card  # noqa: E402
from src.retrieval.ranking import bounded_relevance_metrics  # noqa: E402

STUDY = ROOT / "data/human_study_v1/relevance"
SUPPLEMENT = ROOT / "data/human_study_v1/relevance_supplement_v1"
KEY = ROOT / "data/human_study_v1/severity/PRIVATE_key.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
OUT = ROOT / "results/flow_retrieval_queries_v1"
CORPUS = ROOT / "mitre/enterprise-attack.json"

TOP_K = 5
RATED = {"card_hybrid": "A5_hybrid_with_classifier_context", "card_semantic": "A3_semantic_with_classifier_context"}
CONDITIONS = {  # name: (query, method)
    "card_hybrid": ("card", "hybrid"),
    "card_semantic": ("card", "semantic"),
    "context_semantic": ("context", "semantic"),
    "context_hybrid": ("context", "hybrid"),
    "context_semantic_without_category": ("context_without_category", "semantic"),
    "attack_context_semantic": ("attack_context", "semantic"),
}
PRIMARY, INCUMBENT = "context_semantic", "card_semantic"
SUPPLEMENT_CONDITIONS = ("context_semantic", "attack_context_semantic")
RULES = {"strict": lambda a, b: a >= 1 and b >= 1, "lenient": lambda a, b: a >= 1 or b >= 1}
FORM_FIELDS = ["item_id", "case_id", "technique_id", "technique_name", "reviewer_id", "relevance", "comment"]
SEED = 20261212


def load_ratings() -> tuple[dict, dict, dict]:
    """Return (reviewer 1, reviewer 2, supplement status); supplement ratings are merged when both are complete."""
    r1 = parse_relevance_form(read_csv(STUDY / "reviewer_1_relevance.csv"), "reviewer 1")
    r2 = parse_relevance_form(read_csv(STUDY / "reviewer_2_relevance.csv"), "reviewer 2")
    status = {"status": "NOT_CREATED"}
    forms = [SUPPLEMENT / f"reviewer_{i}_relevance.csv" for i in (1, 2)]
    if all(f.exists() for f in forms):
        try:
            s1 = parse_relevance_form(read_csv(forms[0]), "supplement reviewer 1")
            s2 = parse_relevance_form(read_csv(forms[1]), "supplement reviewer 2")
        except IncompleteAnnotationError as error:
            status = {"status": "AWAITING_HUMAN_ANNOTATION", "detail": str(error)}
        else:
            if set(s1) != set(s2) or set(s1) & set(r1):
                raise ValueError("Supplement forms must cover the same items, none of them already rated.")
            keys = sorted(s1)
            status = {"status": "MERGED", "items": len(keys),
                      "kappa": cohen_kappa([str(s1[k]) for k in keys], [str(s2[k]) for k in keys], ("0", "1", "2"))}
            r1, r2 = {**r1, **s1}, {**r2, **s2}
    elif any(f.exists() for f in forms):
        status = {"status": "AWAITING_HUMAN_ANNOTATION", "detail": "only one reviewer form is present"}
    return r1, r2, status


def rankings_for_study() -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]], dict[str, str], list[str]]:
    key = pd.read_csv(KEY).set_index("case_id")
    cases = [row["case_id"] for row in read_csv(STUDY / "relevance_cases.csv")]
    rated = {}
    for row in read_csv(STUDY / "PRIVATE_conditions.csv"):
        rated.setdefault(row["condition"], {}).setdefault(row["case_id"], []).append((int(row["rank"]), row["technique_id"]))
    rated = {c: {case: [t for _, t in sorted(items)] for case, items in by_case.items()} for c, by_case in rated.items()}

    test = pd.read_csv(TEST, low_memory=False).set_index("id")
    pipeline = FlowTriagePipeline.from_defaults(config_path=STUDY_CONFIG)
    retriever = pipeline.retriever
    names = {t["id"]: t["name"] for t in retriever.techniques}
    rankings: dict[str, dict[str, list[str]]] = {c: {} for c in CONDITIONS}
    flows = []
    for case in cases:
        row = test.loc[int(key.loc[case, "official_test_id"])]
        frame = pipeline.validate_row(row.drop(["label", "attack_cat"]).to_dict())
        values = frame.iloc[0].to_dict()
        probs = pipeline.classifier.predict_proba(frame)[0]
        top = int(np.argmax(probs))
        predicted = pipeline.classes[top]
        p_attack = 1.0 - float(probs[pipeline.classes.index("Normal")])
        queries = {
            "card": "\n".join(format_flow_evidence_card(values, pipeline.feature_names, predicted, p_attack)),
            "context": describe_flow(values, predicted),
            "context_without_category": describe_flow(values, None),
            "attack_context": describe_attack_context(values, predicted),
        }
        for condition, (query, method) in CONDITIONS.items():
            rankings[condition][case] = [r["id"] for r in retriever.retrieve(queries[query], top_k=TOP_K, method=method)]
        flows.append({"case_id": case, "dataset_category": row["attack_cat"], "predicted": predicted,
                      "classifier_confidence": float(probs[top]), "context_query": queries["context"]})
    for condition, study_condition in RATED.items():
        differing = [c for c in cases if rankings[condition][c] != rated[study_condition][c]]
        if differing:
            raise RuntimeError(f"{condition} does not reproduce the rated {study_condition} lists for {len(differing)} flows; "
                               "the retriever, model or corpus has changed since the study.")
    return pd.DataFrame(flows), rankings, names, cases


def reciprocal_ranks(ranking_by_case: dict[str, list[str]], relevant: dict[str, set], judged: dict[str, set],
                     cases: list[str], unjudged_relevant: bool) -> list[float]:
    values = []
    for case in cases:
        ranking = ranking_by_case[case]
        good = relevant[case] | ((set(ranking) - judged[case]) if unjudged_relevant else set())
        first = next((i for i, t in enumerate(ranking) if t in good), None)
        values.append(0.0 if first is None else 1.0 / (first + 1))
    return values


def clean_definition(text: str) -> str:
    text = re.sub(r"\(Citation:[^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"</?code>", "`", text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def write_supplement(pairs: list[tuple[str, str]], names: dict[str, str]) -> dict:
    if SUPPLEMENT.exists():
        raise FileExistsError(f"Refusing to overwrite {SUPPLEMENT}")
    rng = random.Random(SEED)
    pairs = sorted(pairs)
    rng.shuffle(pairs)
    rows = [{"item_id": f"SUP-{i + 1:05d}", "case_id": c, "technique_id": t, "technique_name": names[t],
             "reviewer_id": "", "relevance": "", "comment": ""} for i, (c, t) in enumerate(pairs)]
    SUPPLEMENT.mkdir(parents=True)
    for reviewer in (1, 2):
        with (SUPPLEMENT / f"reviewer_{reviewer}_relevance.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FORM_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    (SUPPLEMENT / "relevance_cases.csv").write_bytes((STUDY / "relevance_cases.csv").read_bytes())
    bundle = json.loads(CORPUS.read_text(encoding="utf-8"))
    wanted = sorted({t for _, t in pairs})
    texts = {}
    for obj in bundle["objects"]:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id") in wanted:
                texts.setdefault(ref["external_id"], (obj.get("name", ""), obj.get("description", ""), ref.get("url", "")))
    lines = ["# ATT&CK technique definitions for the supplementary relevance form", "",
             f"Official MITRE ATT&CK Enterprise text for the {len(wanted)} techniques in this form, copied from the "
             "project's local ATT&CK file (`mitre/enterprise-attack.json`). Citation markers and link targets were "
             "removed; the wording is otherwise unchanged.", "",
             "Rate each row exactly as in the first relevance form (same 0/1/2 scale and the same instructions): does "
             "the technique plausibly describe what this flow shows? The sheet contains no ratings and says nothing "
             "about which system suggested a technique.", ""]
    for tid in wanted:
        name, description, url = texts[tid]
        lines += [f"## {tid} {name}", "", clean_definition(description), "", f"Source: {url}", ""]
    (SUPPLEMENT / "TECHNIQUE_DEFINITIONS.md").write_text("\n".join(lines), encoding="utf-8")
    return {"items": len(rows), "techniques": len(wanted), "folder": str(SUPPLEMENT.relative_to(ROOT))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-supplement-form", action="store_true")
    args = parser.parse_args()

    r1, r2, supplement = load_ratings()
    flows, rankings, names, cases = rankings_for_study()
    judged = {c: set() for c in cases}
    for case, tid in r1:
        judged[case].add(tid)
    summary = {"context_versions": [CONTEXT_VERSION, CONTEXT_V2_VERSION], "flows": len(cases), "top_k": TOP_K, "supplement": supplement,
               "conditions": {c: {"query": q, "method": m} for c, (q, m) in CONDITIONS.items()},
               "rated_conditions_reproduced": True, "results": {}, "paired_tests": {}}
    per_flow = flows.copy()
    for condition in CONDITIONS:
        per_flow[f"{condition}_top5"] = [";".join(rankings[condition][c]) for c in cases]
    for rule, relevant_if in RULES.items():
        relevant = {c: {t for t in judged[c] if relevant_if(r1[(c, t)], r2[(c, t)])} for c in cases}
        scored = [c for c in cases if relevant[c]]
        summary["results"][rule] = {}
        for condition in CONDITIONS:
            metrics = bounded_relevance_metrics([rankings[condition][c] for c in cases], [relevant[c] for c in cases],
                                                [judged[c] for c in cases])
            top1 = [rankings[condition][c][0] for c in cases]
            metrics["distinct_top1_techniques"] = len(set(top1))
            metrics["most_common_top1"] = pd.Series(top1).value_counts().head(5).to_dict()
            summary["results"][rule][condition] = metrics
            for bound, unjudged_relevant in (("lower", False), ("upper", True)):
                per_flow[f"{condition}_{rule}_rr_{bound}"] = reciprocal_ranks(
                    rankings[condition], relevant, judged, cases, unjudged_relevant)
        incumbent = reciprocal_ranks(rankings[INCUMBENT], relevant, judged, scored, False)
        summary["paired_tests"][rule] = {
            f"{PRIMARY} ({bound} bound) minus {INCUMBENT}": paired_reciprocal_rank_test(
                reciprocal_ranks(rankings[PRIMARY], relevant, judged, scored, unjudged_relevant), incumbent)
            for bound, unjudged_relevant in (("lower", False), ("upper", True))}
        by_category = per_flow[per_flow.case_id.isin(scored)].groupby("dataset_category")
        summary["results"][rule]["by_dataset_category_lower_bound_mrr"] = {
            cat: {condition: round(float(g[f"{condition}_{rule}_rr_lower"].mean()), 3) for condition in CONDITIONS}
            | {"flows": int(len(g))} for cat, g in by_category}

    strict = summary["results"]["strict"]
    primary_lower = strict[PRIMARY]["lower"]["mrr"]
    incumbent_mrr = strict[INCUMBENT]["lower"]["mrr"]
    adopted = PRIMARY if primary_lower >= incumbent_mrr else INCUMBENT
    summary["decision"] = {
        "rule": f"{PRIMARY} is adopted only if its strict MRR lower bound >= {INCUMBENT} strict MRR; "
                f"{INCUMBENT} replaces card_hybrid in any case (reviewers rated it better).",
        f"{PRIMARY}_strict_mrr_lower_bound": primary_lower,
        f"{INCUMBENT}_strict_mrr": incumbent_mrr,
        "pipeline_default": adopted,
    }
    unjudged = sorted({(c, t) for cond in SUPPLEMENT_CONDITIONS for c in cases for t in rankings[cond][c] if t not in judged[c]})
    summary["unjudged_pairs_in_supplement_conditions"] = len(unjudged)
    if args.write_supplement_form:
        summary["supplement_form"] = write_supplement(unjudged, names)

    out = OUT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    per_flow.to_csv(out / "per_flow.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for rule in RULES:
        print(f"\n{rule}: MRR lower / condensed / upper, judged@5, distinct top-1")
        for condition in CONDITIONS:
            m = summary["results"][rule][condition]
            print(f"  {condition:36s} {m['lower']['mrr']:.3f} / {m['condensed']['mrr']:.3f} / {m['upper']['mrr']:.3f}"
                  f"   judged@5 {m['judged_at_k']['judged_at_5']:.2f}   distinct top-1 {m['distinct_top1_techniques']}")
    print("\ndecision:", json.dumps(summary["decision"], indent=2))
    print("unjudged pairs in", SUPPLEMENT_CONDITIONS, ":", len(unjudged))
    print("written to", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
