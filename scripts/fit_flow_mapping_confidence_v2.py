"""Mapping confidence C(x) for pipeline v4, and whether v4's ATT&CK candidates are still good (20 Dec 2026)

Pipeline v4 has a new classifier. Its category and attack probability stand in the evidence card that Sentence-BERT searches
with, so some candidates change. Nothing is rated again: the two reviewers' ratings of the 60 relevance-study flows are used.

Plan
  Candidates  the five closest techniques with v4's card against v3's card, the list the reviewers rated completely.
              Relevant, strict = both reviewers rated >= 1; lenient = either did. Techniques that nobody rated count once
              as wrong (lower bound) and once as right (upper bound).
  C(x)        the model, features, label and threshold rule of fit_flow_mapping_confidence_v1.py, on v4's first candidates.
              Flows whose first candidate nobody rated are left out. Performance by leave-one-out.
  Reading     v4's cards are kept if the lower bound of the strict mean reciprocal rank is at least v3's.

Usage: python scripts/fit_flow_mapping_confidence_v2.py [--version v5] [--rebuild]
       -> models/flow_mapping_confidence_v2/, results/flow_mapping_confidence_v2/
       --version v5 (21 Dec 2026) runs the same plan for pipeline v5, whose classifier has balanced categories:
       -> models/flow_mapping_confidence_v3/, results/flow_mapping_confidence_v3/. Read "v5" for "v4" above.
       --rebuild fits the model again from the saved per_flow.csv and checks it against the saved results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_flow_retrieval_queries_v1 as study  # noqa: E402
import fit_flow_mapping_confidence_v1 as first  # noqa: E402
from src.evaluation.flow_studies import paired_reciprocal_rank_test, parse_relevance_form, read_csv  # noqa: E402
from src.pipeline.flow_triage import STUDY_CONFIG, FlowTriagePipeline, format_flow_evidence_card, load_pipeline_config  # noqa: E402
from src.retrieval.mapping_confidence import SEMANTIC_FEATURE_NAMES, semantic_mapping_features  # noqa: E402
from src.retrieval.ranking import bounded_relevance_metrics  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

NAME = "v5" if "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "v5" else "v4"
CONFIG = ROOT / f"configs/flow_pipeline_{NAME}.json"
FOLDER = {"v4": "flow_mapping_confidence_v2", "v5": "flow_mapping_confidence_v3"}[NAME]
MODEL, OUT = ROOT / "models" / FOLDER, ROOT / "results" / FOLDER


def fit_confidence(data: pd.DataFrame, corpus_version: str) -> tuple[object, dict, pd.DataFrame]:
    """The model, its description and the leave-one-out result for every flow whose first candidate was rated."""
    fit = data[data["top1_rated"]].copy()
    X, y = fit[SEMANTIC_FEATURE_NAMES].to_numpy(float), fit["relevant_strict"].to_numpy(int)
    chance, accepted, cut = np.zeros(len(y)), np.zeros(len(y), bool), np.zeros(len(y))
    for i in range(len(y)):
        rest = np.arange(len(y)) != i
        model = first.new_model().fit(X[rest], y[rest])
        cut[i] = first.choose_tau(model.predict_proba(X[rest])[:, 1], y[rest])
        chance[i] = model.predict_proba(X[i:i + 1])[0, 1]
        accepted[i] = chance[i] >= cut[i]
    fit["loo_probability"], fit["loo_tau"], fit["loo_accepted"] = chance, cut, accepted
    final = first.new_model().fit(X, y)
    tau = first.choose_tau(final.predict_proba(X)[:, 1], y)
    usable = np.isfinite(cut)
    metadata = {
        "status": f"PILOT: fitted on the {len(y)} of 60 human-rated network flows whose first candidate was rated; leave-one-out estimates below",
        "definition": "C(x) = P(semantic top-1 ATT&CK technique for the flow evidence card is relevant | retrieval features)",
        "pipeline": f"flow_triage_{NAME}", "retrieval_method": "semantic", "feature_names": SEMANTIC_FEATURE_NAMES,
        "model": "StandardScaler + LogisticRegression (scikit-learn defaults, max_iter 1000)",
        "coefficients_standardised": dict(zip(SEMANTIC_FEATURE_NAMES, final[-1].coef_[0].tolist())),
        "tau_map": tau if np.isfinite(tau) else 1.01,
        "tau_selection": f"lowest threshold with accepted top-1 precision >= {first.TARGET_PRECISION} on the {len(y)} flows",
        "label": "top-1 rated relevant (>= 1) by both reviewers (strict)", "flows": len(y), "base_rate_top1_relevant": float(y.mean()),
        "leave_one_out": {"auc": float(roc_auc_score(y, chance)), "brier": float(np.mean((chance - y) ** 2)),
                          "operating_point": first.operating_point(accepted, y.astype(bool)),
                          "tau_range": [float(cut[usable].min()), float(cut[usable].max())] if usable.any() else None,
                          "folds_without_feasible_tau": int((~usable).sum())},
        "in_sample_operating_point_optimistic": first.operating_point(final.predict_proba(X)[:, 1] >= tau, y.astype(bool)),
        "corpus_version": corpus_version, "built_by": "scripts/fit_flow_mapping_confidence_v2.py"}
    return final, metadata, fit


def save(model, metadata: dict) -> None:
    MODEL.mkdir(parents=True)
    joblib.dump(model, MODEL / "calibrator.joblib")
    metadata["artifact_sha256"] = hashlib.sha256((MODEL / "calibrator.joblib").read_bytes()).hexdigest()
    (MODEL / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def rebuild() -> None:
    saved = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["mapping_confidence"]
    model, metadata, _ = fit_confidence(pd.read_csv(OUT / "per_flow.csv"), saved["corpus_version"])
    if abs(saved["tau_map"] - metadata["tau_map"]) > 1e-6 or saved["leave_one_out"]["operating_point"] != metadata["leave_one_out"]["operating_point"]:
        raise SystemExit("The rebuilt model differs from the saved results.")
    save(model, metadata)
    print(f"mapping confidence: fitted on {metadata['flows']} rated flows, threshold {metadata['tau_map']:.6f} as saved")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--version", choices=("v4", "v5"), default="v4")
    again = parser.parse_args().rebuild
    if MODEL.exists() or (OUT.exists() and not again):
        raise SystemExit("Already fitted.")
    if again:
        return rebuild()
    r1, r2 = (parse_relevance_form(read_csv(study.STUDY / f"reviewer_{i}_relevance.csv"), f"reviewer {i}") for i in (1, 2))
    key = pd.read_csv(study.KEY).set_index("case_id")
    cases = [row["case_id"] for row in read_csv(study.STUDY / "relevance_cases.csv")]
    judged = {c: {t for case, t in r1 if case == c} for c in cases}
    test = pd.read_csv(study.TEST, low_memory=False).set_index("id")
    retriever = MitreRetriever()
    ids = [t["id"] for t in retriever.techniques]
    lists: dict[str, dict[str, list[str]]] = {"v3": {}, NAME: {}}
    rows = []
    for name, config in (("v3", load_pipeline_config(STUDY_CONFIG)), (NAME, load_pipeline_config(CONFIG))):
        pipeline = FlowTriagePipeline({k: v for k, v in config.items() if k != "mapping_confidence_dir"}, retriever=retriever)
        for case in cases:
            record = test.loc[int(key.loc[case, "official_test_id"])]
            frame = pipeline.validate_row(record.drop(["label", "attack_cat"]).to_dict())
            p = pipeline.classifier.predict_proba(frame)[0]
            predicted = pipeline.classes[int(np.argmax(p))]
            card = "\n".join(format_flow_evidence_card(frame.iloc[0].to_dict(), pipeline.feature_names, predicted,
                                                       min(1.0, max(0.0, 1.0 - float(p[pipeline.classes.index("Normal")])))))
            lists[name][case] = [r["id"] for r in retriever.retrieve(card, top_k=5, method="semantic")]
            if name == NAME:
                features, top = semantic_mapping_features(retriever._semantic_scores(card))
                if ids[top] != lists[name][case][0]:
                    raise RuntimeError(f"{case}: the features do not describe the first candidate")
                rated = ids[top] in judged[case]
                rows.append({"case_id": case, "dataset_category": record["attack_cat"], "predicted": predicted, "top1": ids[top],
                             **dict(zip(SEMANTIC_FEATURE_NAMES, features)), "top1_rated": rated,
                             "relevant_strict": int(rated and r1[case, ids[top]] >= 1 and r2[case, ids[top]] >= 1)})
    ranking = {"flows_whose_top_five_change": sum(lists["v3"][c] != lists[NAME][c] for c in cases),
               "flows_whose_first_candidate_changes": sum(lists["v3"][c][0] != lists[NAME][c][0] for c in cases),
               "pairs_nobody_rated": sum(t not in judged[c] for c in cases for t in lists[NAME][c])}
    for rule, agreed in study.RULES.items():
        relevant = {c: {t for t in judged[c] if agreed(r1[(c, t)], r2[(c, t)])} for c in cases}
        scored = [c for c in cases if relevant[c]]
        before = study.reciprocal_ranks(lists["v3"], relevant, judged, scored, False)
        ranking[rule] = {"flows_scored": len(scored),
                         **{n: bounded_relevance_metrics([by[c] for c in cases], [relevant[c] for c in cases], [judged[c] for c in cases]) for n, by in lists.items()},
                         f"{NAME}_minus_v3": {bound: paired_reciprocal_rank_test(study.reciprocal_ranks(lists[NAME], relevant, judged, scored, unjudged), before)
                                         for bound, unjudged in (("lower", False), ("upper", True))}}
    ranking["kept_by_the_rule"] = ranking["strict"][NAME]["lower"]["mrr"] >= ranking["strict"]["v3"]["lower"]["mrr"]

    data = pd.DataFrame(rows)
    final, metadata, fit = fit_confidence(data, retriever.corpus_version)
    save(final, metadata)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": FOLDER, "plan": __doc__, "candidates": ranking,
                                                  "mapping_confidence": metadata}, indent=2, default=float), encoding="utf-8")
    data.merge(fit[["case_id", "loo_probability", "loo_tau", "loo_accepted"]], on="case_id", how="left").assign(
        **{f"{n}_top5": ["|".join(by[c]) for c in cases] for n, by in lists.items()}).to_csv(OUT / "per_flow.csv", index=False)
    print(json.dumps({"candidates": {k: v for k, v in ranking.items() if not isinstance(v, dict)},
                      "mrr": {r: {n: {b: round(ranking[r][n][b]["mrr"], 3) for b in ("lower", "upper")} for n in lists} for r in study.RULES},
                      "top_five": {r: {n: {b: round(ranking[r][n][b]["recall_at_5"], 3) for b in ("lower", "upper")} for n in lists} for r in study.RULES},
                      **{k: metadata[k] for k in ("flows", "tau_map", "base_rate_top1_relevant", "leave_one_out", "in_sample_operating_point_optimistic")}}, indent=1, default=float))


if __name__ == "__main__":
    main()
