"""How much work does the framework leave to analysts on the whole official test file? (22 Dec 2026)

Asked by the project guide: the false dismissal rate, the accuracy of the automatic decisions, the analyst workload, and why
the classifier defers 16% of the flows while 652 of the 913 ablation flows (71%) went to an analyst.

Nothing is chosen or changed here. The app's pipeline (configs/flow_pipeline_v5.json) is applied to all 82,332 flows of the
official test file, in batches but with the app's own steps and models:
  classifier   one call for all flows
  severity     R(x) and the level learned from people's ratings, for every flow
  ATT&CK       for every flow the classifier does not call Normal: its evidence card, the Sentence-BERT ranking, the top five,
               the identifier check and C(x); one encoding per distinct card
  decision     the app's rule: review if confidence < tau; "No attack indicated" if Normal; review if no verified candidate or
               C(x) < tau_map; otherwise a recommendation
  check        the batch answers are compared with the per-flow pipeline's answers saved for the 913 ablation flows
               (results/ablation_v9/run_001/per_flow_outputs.csv)
Measures
  workload            share of flows sent to an analyst, by reason: category uncertain (classifier) or technique uncertain (C(x))
  false dismissal     attacks closed automatically as "No attack indicated": share of all attacks, and share of those closures
  automatic accuracy  closures that are really normal traffic; recommendations that are really attacks, and of the right category
  trade-off           the same for other values of tau (0.30 to 0.95) and of tau_map (0.20 to 0.80), the other one fixed
  explanation         the same measures on the 913 ablation flows: at most 100 per category, values not seen in training, so rare
                      and inseparable categories weigh as much as normal traffic

Usage: python scripts/evaluate_analyst_workload_v1.py   -> results/analyst_workload_v1/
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
sys.path.insert(0, str(ROOT))
from src.model_file import load_recorded_model  # noqa: E402
from src.pipeline.flow_triage import (ABSTENTION_MESSAGE, DECISION_NO_ATTACK, DECISION_RECOMMEND, FlowTriagePipeline,  # noqa: E402
                                      format_flow_evidence_card, set_forest_threads)
from src.retrieval import ranking  # noqa: E402
from src.retrieval.mapping_confidence import semantic_mapping_features  # noqa: E402
from src.risk.severity_model import LEVELS, build_row  # noqa: E402

TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
ABLATION = ROOT / "results/ablation_v9/run_001/per_flow_outputs.csv"
OUT = ROOT / "results/analyst_workload_v1"
REVIEW, NO_ATTACK, RECOMMEND = ABSTENTION_MESSAGE, DECISION_NO_ATTACK, DECISION_RECOMMEND


def decide(confidence, predicted_normal, mapping, tau, tau_map):
    """The app's rule for every flow at once. ``mapping`` is NaN where no verified candidate exists."""
    category_uncertain = confidence < tau
    no_attack = ~category_uncertain & predicted_normal
    technique_uncertain = ~category_uncertain & ~predicted_normal & ~(mapping >= tau_map)
    recommend = ~category_uncertain & ~predicted_normal & (mapping >= tau_map)
    return category_uncertain, technique_uncertain, no_attack, recommend


def measures(truth, predicted, confidence, mapping, tau, tau_map):
    normal = truth == "Normal"
    unsure, technique, closed, recommended = decide(confidence, predicted == "Normal", mapping, tau, tau_map)
    review = unsure | technique
    n, attacks = len(truth), int((~normal).sum())
    return {
        "flows": int(n), "attacks": attacks,
        "review": float(review.mean()), "review_category_uncertain": float(unsure.mean()), "review_technique_uncertain": float(technique.mean()),
        "no_attack_indicated": float(closed.mean()), "recommendation": float(recommended.mean()),
        "decided_automatically": float((closed | recommended).mean()),
        "false_dismissal_rate": float((closed & ~normal).sum() / attacks) if attacks else None,
        "attacks_among_closures": float((closed & ~normal).sum() / closed.sum()) if closed.any() else None,
        "closures_really_normal": float((closed & normal).sum() / closed.sum()) if closed.any() else None,
        "recommendations_really_attacks": float((recommended & ~normal).sum() / recommended.sum()) if recommended.any() else None,
        "recommendations_right_category": float((recommended & (predicted == truth)).sum() / recommended.sum()) if recommended.any() else None,
        "attacks_recommended": float((recommended & ~normal).sum() / attacks) if attacks else None,
        "attacks_reviewed": float((review & ~normal).sum() / attacks) if attacks else None,
        "normal_flows_reviewed": float((review & normal).sum() / normal.sum()) if normal.any() else None,
        "counts": {"review_category_uncertain": int(unsure.sum()), "review_technique_uncertain": int(technique.sum()),
                   "no_attack_indicated": int(closed.sum()), "recommendation": int(recommended.sum()),
                   "attacks_closed_as_no_attack": int((closed & ~normal).sum())},
    }


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    pipe = FlowTriagePipeline.from_defaults(load_retriever=True)
    set_forest_threads(pipe.classifier, 8)  # speed only; the answers do not change
    test = pd.read_csv(TEST, low_memory=False)
    truth = test["attack_cat"].astype(str).str.strip().to_numpy()

    rows = [pipe.validate_row(r).iloc[0].to_dict() for r in test[pipe.feature_names].to_dict("records")]
    frame = pd.DataFrame(rows, columns=pipe.feature_names)
    p = np.asarray(pipe.classifier.predict_proba(frame), float)
    classes = pipe.classes
    predicted, confidence = np.asarray(classes)[p.argmax(axis=1)], p.max(axis=1)
    print("classified", round(time.perf_counter() - started), "s", flush=True)

    risks = [pipe.risk_scorer.assess(row, dict(zip(classes, map(float, q)))) for row, q in zip(rows, p)]
    names = pipe.severity_model.names
    matrix = np.vstack([build_row(row, dict(zip(classes, map(float, q))), r.components, names) for row, q, r in zip(rows, p, risks)])
    information = pipe.severity_model.information
    forests = load_recorded_model(ROOT / pipe.risk_scorer.config["severity_level"]["model_dir"] / "model.joblib", information)
    if any(list(f.classes_) not in ([0, 1, 2], list(LEVELS)) for f in forests):
        raise SystemExit(f"Unexpected severity class order: {[list(f.classes_) for f in forests]}")
    chances = np.mean([f.predict_proba(matrix.astype(np.float32)) for f in forests], axis=0)
    level = np.asarray(LEVELS)[chances.argmax(axis=1)]
    score = np.array([r.score for r in risks])
    critical_from = risks[0].thresholds[2]
    severity = np.where((level == "High") & (score >= critical_from), "Critical", level)
    for i in np.random.default_rng(7).choice(len(rows), 300, replace=False):  # the batch level equals the app's own call
        own = pipe.severity_model.assess(rows[i], dict(zip(classes, map(float, p[i]))), risks[i].components, risks[i].score, critical_from)
        if own["severity"] != severity[i] or abs(own["level_probabilities"]["High"] - chances[i, 2]) > 1e-5:
            raise SystemExit(f"Severity of flow {i} differs: {own['severity']} {severity[i]}")
    print("severity", round(time.perf_counter() - started), "s", flush=True)

    attack_rows = np.flatnonzero(predicted != "Normal")
    cards = ["\n".join(format_flow_evidence_card(rows[i], pipe.feature_names, predicted_category=predicted[i],
                                                 attack_probability=risks[i].components["P_A"])) for i in attack_rows]
    distinct, which = np.unique(np.asarray(cards, dtype=object), return_inverse=True)
    print(len(attack_rows), "flows need ATT&CK candidates;", len(distinct), "distinct cards", flush=True)
    encoded = pipe.retriever.encoder.encode(list(distinct), batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                                            show_progress_bar=False).astype("float32")
    print("encoded", round(time.perf_counter() - started), "s", flush=True)
    technique_ids = [t["id"] for t in pipe.retriever.techniques]
    top5_distinct, mapping_distinct = [], np.full(len(distinct), np.nan)
    features, keep = [], []
    for j in range(len(distinct)):
        semantic = pipe.retriever.embeddings @ encoded[j]
        order = np.argsort(ranking.ranks_from_scores(semantic), kind="stable")[: pipe.top_k]
        candidates = [technique_ids[int(t)] for t in order if pipe.retriever.verify_technique_id(technique_ids[int(t)])]
        top5_distinct.append("|".join(candidates))
        if candidates:
            values, top1 = semantic_mapping_features(semantic)
            if technique_ids[top1] != candidates[0]:
                raise SystemExit("Mapping-confidence features do not describe the top-1 candidate.")
            features.append(values)
            keep.append(j)
    mapping_distinct[keep] = pipe.mapping_estimator.model.predict_proba(np.asarray(features, float))[:, 1]
    mapping = np.full(len(rows), np.nan)
    mapping[attack_rows] = mapping_distinct[which]
    top5 = np.full(len(rows), "", dtype=object)
    top5[attack_rows] = np.asarray(top5_distinct, dtype=object)[which]
    print("ATT&CK", round(time.perf_counter() - started), "s", flush=True)

    tau, tau_map = pipe.tau_classifier, pipe.mapping_estimator.tau_map
    unsure, technique, closed, recommended = decide(confidence, predicted == "Normal", mapping, tau, tau_map)
    decision = np.select([unsure | technique, closed, recommended], [REVIEW, NO_ATTACK, RECOMMEND], "?")
    selected = np.where(recommended, [t.split("|")[0] for t in top5], "")

    # The per-flow pipeline's own answers on the 913 ablation flows
    saved = pd.read_csv(ABLATION)
    position = pd.Series(np.arange(len(test)), index=test["id"].to_numpy())
    at = position.loc[saved["official_test_id"].to_numpy()].to_numpy()
    check = {"flows": len(saved),
             "same_category": int((predicted[at] == saved["predicted"].to_numpy()).sum()),
             "confidence_max_difference": float(np.abs(confidence[at] - saved["classifier_confidence"].to_numpy()).max()),
             "same_decision": int((decision[at] == saved["decision"].to_numpy()).sum()),
             # ATT&CK candidates are computed here only where a decision needs them (category not Normal); the pipeline ranks all
             "flows_with_candidates_here": int((predicted[at] != "Normal").sum()),
             "same_top5_where_computed": int(((top5[at] == saved["A5_top5"].fillna("").to_numpy()) & (predicted[at] != "Normal")).sum()),
             "same_selected_technique": int((selected[at] == saved["A5_selected_technique"].fillna("").to_numpy()).sum())}
    known = ~saved["mapping_confidence"].isna().to_numpy() & ~np.isnan(mapping[at])
    check["mapping_confidence_max_difference"] = float(np.abs(mapping[at][known] - saved["mapping_confidence"].to_numpy()[known]).max())
    print("check against the per-flow pipeline", check, flush=True)

    whole = measures(truth, predicted, confidence, mapping, tau, tau_map)
    ablation_flows = measures(truth[at], predicted[at], confidence[at], mapping[at], tau, tau_map)
    by_category = {c: measures(truth[truth == c], predicted[truth == c], confidence[truth == c], mapping[truth == c], tau, tau_map)
                   for c in sorted(set(truth))}
    attacks_only = measures(truth[truth != "Normal"], predicted[truth != "Normal"], confidence[truth != "Normal"],
                            mapping[truth != "Normal"], tau, tau_map)
    dismissed = closed & (truth != "Normal")
    curve_tau = [{"tau": round(t, 2), **{k: v for k, v in measures(truth, predicted, confidence, mapping, t, tau_map).items() if k != "counts"}}
                 for t in np.arange(0.30, 0.951, 0.01)]
    curve_map = [{"tau_map": round(t, 2), **{k: v for k, v in measures(truth, predicted, confidence, mapping, tau, t).items() if k != "counts"}}
                 for t in np.arange(0.20, 0.801, 0.01)]
    deferred_right = float((predicted == truth)[unsure].mean())
    summary = {
        "experiment": "analyst_workload_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
        "pipeline": pipe.pipeline_version, "tau": tau, "tau_map": tau_map, "artifact_sha256": pipe.artifact_hashes,
        "check_against_per_flow_pipeline": check,
        "whole_test_file": whole, "attacks_only": attacks_only, "ablation_913_flows": ablation_flows, "by_true_category": by_category,
        "classifier_accuracy_on_flows_it_defers": deferred_right,
        "classifier_accuracy_on_flows_it_decides": float((predicted == truth)[~unsure].mean()),
        "dismissed_attacks": {"by_category": pd.Series(truth[dismissed]).value_counts().to_dict(),
                              "learned_severity": pd.Series(severity[dismissed]).value_counts().to_dict()},
        "severity_of_all_flows_by_decision": {d: pd.Series(severity[decision == d]).value_counts().to_dict() for d in (REVIEW, NO_ATTACK, RECOMMEND)},
        "selected_techniques": pd.Series(selected[recommended]).value_counts().to_dict(),
        "recommendations_by_predicted_category": pd.Series(predicted[recommended]).value_counts().to_dict(),
        "distinct_cards": int(len(distinct)), "seconds": round(time.perf_counter() - started, 1),
    }
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(curve_tau).to_csv(OUT / "tradeoff_tau.csv", index=False)
    pd.DataFrame(curve_map).to_csv(OUT / "tradeoff_tau_map.csv", index=False)
    pd.DataFrame({"official_test_id": test["id"], "attack_cat": truth, "predicted": predicted, "classifier_confidence": confidence.round(6),
                  "severity": severity, "risk_score": score.round(6), "mapping_confidence": np.round(mapping, 6), "top5": top5,
                  "decision": decision, "selected_technique": selected}).to_csv(OUT / "per_flow.csv.gz", index=False)
    shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in whole.items()}
    print(json.dumps({"whole": shown, "ablation_913": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ablation_flows.items()},
                      "deferred_right": round(deferred_right, 4), "dismissed": summary["dismissed_attacks"],
                      "selected": summary["selected_techniques"]}, indent=1))


if __name__ == "__main__":
    main()
