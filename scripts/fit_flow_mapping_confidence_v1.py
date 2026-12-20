"""Fit the flow mapping confidence C(x) = P(semantic top-1 technique is relevant | retrieval evidence).

Synopsis section 22: C(x) = max_j P(T_j | x); if C(x) < tau the pipeline returns
"Human Analyst Review Required". The earlier estimator (models/attack_mapping_confidence_v1) was
fitted on MITRE procedure texts and describes the hybrid top-1, so it cannot be used for the
flow pipeline v2, which ranks with Sentence-BERT alone over the evidence card.

Labels: the 60 attack flows the two reviewers rated (data/human_study_v1/relevance). The
pipeline's semantic top-1 for each flow is the rated condition A3's top-1, and it counts as
relevant when both reviewers rated it >= 1 (strict).
Features: cos_top1 and cos_margin of the semantic ranking (src/retrieval/mapping_confidence.py).
Model: standardised logistic regression. tau_map: the lowest threshold whose accepted top-1
precision on the fitting flows is >= 0.70 (the rule used for the procedure estimator).

Because there is no separate test set, performance is estimated by leave-one-out: for each flow,
the model and tau are fitted on the other 59 and the held-out flow is scored. The saved model is
then fitted on all 60. With 60 flows this is a pilot estimate.

Outputs: models/flow_mapping_confidence_v1/{calibrator.joblib, metadata.json};
results/flow_mapping_confidence_v1/loo_predictions.csv
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.flow_studies import parse_relevance_form, read_csv  # noqa: E402
from src.pipeline.flow_triage import STUDY_CONFIG, FlowTriagePipeline, format_flow_evidence_card  # noqa: E402
from src.retrieval.mapping_confidence import SEMANTIC_FEATURE_NAMES, semantic_mapping_features  # noqa: E402

STUDY = ROOT / "data/human_study_v1/relevance"
KEY = ROOT / "data/human_study_v1/severity/PRIVATE_key.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
OUTPUT = ROOT / "models/flow_mapping_confidence_v1"
RESULTS = ROOT / "results/flow_mapping_confidence_v1"
RATED_CONDITION = "A3_semantic_with_classifier_context"
TARGET_PRECISION = 0.70


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def choose_tau(prob: np.ndarray, relevant: np.ndarray, target: float = TARGET_PRECISION) -> float:
    feasible = [t for t in np.unique(prob) if relevant[prob >= t].mean() >= target]
    return float(min(feasible)) if feasible else float("inf")


def wilson(successes: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def operating_point(accepted: np.ndarray, relevant: np.ndarray) -> dict:
    hits = int(relevant[accepted].sum())
    return {"flows": int(len(relevant)), "accepted": int(accepted.sum()), "coverage": float(accepted.mean()),
            "accepted_top1_precision": float(relevant[accepted].mean()) if accepted.any() else None,
            "accepted_top1_precision_wilson95": wilson(hits, int(accepted.sum())),
            "rejected_top1_precision": float(relevant[~accepted].mean()) if (~accepted).any() else None}


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    r1 = parse_relevance_form(read_csv(STUDY / "reviewer_1_relevance.csv"), "reviewer 1")
    r2 = parse_relevance_form(read_csv(STUDY / "reviewer_2_relevance.csv"), "reviewer 2")
    rated = {}
    for row in read_csv(STUDY / "PRIVATE_conditions.csv"):
        if row["condition"] == RATED_CONDITION and row["rank"] == "1":
            rated[row["case_id"]] = row["technique_id"]
    key = pd.read_csv(KEY).set_index("case_id")
    cases = [row["case_id"] for row in read_csv(STUDY / "relevance_cases.csv")]
    test = pd.read_csv(TEST, low_memory=False).set_index("id")

    pipeline = FlowTriagePipeline.from_defaults(config_path=STUDY_CONFIG)
    retriever = pipeline.retriever
    doc_ids = [t["id"] for t in retriever.techniques]
    rows = []
    for case in cases:
        record = test.loc[int(key.loc[case, "official_test_id"])]
        frame = pipeline.validate_row(record.drop(["label", "attack_cat"]).to_dict())
        probs = pipeline.classifier.predict_proba(frame)[0]
        predicted = pipeline.classes[int(np.argmax(probs))]
        p_attack = 1.0 - float(probs[pipeline.classes.index("Normal")])
        query = "\n".join(format_flow_evidence_card(frame.iloc[0].to_dict(), pipeline.feature_names, predicted, p_attack))
        features, top1 = semantic_mapping_features(retriever._semantic_scores(query))
        if doc_ids[top1] != rated[case]:
            raise RuntimeError(f"{case}: semantic top-1 {doc_ids[top1]} differs from the rated top-1 {rated[case]}")
        relevant = r1[(case, doc_ids[top1])] >= 1 and r2[(case, doc_ids[top1])] >= 1
        rows.append({"case_id": case, "dataset_category": record["attack_cat"], "predicted": predicted,
                     "top1": doc_ids[top1], **dict(zip(SEMANTIC_FEATURE_NAMES, features)), "relevant_strict": int(relevant)})
    data = pd.DataFrame(rows)
    X, y = data[SEMANTIC_FEATURE_NAMES].to_numpy(float), data["relevant_strict"].to_numpy(int)

    loo_prob, loo_accept, loo_tau = np.zeros(len(y)), np.zeros(len(y), bool), np.zeros(len(y))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        model = new_model().fit(X[train], y[train])
        tau = choose_tau(model.predict_proba(X[train])[:, 1], y[train])
        loo_prob[i] = model.predict_proba(X[i:i + 1])[0, 1]
        loo_tau[i] = tau
        loo_accept[i] = loo_prob[i] >= tau
    data["loo_probability"], data["loo_tau"], data["loo_accepted"] = loo_prob, loo_tau, loo_accept

    final = new_model().fit(X, y)
    in_sample = final.predict_proba(X)[:, 1]
    tau = choose_tau(in_sample, y)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "calibrator.joblib"
    joblib.dump(final, path)
    retrieval = retriever.config
    metadata = {
        "status": "PILOT: fitted on 60 human-rated network flows; leave-one-out estimates below",
        "definition": "C(x) = P(semantic top-1 ATT&CK technique for the flow evidence card is relevant | retrieval features)",
        "retrieval_method": "semantic",
        "query": "flow evidence card with the classifier's predicted category and attack probability",
        "feature_names": SEMANTIC_FEATURE_NAMES,
        "model": "StandardScaler + LogisticRegression (scikit-learn defaults, max_iter 1000)",
        "coefficients_standardised": dict(zip(SEMANTIC_FEATURE_NAMES, final[-1].coef_[0].tolist())),
        "intercept_standardised": float(final[-1].intercept_[0]),
        "tau_map": tau if np.isfinite(tau) else 1.01,
        "tau_selection": f"lowest threshold with accepted top-1 precision >= {TARGET_PRECISION} on the 60 flows",
        "label": "top-1 rated relevant (>= 1) by both reviewers (strict)",
        "label_provenance": "human relevance study, two reviewers, 615 rated (flow, technique) pairs, Cohen's kappa 0.726",
        "base_rate_top1_relevant": float(y.mean()),
        "leave_one_out": {
            "auc": float(roc_auc_score(y, loo_prob)),
            "brier": float(np.mean((loo_prob - y) ** 2)),
            "operating_point": operating_point(loo_accept, y.astype(bool)),
            "tau_range": [float(loo_tau[np.isfinite(loo_tau)].min()), float(loo_tau[np.isfinite(loo_tau)].max())]
            if np.isfinite(loo_tau).any() else None,
            "folds_without_feasible_tau": int((~np.isfinite(loo_tau)).sum()),
        },
        "in_sample_operating_point_optimistic": operating_point(in_sample >= tau, y.astype(bool)),
        "retrieval_config": {k: retrieval.get(k) for k in ("embedding_model", "embedding_model_revision")},
        "corpus_version": retriever.corpus_version,
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_csv(RESULTS / "loo_predictions.csv", index=False)
    print(json.dumps({k: metadata[k] for k in ("tau_map", "base_rate_top1_relevant", "leave_one_out",
                                                 "in_sample_operating_point_optimistic")}, indent=1))


if __name__ == "__main__":
    main()
