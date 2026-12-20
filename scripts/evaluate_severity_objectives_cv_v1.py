"""HISTORICAL 12 Dec analysis: severity R(x) objective and post-hoc variants by CV.

This uses the earlier 237-agreement / 63-disagreement review-file version and is not an
analysis of the independent human forms received 14 Dec 2026. Keep its results historical.

Same 237 agreed main-round cases as severity_fitting_cv_v1 and the same folds (stratified 5-fold, seed
20261212; 10 repeats here, which are the first 10 repeats of that run). Every fit uses the training folds
only and every case is scored by a fit that did not see it.

  M  joint weight and threshold search, objective macro-F1 (the procedure of severity_fitting_cv_v1)
  B  the same search, objective balanced accuracy (mean per-class recall); declared before this run
  V  post hoc: M with T_I measured in both directions, i.e. the mean of the normalised rate, sload, dload,
     spkts, dpkts, sbytes, dbytes and ct_srv_src (v1: rate, sload, spkts, sbytes, ct_srv_src). The reviewers'
     reasons for the 20 High cases name large data volume, often sent back by the server; v1 counts only
     what the source sent. New bounds use the v1 rule on the training file only.
  C  post hoc: M with the category-criticality table re-estimated on the training folds from the reviewers'
     labels: criticality(c) = share labelled Medium x 0.5 + share labelled High x 1.0 among training cases of
     dataset category c; Normal stays 0; a category absent from the training folds gets their mean.

Rule for the R(x) configuration used by the app, fixed before this run: B replaces M if its CV High recall is
at least 0.10 higher and its CV macro-F1 at most 0.05 lower; otherwise M. V and C are post hoc and are not
adopted on these cases: they are candidates to confirm on the 63 adjudicated cases, which no fit here uses.

Output: results/severity_objectives_cv_v1/run_<timestamp>/summary.json and per_case_components.csv
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.agreement import severity_metrics  # noqa: E402
from src.evaluation.flow_studies import fit_weights_and_thresholds_joint  # noqa: E402
from src.pipeline.flow_triage import FlowTriagePipeline, load_pipeline_config  # noqa: E402
from src.risk.flow_components import normalise  # noqa: E402
from src.risk.risk_model import severity_band  # noqa: E402

PER_CASE = ROOT / "results/severity_provisional_v1/run_20261212_212732/per_case.csv"
KEY = ROOT / "data/human_study_v1/severity_v2_main300/PRIVATE_key.csv"
TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
OUT_BASE = ROOT / "results/severity_objectives_cv_v1"
NAMES = ("P_A", "C_A", "E_X", "I_P", "T_I")
T_I_BOTH = ("rate", "sload", "dload", "spkts", "dpkts", "sbytes", "dbytes", "ct_srv_src")
FOLDS, REPEATS, SEED = 5, 10, 20261212
PROCEDURES = {"M": ("v1", "macro_f1"), "B": ("v1", "balanced_accuracy"), "V": ("t_i_both", "macro_f1"),
              "C": ("fold_criticality", "macro_f1")}
METRICS = ("accuracy", "macro_f1_over_present_classes", "cohen_kappa", "quadratic_weighted_kappa")
SEVERITY_VALUE = {"Low": 0.0, "Medium": 0.5, "High": 1.0}


def summarise(values: list[float | None]) -> dict:
    clean = np.asarray([v for v in values if v is not None], dtype=float)
    return {"mean": float(clean.mean()), "p2_5": float(np.percentile(clean, 2.5)), "p97_5": float(np.percentile(clean, 97.5)),
            "repeats": int(clean.size)}


def training_bounds(names: tuple[str, ...]) -> dict[str, float]:
    """The v1 rule: 99th percentile of the strictly positive training values."""
    train = pd.read_csv(TRAIN, usecols=list(names))
    bounds = {}
    for name in names:
        values = pd.to_numeric(train[name], errors="coerce").to_numpy(float)
        positive = values[np.isfinite(values) & (values > 0)]
        bounds[name] = float(np.quantile(positive, 0.99))
    return bounds


def fold_criticality(train_cases: list[str], category: dict, truth: dict, classes: list[str]) -> dict[str, float]:
    by_category: dict[str, list[float]] = {}
    for c in train_cases:
        by_category.setdefault(category[c], []).append(SEVERITY_VALUE[truth[c]])
    table = {k: float(np.mean(v)) for k, v in by_category.items()}
    fallback = float(np.mean([SEVERITY_VALUE[truth[c]] for c in train_cases]))
    table = {k: table.get(k, fallback) for k in classes}
    table["Normal"] = 0.0
    return table


def main() -> None:
    out = OUT_BASE / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    started = time.perf_counter()
    table = pd.read_csv(PER_CASE)
    table = table[(table["part"] == "B_main_round") & table["same_answer_label"].notna()].set_index("case_id")
    cases = sorted(table.index)
    truth = table["same_answer_label"].to_dict()
    labels = np.asarray([truth[c] for c in cases])

    key = pd.read_csv(KEY).set_index("case_id")
    test = pd.read_csv(TEST, low_memory=False).set_index("id")
    pipeline = FlowTriagePipeline(load_pipeline_config(ROOT / "configs/flow_pipeline_v2.json"), retriever=None,
                                  mapping_estimator=None, mitigation_index={})
    extra = training_bounds(("dload", "dpkts", "dbytes"))
    bounds = {**pipeline.risk_scorer.bounds, **extra}
    rows, probabilities, category, largest_difference = {}, {}, {}, 0.0
    for c in cases:
        record = test.loc[int(key.loc[c, "official_test_id"])]
        frame = pipeline.validate_row(record.drop(["label", "attack_cat"]).to_dict())
        probs = dict(zip(pipeline.classes, pipeline.classifier.predict_proba(frame)[0].astype(float)))
        assessment = pipeline.risk_scorer.assess(frame.iloc[0].to_dict(), probs)
        largest_difference = max(largest_difference, max(abs(assessment.components[n] - table.loc[c, n]) for n in NAMES))
        rows[c], probabilities[c], category[c] = frame.iloc[0].to_dict(), probs, record["attack_cat"]
    if largest_difference > 1e-6:
        raise RuntimeError(f"Recomputed v1 components differ from {PER_CASE.name} by {largest_difference:.2e}")
    base = {c: [float(table.loc[c, n]) for n in NAMES] for c in cases}
    t_i_both = {c: float(np.mean([normalise(rows[c][f], bounds[f]) for f in T_I_BOTH])) for c in cases}
    variants = {"v1": base, "t_i_both": {c: base[c][:4] + [t_i_both[c]] for c in cases}}
    print(f"{len(cases)} cases {pd.Series(labels).value_counts().to_dict()}; v1 components reproduced "
          f"(max difference {largest_difference:.1e})", flush=True)

    per_repeat = {p: {m: [] for m in (*METRICS, "high_recall", "medium_recall", "low_recall")} for p in PROCEDURES}
    confusion = {p: np.zeros((4, 4), dtype=int) for p in PROCEDURES}
    splits = list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
                  .split(np.zeros(len(cases)), labels))
    for repeat in range(REPEATS):
        predicted = {p: {} for p in PROCEDURES}
        for train_idx, test_idx in splits[repeat * FOLDS:(repeat + 1) * FOLDS]:
            train_cases, test_cases = [cases[i] for i in train_idx], [cases[i] for i in test_idx]
            crit = fold_criticality(train_cases, category, truth, pipeline.classes)
            fold_c = {c: [base[c][0], sum(p * crit[k] for k, p in probabilities[c].items()), *base[c][2:]] for c in cases}
            for p, (variant, objective) in PROCEDURES.items():
                components = fold_c if variant == "fold_criticality" else variants[variant]
                params = fit_weights_and_thresholds_joint(components, truth, train_cases, 0.1, 0.05, objective=objective)
                w = np.asarray([params["weights"][n] for n in NAMES])
                for c in test_cases:
                    predicted[p][c] = severity_band(float(np.dot(components[c], w)), tuple(params["thresholds"]))
        for p in PROCEDURES:
            m = severity_metrics([truth[c] for c in cases], [predicted[p][c] for c in cases])
            for k in METRICS:
                per_repeat[p][k].append(m[k])
            for cls in ("High", "Medium", "Low"):
                per_repeat[p][f"{cls.lower()}_recall"].append(m["recall_by_class"][cls])
            confusion[p] += np.asarray(m["confusion_rows_truth_cols_predicted"])
        print(f"repeat {repeat + 1}/{REPEATS} done ({time.perf_counter() - started:.0f} s)", flush=True)

    cv = {p: {k: summarise(v) for k, v in per_repeat[p].items()} for p in PROCEDURES}
    high_gain = cv["B"]["high_recall"]["mean"] - cv["M"]["high_recall"]["mean"]
    f1_loss = cv["M"]["macro_f1_over_present_classes"]["mean"] - cv["B"]["macro_f1_over_present_classes"]["mean"]
    adopted = "B" if high_gain >= 0.10 and f1_loss <= 0.05 else "M"
    variant, objective = PROCEDURES[adopted]
    final = fit_weights_and_thresholds_joint(variants[variant], truth, cases, 0.1, 0.05, objective=objective)
    summary = {
        "experiment": "severity_objectives_cv_v1",
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "input": {"path": str(PER_CASE.relative_to(ROOT)), "sha256": hashlib.sha256(PER_CASE.read_bytes()).hexdigest()},
        "cases": len(cases), "label_counts": pd.Series(labels).value_counts().to_dict(),
        "procedures": {"M": "joint search, macro-F1", "B": "joint search, balanced accuracy (declared before the run)",
                       "V": "post hoc: M with T_I in both directions " + str(T_I_BOTH),
                       "C": "post hoc: M with the criticality table re-estimated on the training folds"},
        "new_bounds_training_only": extra,
        "cross_validation": {"design": f"stratified {FOLDS}-fold, {REPEATS} repeats, seed {SEED}",
                             "per_procedure": cv,
                             "confusion_summed_over_repeats_rows_truth_cols_predicted": {p: confusion[p].tolist() for p in PROCEDURES},
                             "labels": ["Low", "Medium", "High", "Critical"]},
        "decision": {"rule": "B replaces M if CV High recall >= M + 0.10 and CV macro-F1 >= M - 0.05; V and C are post hoc",
                     "high_recall_gain_B_minus_M": high_gain, "macro_f1_loss_M_minus_B": f1_loss, "adopted": adopted,
                     "fit_on_all_agreed_cases": final},
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"case_id": cases, "label": labels, "dataset_category": [category[c] for c in cases],
                  **{n: [base[c][i] for c in cases] for i, n in enumerate(NAMES)},
                  "T_I_both": [t_i_both[c] for c in cases]}).to_csv(out / "per_case_components.csv", index=False)
    for p in PROCEDURES:
        r = cv[p]
        print(f"{p} accuracy {r['accuracy']['mean']:.3f} | macro-F1 {r['macro_f1_over_present_classes']['mean']:.3f} | "
              f"kappa {r['cohen_kappa']['mean']:.3f} | QWK {r['quadratic_weighted_kappa']['mean']:.3f} | "
              f"High {r['high_recall']['mean']:.3f} | Medium {r['medium_recall']['mean']:.3f} | Low {r['low_recall']['mean']:.3f}")
    print("decision:", json.dumps(summary["decision"], indent=1))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
