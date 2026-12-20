"""Same-input A1-A5 ablation: compute every machine-measurable metric; mark the rest as pending.

See configs/ablation_v5.json (flow_triage_v1), configs/ablation_v6.json (flow_triage_v2) and
configs/ablation_v7.json (flow_triage_v3, with the finished Gemini run) for research questions, hypotheses and limitations. Usage: python scripts/run_ablation_v5.py [--config PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs/ablation_v5.json"


def stats(values: list[float]) -> dict:
    arr = np.asarray(values, float)
    return {"n": int(arr.size), "mean": float(arr.mean()), "p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95))}


def classification(truth, predicted) -> dict:
    return {"accuracy": float(accuracy_score(truth, predicted)), "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0))}


def peak_memory_gib() -> float | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    # Explicit types: the default int return type truncates the 64-bit process handle, and the call then fails.
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return counters.PeakWorkingSetSize / 1024 ** 3
    return None


def generation_results(run: str | None) -> tuple[dict, dict | str]:
    """A4 (RAG explanation) and the A5 generation part, copied from a finished Gemini run's summary."""
    if run is None:
        return {"status": "AWAITING_API_APPROVAL (decision D3)"}, "AWAITING_API_APPROVAL (decision D3)"
    summary = json.loads((ROOT / "results/generation_evaluation_v1" / run / "summary.json").read_text(encoding="utf-8"))
    if summary["synthetic"]:
        raise SystemExit(f"Refusing {run}: it is a synthetic run.")
    rag, full = summary["conditions"]["rag"], summary["conditions"]["complete_framework"]
    human = "Grounded Claim Rate and Unsupported Action Rate: AWAITING_HUMAN_ANNOTATION"
    common = {"generation_run": run, "model": summary["model"], "flows": summary["flows"], "human_judged": human,
              "note": "Measured on the 60 relevance-study flows, not on this ablation's input flows."}
    return ({"status": "MACHINE_METRICS_COMPUTED", **common, "answers": rag["answers"],
             "fabricated_id_rate_percent": rag["fabricated_id"]["fabricated_id_rate_percent"],
             "technique_ids_checked": rag["fabricated_id"]["generated_ids"],
             "verifier_status_counts": rag["verifier_status_counts"],
             "latency_seconds_median": rag["generation_latency_seconds_median"]},
            {"status": "MACHINE_METRICS_COMPUTED", **common, "outputs_shown_to_analyst": full["outputs_shown_to_analyst"],
             "fabricated_id_rate_percent": full["fabricated_id"]["fabricated_id_rate_percent"],
             "technique_ids_checked": full["fabricated_id"]["generated_ids"]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / config["output_directory"]
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    from src.pipeline.flow_triage import FlowTriagePipeline, format_flow_evidence_card

    a4, grounding = generation_results(config.get("generation_run"))

    train = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv", low_memory=False)
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    seen = set(pd.util.hash_pandas_object(train[features], index=False).tolist())
    test = test.assign(_vec=pd.util.hash_pandas_object(test[features], index=False).values)
    pool = test[~test["_vec"].isin(seen)].drop_duplicates("_vec")
    parts = [pool[pool["attack_cat"] == category].sample(min(100, int((pool["attack_cat"] == category).sum())),
                                                         random_state=config["input_set"]["seed"])
             for category in sorted(pool["attack_cat"].unique())]
    sample = pd.concat(parts).sort_values("id")
    review_key = ROOT / "data/human_study_v1/severity_v2_main300/PRIVATE_key.csv"
    reviewed_ids = set()
    if review_key.exists():
        review_map = pd.read_csv(review_key, usecols=["official_test_id"])
        reviewed_ids = set(pd.to_numeric(review_map["official_test_id"], errors="raise").astype(int))
    reviewed_overlap = len(set(sample["id"].astype(int)) & reviewed_ids)
    del train

    load_start = time.perf_counter()
    pipeline = FlowTriagePipeline.from_defaults(config_path=ROOT / config["pipeline_config"])
    load_seconds = time.perf_counter() - load_start

    timings = {k: [] for k in ("A1_classification", "A2_representation", "A3_semantic_retrieval", "A5_total", "A5_retrieval")}
    truth, predicted, decisions, accepted_correct = [], [], [], []
    a3_sets, a5_sets, nocls_sets, mapping_conf, severities, rows_out, selected = [], [], [], [], [], [], []
    for _, row in sample.iterrows():
        record = row[features].to_dict()
        frame = pipeline.validate_row(record)
        t = time.perf_counter()
        probs = pipeline.classifier.predict_proba(frame)[0]
        timings["A1_classification"].append(time.perf_counter() - t)
        category = pipeline.classes[int(probs.argmax())]
        p_attack = 1.0 - float(probs[pipeline.classes.index("Normal")])
        t = time.perf_counter()
        card = format_flow_evidence_card(frame.iloc[0].to_dict(), features, category, p_attack)
        timings["A2_representation"].append(time.perf_counter() - t)
        t = time.perf_counter()
        a3 = [r["id"] for r in pipeline.retriever.retrieve("\n".join(card), top_k=5, method="semantic")]
        timings["A3_semantic_retrieval"].append(time.perf_counter() - t)
        no_cls = [r["id"] for r in pipeline.retriever.retrieve("\n".join(format_flow_evidence_card(frame.iloc[0].to_dict(), features)), top_k=5)]
        report = pipeline.triage(record, flow_id=str(row["id"]))
        timings["A5_total"].append(report["trace"]["timings_seconds"]["total"])
        timings["A5_retrieval"].append(report["trace"]["timings_seconds"].get("retrieval", float("nan")))
        truth.append(row["attack_cat"])
        predicted.append(category)
        decisions.append(report["decision"]["outcome"])
        a5 = [c["technique_id"] for c in report["mitre_candidates"]]
        a3_sets.append(a3); a5_sets.append(a5); nocls_sets.append(no_cls)
        mapping_conf.append(report["confidence"]["mapping_confidence"])
        severities.append(report["severity"]["severity"])
        selected.append((report["selected_technique"] or {}).get("technique_id"))
        accepted = report["confidence"]["classifier_confidence"] >= pipeline.tau_classifier
        accepted_correct.append((accepted, category == row["attack_cat"]))
        rows_out.append({"official_test_id": int(row["id"]), "dataset_attack_cat": row["attack_cat"], "predicted": category,
                         "classifier_confidence": report["confidence"]["classifier_confidence"],
                         "risk_score_provisional": report["severity"]["risk_score"], "severity_provisional": report["severity"]["severity"],
                         "decision": report["decision"]["outcome"], "mapping_confidence": report["confidence"]["mapping_confidence"],
                         "A3_top5": "|".join(a3), "A5_top5": "|".join(a5), "A5_no_classifier_line_top5": "|".join(no_cls),
                         "A5_selected_technique": selected[-1]})

    accepted = [c for a, c in accepted_correct if a]
    jaccard = [len(set(x) & set(y)) / len(set(x) | set(y)) if set(x) | set(y) else 1.0 for x, y in zip(a5_sets, nocls_sets)]
    scorer = pipeline.risk_scorer
    risk_id = scorer.config.get("config_id", "unnamed risk configuration")
    severity_by_category = pd.crosstab(pd.Series(truth, name="dataset_attack_cat"), pd.Series(severities, name="severity_provisional"))
    summary = {
        "experiment_id": config["experiment_id"],
        "status": ("PARTIAL: machine-measurable metrics computed; human-judged grounding metrics pending" if "answers" in a4
                   else "PARTIAL: machine-measurable metrics computed; human-labelled and LLM metrics pending"),
        "input_flows": len(sample),
        "severity_review_overlap": {
            "reviewed_flows_in_input_sample": reviewed_overlap,
            "input_sample_size": len(sample),
            "reviewer_labels_used_for_ablation_metrics": False,
            "interpretation": "R(x) values are system outputs. No severity metric is computed against reviewer labels; overlapping rows must not be presented as independent severity validation.",
        },
        "per_category_counts": sample["attack_cat"].value_counts().to_dict(),
        "pipeline_load_seconds": round(load_seconds, 2),
        "pipeline_version": pipeline.pipeline_version,
        "A5_retrieval_method": pipeline.retrieval_method,
        "risk_config": risk_id,
        "severity_validation_status": scorer.validation_status,
        "arms": {
            "A1": {"classification": classification(truth, predicted), "latency_seconds": stats(timings["A1_classification"])},
            "A2": {"classification": "identical to A1 (same classifier)", "latency_seconds_representation": stats(timings["A2_representation"])},
            "A3": {"unique_techniques_in_top5": len({t for s in a3_sets for t in s}), "latency_seconds_retrieval": stats(timings["A3_semantic_retrieval"]),
                   "retrieval_quality": config.get("retrieval_quality_note", "AWAITING_HUMAN_ANNOTATION (data/human_study_v1/relevance)")},
            "A4": a4,
            "A5": {
                "decision_distribution": pd.Series(decisions).value_counts().to_dict(),
                "classifier_selective": {"coverage": len(accepted) / len(accepted_correct),
                                         "accepted_accuracy": float(np.mean(accepted)) if accepted else None,
                                         "selective_error": 1 - float(np.mean(accepted)) if accepted else None,
                                         "threshold": pipeline.tau_classifier},
                "technique_selected_fraction": float(np.mean([d == "Recommendation" for d in decisions])),
                "selected_technique_by_predicted_category": pd.crosstab(
                    pd.Series(predicted, name="predicted"), pd.Series([s or "none" for s in selected], name="selected")
                ).to_dict(orient="index"),
                "selected_technique_by_dataset_category": pd.crosstab(
                    pd.Series(truth, name="dataset_attack_cat"), pd.Series([s or "none" for s in selected], name="selected")
                ).to_dict(orient="index"),
                "mapping_confidence": stats([m for m in mapping_conf if m is not None]),
                "unique_techniques_in_top5": len({t for s in a5_sets for t in s}),
                "top5_jaccard_with_vs_without_classifier_line": stats(jaccard),
                "severity_distribution_provisional": pd.Series(severities).value_counts().to_dict(),
                "severity_by_dataset_category_provisional": severity_by_category.to_dict(orient="index"),
                "latency_seconds_total": stats(timings["A5_total"]),
                "latency_seconds_retrieval": stats(timings["A5_retrieval"]),
                "severity_quality": config.get("severity_quality_note", "No severity metrics are computed against reviewer labels; R(x) outputs are descriptive system scores only."),
                "grounding": grounding,
            },
        },
        "process_peak_working_set_gib": peak_memory_gib(),
        "environment": {"python": platform.python_version(), "processor": platform.processor(), "cpu_count": os.cpu_count()},
        "note": (f"Severity counts come from {risk_id} ({scorer.validation_status}; provisional parts: "
                 f"{', '.join(scorer.provisional_reasons) or 'none'}). They are descriptive system outputs only; "
                 f"{reviewed_overlap} of the input flows map to cases in the main human severity review. "
                 "No severity metric is computed against those reviewer labels, and overlapping flows are not an independent test."),
    }
    out.mkdir(parents=True)
    pd.DataFrame(rows_out).to_csv(out / "per_flow_outputs.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
