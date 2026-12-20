"""Latency, CPU time and memory of the current offline flow pipeline (synopsis section 26, efficiency).

Earlier benchmarks measured CPU and memory for the older log-based workflow (results/performance_master_v1);
for the flow pipeline (flow_triage_v2) there was wall-clock latency and one peak working set for the whole ablation
run (results/ablation_v6), but no CPU time. This script measures, on the same 913 held-out flows as ablation v6:
  * wall-clock time of each stage, as the pipeline itself records it (validation, classification, risk score,
    retrieval including the query embedding, mapping confidence, total),
  * process CPU time per flow (time.process_time, all threads) and CPU time divided by wall time,
  * memory: working set of the process (peak and current) after loading the pipeline, after reading the flows and
    after the timed run, and the peak Python allocation of one triage call (tracemalloc, a separate pass on 100
    flows so that tracing does not slow the timed pass; native buffers are not included).
Then two thread settings are timed on the same flows, in memory only: the classifier's Random Forest on one thread
(it is stored with n_jobs=-1), and additionally the sentence encoder on one thread. Their outputs (decision, category,
probability, top-5 technique IDs, mapping confidence) are compared with the stored settings flow by flow.
Offline: no generator is called, nothing is sent anywhere, no model or configuration file is changed. Generation
latency comes from the live Gemini run (results/generation_evaluation_v1) and is not measured here.

Output: results/flow_pipeline_efficiency_v1/run_<timestamp>/ (summary.json, per_flow.csv, per_flow_thread_variants.csv)
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def working_set_bytes() -> dict:
    """Peak and current working set of this process (Windows; same method as train_bot_iot_binary_v1.py, copied here so that
    importing that module's heavy dependencies does not inflate the measurement)."""
    if sys.platform != "win32":
        try:
            import resource
            return {"peak": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024, "current": None}  # Linux: KiB
        except (ImportError, OSError, ValueError):
            return {"peak": None, "current": None}

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return {"peak": int(counters.PeakWorkingSetSize), "current": int(counters.WorkingSetSize)}
    except (AttributeError, OSError, TypeError):
        pass
    return {"peak": None, "current": None}


FLOWS = ROOT / "results/ablation_v6/run_001/per_flow_outputs.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
OUT_BASE = ROOT / "results/flow_pipeline_efficiency_v1"
WARMUP = 10
TRACED = 100


def describe(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n": 0}
    return {"n": int(array.size), "mean": float(array.mean()), "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)), "max": float(array.max())}


OUTPUT_FIELDS = ("decision", "predicted", "probability", "top5", "mapping_confidence")


def timed_pass(pipeline, ids: list, rows: list[dict]) -> list[dict]:
    records = []
    for flow_id, row in zip(ids, rows):
        wall, cpu = time.perf_counter(), time.process_time()
        report = pipeline.triage(row, flow_id=str(flow_id))
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        records.append({"official_test_id": flow_id, "wall_seconds": wall, "cpu_seconds": cpu,
                        **{f"stage_{name}_seconds": value for name, value in report["trace"]["timings_seconds"].items()},
                        "decision": report["decision"]["outcome"],
                        "predicted": report["attack_category"]["predicted"],
                        "probability": report["attack_category"]["probability"],
                        "top5": "|".join(c["technique_id"] for c in report["mitre_candidates"]),
                        "mapping_confidence": report["confidence"]["mapping_confidence"]})
    return records


def parallel_forests(obj, found: dict | None = None, depth: int = 0) -> list:
    """Tree ensembles inside the calibrated model that run on more than one thread."""
    found = {} if found is None else found
    if depth > 8:
        return list(found.values())
    if hasattr(obj, "estimators_") and getattr(obj, "n_jobs", None) not in (None, 1):
        found[id(obj)] = obj
    for name in ("estimator", "calibrated_classifiers_", "steps"):
        child = getattr(obj, name, None)
        for item in (child if isinstance(child, list) else [child] if child is not None else []):
            parallel_forests(item[1] if isinstance(item, tuple) else item, found, depth + 1)
    return list(found.values())


def variant_summary(records: list[dict], reference: list[dict]) -> dict:
    same = sum(all(a[f] == b[f] for f in OUTPUT_FIELDS) for a, b in zip(records, reference))
    return {"per_flow_wall_seconds": describe([r["wall_seconds"] for r in records]),
            "per_flow_cpu_seconds": describe([r["cpu_seconds"] for r in records]),
            "flows_with_identical_outputs": same, "flows": len(records), "fields_compared": list(OUTPUT_FIELDS)}


def main() -> None:
    out = OUT_BASE / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise FileExistsError(out)
    from src.pipeline.flow_triage import FlowTriagePipeline

    memory = {"after_imports": working_set_bytes()}
    wall_load, cpu_load = time.perf_counter(), time.process_time()
    pipeline = FlowTriagePipeline.from_defaults()
    load = {"wall_seconds": time.perf_counter() - wall_load, "cpu_seconds": time.process_time() - cpu_load}
    memory["after_pipeline_load"] = working_set_bytes()

    ids = pd.read_csv(FLOWS)["official_test_id"].tolist()
    test = pd.read_csv(TEST, low_memory=False).set_index("id")
    rows = [test.loc[i].drop(["label", "attack_cat"]).to_dict() for i in ids]
    del test
    gc.collect()
    memory["after_reading_flows"] = working_set_bytes()

    for i in range(WARMUP):  # warm-up, not timed
        pipeline.triage(rows[i], flow_id=f"warmup-{i}")

    records = timed_pass(pipeline, ids, rows)  # stored settings, no tracing
    memory["after_timed_run"] = working_set_bytes()

    tracemalloc.start()  # separate pass: Python allocations per triage call
    per_call_peaks = []
    for flow_id, row in zip(ids[:TRACED], rows[:TRACED]):
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        pipeline.triage(row, flow_id=str(flow_id))
        _, peak = tracemalloc.get_traced_memory()
        per_call_peaks.append(peak - before)
    tracemalloc.stop()

    import torch
    torch_threads = torch.get_num_threads()
    forests = parallel_forests(pipeline.classifier)
    stored_jobs = [f.n_jobs for f in forests]  # empty when the pipeline already runs them on one thread
    variants, variant_rows = {}, []
    for name in ("classifier_one_thread", "classifier_and_encoder_one_thread"):
        for forest in forests:
            forest.n_jobs = 1
        if name == "classifier_and_encoder_one_thread":
            torch.set_num_threads(1)
        for i in range(WARMUP):
            pipeline.triage(rows[i], flow_id=f"warmup-{i}")
        variant = timed_pass(pipeline, ids, rows)
        variants[name] = variant_summary(variant, records)
        variant_rows += [{"variant": name, "official_test_id": r["official_test_id"], "wall_seconds": r["wall_seconds"],
                          "cpu_seconds": r["cpu_seconds"]} for r in variant]
        print(name, json.dumps({k: variants[name][k] for k in ("flows_with_identical_outputs", "flows")}), flush=True)
    for forest, jobs in zip(forests, stored_jobs):  # restore the stored settings
        forest.n_jobs = jobs
    torch.set_num_threads(torch_threads)

    frame = pd.DataFrame(records)
    out.mkdir(parents=True)
    frame.to_csv(out / "per_flow.csv", index=False)
    pd.DataFrame(variant_rows).to_csv(out / "per_flow_thread_variants.csv", index=False)
    stage_columns = [c for c in frame.columns if c.startswith("stage_")]
    summary = {
        "experiment": "flow_pipeline_efficiency_v1",
        "question": f"How long, how much CPU time and how much memory does the offline flow pipeline "
                    f"({pipeline.pipeline_version}) need per flow?",
        "flows": int(len(frame)),
        "flow_source": f"{FLOWS.relative_to(ROOT).as_posix()} (the 913 held-out flows of ablation v6)",
        "warmup_flows_not_timed": WARMUP,
        "pipeline_version": pipeline.pipeline_version,
        "load": load,
        "per_flow_wall_seconds": describe(frame["wall_seconds"].tolist()),
        "per_flow_cpu_seconds": describe(frame["cpu_seconds"].tolist()),
        "cpu_over_wall_ratio_mean": float(frame["cpu_seconds"].sum() / frame["wall_seconds"].sum()),
        "per_stage_wall_seconds": {c.removeprefix("stage_").removesuffix("_seconds"): describe(frame[c].dropna().tolist())
                                   for c in stage_columns},
        "memory_working_set_bytes": memory,
        "python_allocation_peak_per_call_bytes": {**describe(per_call_peaks), "flows_traced": len(per_call_peaks)},
        "memory_method": ("Windows working set of the whole process (peak = high-water mark so far, current = now); "
                          "tracemalloc for the Python allocations of one triage call (native buffers not included)"),
        "decisions": {str(k): int(v) for k, v in frame["decision"].value_counts().items()},
        "stored_thread_settings": {"random_forest_n_jobs": stored_jobs, "torch_threads": torch_threads},
        "thread_variants_in_memory_only": variants,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "logical_cpus": os.cpu_count(), "torch_threads": torch_threads},
        "notes": ["Offline only: generation latency is measured by the live Gemini run, not here.",
                  "One flow at a time on one machine; not a load test.",
                  "Timings come from a pass without tracemalloc; the memory trace is a separate pass.",
                  "The thread variants change thread counts in memory only; the app runs with the stored settings."],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("load", "per_flow_wall_seconds", "per_flow_cpu_seconds",
                                               "cpu_over_wall_ratio_mean", "memory_working_set_bytes",
                                               "python_allocation_peak_per_call_bytes",
                                               "thread_variants_in_memory_only")}, indent=1))
    print("saved", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
