"""Values for report table cells that were left empty, read from saved results only (23 Dec 2026).

Nothing is run, fitted or chosen. Each value is read or computed from a saved result file, and its source is recorded.

Usage: python scripts/report_table_values_v1.py   -> results/report_table_values_v1/summary.json
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/report_table_values_v1"
GEMINI = "results/generation_evaluation_v1/gemini_20261213_102830"


def read(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def gemini_times(condition: str) -> dict:
    path = f"{GEMINI}/generations_{condition}.jsonl"
    rows = [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]
    times = [r["generation"]["latency_seconds"] for r in rows if isinstance((r.get("generation") or {}).get("latency_seconds"), (int, float))]
    saved = read(f"{GEMINI}/summary.json")["conditions"][condition]["generation_latency_seconds_median"]
    median = float(np.median(times))
    if abs(median - saved) > 1e-6:
        sys.exit(f"median of {path} does not match the saved summary")
    return {"source": path, "answers": len(times), "median_seconds": round(median, 2),
            "p95_seconds": round(float(np.percentile(times, 95)), 2), "note": read(f"{GEMINI}/summary.json").get("latency_note")}


def main() -> None:
    target = OUT / "summary.json"
    if target.exists():
        sys.exit(f"{target} exists; it is written once")
    repeated = read("results/independent_validation_v1/summary.json")["repeated_flows"]
    hybrid = read("results/attack_mapping_baselines_v1/summary.json")["results"]["strict"]["card_hybrid"]
    with (ROOT / "results/analyst_workload_v1/tradeoff_tau_map.csv").open(encoding="utf-8") as handle:
        sweep = {round(float(r["tau_map"]), 3): r for r in csv.DictReader(handle)}
    highest = max(sweep)
    own = read("results/cross_dataset_adaptation_v1/summary.json")["raw"]["within_target_random_half"]["UNSW-NB15"]
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "gemini_answer_time": {c: gemini_times(c) for c in ("rag", "llm_only")},
        "accuracy_when_decided": {"source": "results/independent_validation_v1/summary.json",
                                  "one_copy_of_each_test_flow": round(repeated["one_copy_of_each_test_flow"]["accuracy_of_decided"], 4),
                                  "no_conflicting_twin_in_test": round(repeated["no_conflicting_twin_in_test"]["accuracy_of_decided"], 4)},
        "hybrid_distinct_techniques_in_top5": {"source": "results/attack_mapping_baselines_v1/summary.json",
                                               "value": hybrid["distinct_techniques_in_top5"]},
        "highest_mapping_threshold_in_sweep": {"source": "results/analyst_workload_v1/tradeoff_tau_map.csv", "tau_map": highest,
                                               "review": round(float(sweep[highest]["review"]), 4),
                                               "recommendations_really_attacks": round(float(sweep[highest]["recommendations_really_attacks"]), 4)},
        "unsw_model_on_own_data": {"source": "results/cross_dataset_adaptation_v1/summary.json", "split": "two random halves of UNSW-NB15",
                                   "roc_auc": round(own["roc_auc"], 4)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
