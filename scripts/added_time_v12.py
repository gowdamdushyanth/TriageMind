"""Pipeline v12 beside v11 on the same flows: is everything else the same, and how much longer does one alert take? (27 Dec 2026, no request)

200 flows of the training file, 160 attacks and 40 normal flows; every second one also has its destination port (results/all_names_v2/training_ports.npz).
Each one is triaged by both pipelines, in turn first v11 and first v12. Only the names shown beside the category may differ. The names model has learned
from these flows, so nothing about its quality follows from them.

Usage: python scripts/added_time_v12.py   -> results/live_check_v12/added_time.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.flow_triage import FlowTriagePipeline  # noqa: E402

OUT = ROOT / "results/live_check_v12/added_time.json"
SAME = ("severity", "decision", "mitre_candidates", "selected_technique", "recommendation", "confidence")


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already measured.")
    table = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv", low_memory=False)
    packed = np.load(ROOT / "results/all_names_v2/training_ports.npz")
    table["dsport"] = next(packed[key] for key in packed.files if len(packed[key]) == len(table))
    flows = pd.concat([table[table.label == 1].sample(160, random_state=12), table[table.label == 0].sample(40, random_state=12)]).sample(frac=1, random_state=12)
    rows = flows.drop(columns=["id", "attack_cat", "label"]).to_dict("records")
    for i, row in enumerate(rows):
        if i % 2 or row["dsport"] < 0:
            del row["dsport"]
    old = FlowTriagePipeline.from_defaults(config_path=ROOT / "configs/flow_pipeline_v11.json")
    new = FlowTriagePipeline.from_defaults(config_path=ROOT / "configs/flow_pipeline_v12.json", retriever=old.retriever)
    for pipeline in (old, new, old, new):  # warm up
        pipeline.triage(rows[0])
    took, same, names, order, port = {"v11": [], "v12": []}, 0, 0, 0, 0
    for i, row in enumerate(rows):
        reports = {}
        for name, pipeline in (("v11", old), ("v12", new))[:: 1 if i % 2 else -1]:
            started = time.perf_counter()
            reports[name] = pipeline.triage(row)
            took[name].append((time.perf_counter() - started) * 1000)
        a, b = reports["v11"], reports["v12"]
        same += all(json.dumps(a[part], sort_keys=True, default=str) == json.dumps(b[part], sort_keys=True, default=str) for part in SAME)
        shown = [r["attack_category"].get("possible") or [] for r in (a, b)]
        names += set(shown[0]) != set(shown[1])
        order += shown[0] != shown[1] and set(shown[0]) == set(shown[1])
        port += b["attack_category"].get("destination_port_used") is not None  # port 0 is a value too
    result = {"note": __doc__, "flows": len(rows), "median_ms": {k: round(float(np.median(v)), 1) for k, v in took.items()},
              "median_added_ms": round(float(np.median(np.array(took["v12"]) - np.array(took["v11"]))), 1), "same_except_the_names": same, "other_names": names, "same_names_in_another_order": order, "flows_named_with_the_port": port}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "note"})


if __name__ == "__main__":
    main()
