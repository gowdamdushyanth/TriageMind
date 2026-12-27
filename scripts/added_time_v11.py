"""How much longer does one alert take with pipeline v11 than with v10? (27 Dec 2026, no request)

100 flows of the training file, 80 attacks and 20 normal flows. Each one is triaged by both pipelines, one after the other, in turn first v10 and first v11.
v11 adds one step before the explanation: all names that fit an attack.

Usage: python scripts/added_time_v11.py   -> results/live_check_v11/added_time.json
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

OUT = ROOT / "results/live_check_v11/added_time.json"


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already measured.")
    table = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv", low_memory=False)
    flows = pd.concat([table[table.label == 1].sample(80, random_state=11), table[table.label == 0].sample(20, random_state=11)]).sample(frac=1, random_state=11)
    rows = flows.drop(columns=["id", "attack_cat", "label"]).to_dict("records")
    old = FlowTriagePipeline.from_defaults(config_path=ROOT / "configs/flow_pipeline_v10.json")
    new = FlowTriagePipeline.from_defaults(config_path=ROOT / "configs/flow_pipeline_v11.json", retriever=old.retriever)
    for pipeline in (old, new, old, new):  # warm up
        pipeline.triage(rows[0])
    took, same = {"v10": [], "v11": []}, 0
    for i, row in enumerate(rows):
        reports = {}
        for name, pipeline in (("v10", old), ("v11", new))[:: 1 if i % 2 else -1]:
            started = time.perf_counter()
            reports[name] = pipeline.triage(row)
            took[name].append((time.perf_counter() - started) * 1000)
        a, b = reports["v10"], reports["v11"]
        same += a["decision"] == b["decision"] and a["severity"]["severity"] == b["severity"]["severity"]
    added = np.array(took["v11"]) - np.array(took["v10"])
    result = {"note": __doc__, "flows": len(rows), "median_ms": {k: round(float(np.median(v)), 1) for k, v in took.items()}, "median_added_ms": round(float(np.median(added)), 1),
              "same_decision_and_severity": same}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "note"})


if __name__ == "__main__":
    main()
