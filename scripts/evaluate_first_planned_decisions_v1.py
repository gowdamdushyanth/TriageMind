"""Would the framework as first planned show any explanation on the 60 flows of the generation study? (23 Dec 2026)

Asked by the project guide (point 44): measure the contribution of each component. The last row of the ablation table (the
framework as first planned: configs/flow_pipeline_v1.json, the first calibrated Random Forest, hybrid retrieval and its mapping
confidence) had no grounding value, because no Gemini answer made with it on these flows was ever rated (two trial runs of
11 Dec 2026 covered 28 of them and were stopped). But its complete framework shows an
explanation only for a flow that passes its gates (classifier confidence, an attack category, a verified candidate, mapping
confidence at least tau_map), and these gates are decided before any text is generated. So the number of explanations that
would reach the analyst can be measured without Gemini. The study pipeline (configs/flow_pipeline_v3.json) and the app's
(configs/flow_pipeline_v6.json) are counted the same way, as the pipelines decide them ("as deployed").

Usage: python scripts/evaluate_first_planned_decisions_v1.py   -> results/first_planned_decisions_v1/summary.json
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from run_generation_evaluation_v1 import flows_to_explain  # noqa: E402

OUT = ROOT / "results/first_planned_decisions_v1"
PIPELINES = {"as_first_planned": "configs/flow_pipeline_v1.json", "study": "configs/flow_pipeline_v3.json",
             "app": "configs/flow_pipeline_v6.json"}


def gate(reason: str) -> str:
    for start, name in (("classifier confidence", "classifier confidence"), ("mapping confidence", "mapping confidence"),
                        ("no verified", "no verified candidate"), ("missing mapping", "no mapping confidence")):
        if reason.startswith(start):
            return name
    return reason


def main() -> dict:
    from src.pipeline.flow_triage import FlowTriagePipeline

    cases, ids, _ = flows_to_explain(60, False)
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id")
    result, retriever = {}, None
    for name, config in PIPELINES.items():
        pipeline = FlowTriagePipeline.from_defaults(config_path=ROOT / config, retriever=retriever)
        retriever = pipeline.retriever  # the same ATT&CK index; each pipeline sets its own ranking method
        outcomes, gates, mapping = Counter(), Counter(), []
        for case, flow in zip(cases, ids):
            decision = pipeline.triage(test.loc[flow].drop(["label", "attack_cat"]).to_dict(), flow_id=case)["decision"]
            outcomes[decision["outcome"]] += 1
            for reason in (decision.get("reasons") or []) if decision["outcome"] != "Recommendation" else []:
                gates[gate(reason)] += 1
                mapping += [float(v) for v in re.findall(r"mapping confidence ([0-9.]+)", reason)]
        result[name] = {"config": config, "pipeline_version": pipeline.pipeline_version, "retrieval_method": pipeline.retrieval_method,
                        "outcomes": dict(outcomes), "explanations_shown": int(outcomes.get("Recommendation", 0)),
                        "review_reasons": dict(gates), "highest_rejected_mapping_confidence": max(mapping) if mapping else None}
        print(name, result[name])
    summary = {"experiment": "first_planned_decisions_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "flows": len(cases), "pipelines": result,
               "note": "Decisions as each pipeline makes them. The study's reported complete framework uses leave-one-out decisions "
                       "of its mapping confidence instead (results/flow_mapping_confidence_v1), because that model was fitted on these flows."}
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
