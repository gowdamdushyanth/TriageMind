"""Does the app's own pipeline give the decisions of the whole-file count? (27 Dec 2026)

scripts/evaluate_feedback_effect_v1.py decides 82,332 flows in batches. This check runs the app's pipeline v10 flow by flow on a sample (20 flows of every
decision and predicted type, seed 10) and compares category, decision and technique.

Usage: python scripts/check_pipeline_v10_batch_v1.py   -> results/feedback_ranking_v2/check_against_the_app.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.flow_triage import FlowTriagePipeline  # noqa: E402

FOLDER, TEST = ROOT / "results/feedback_ranking_v2", ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"


def main() -> None:
    saved = pd.read_csv(FOLDER / "effect_per_flow.csv.gz", keep_default_na=False)
    sample = saved.groupby(["predicted", "new_decision"], group_keys=False).sample(frac=1, random_state=10).groupby(["predicted", "new_decision"]).head(20)
    flows, pipe, wrong = pd.read_csv(TEST, low_memory=False).set_index("id"), FlowTriagePipeline.from_defaults(), []
    for row in sample.itertuples():
        report = pipe.triage(flows.loc[row.official_test_id].drop(["label", "attack_cat"]).to_dict())
        best = (report.get("technique_ranking") or [{"technique_id": ""}])[0]["technique_id"]
        same = (report["attack_category"]["predicted"] == row.predicted and report["decision"]["outcome"] == row.new_decision
                and (row.first == "" or best == row.first) and (report["selected_technique"] is None or report["selected_technique"]["technique_id"] == row.first))
        if not same:
            wrong.append(int(row.official_test_id))
    result = {"pipeline": pipe.pipeline_version, "flows": len(sample), "different": wrong, "by_decision": sample.new_decision.value_counts().to_dict()}
    (FOLDER / "check_against_the_app.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
