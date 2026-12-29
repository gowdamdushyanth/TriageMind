"""The decision rule of scripts/analyst_workload_v2.py on made-up flows."""

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location("analyst_workload_v2", Path(__file__).resolve().parents[1] / "scripts/analyst_workload_v2.py")
workload = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workload)


def flow(**changed) -> dict:
    return {"classifier_confidence": 0.9, "predicted": "Exploits", "attack_cat": "Exploits", "category_rated": True, "first": "T1190",
            "search_first": "T1190", "mapping": 0.6, "reason": "", **changed}


class AnalystWorkloadV2Test(unittest.TestCase):
    def test_each_way_of_the_rule(self) -> None:
        cases = [("recommendation", {}), ("review_category", {"classifier_confidence": 0.5}), ("closed", {"predicted": "Normal"}),
                 ("review_technique", {"mapping": 0.1}), ("recommendation", {"mapping": 0.1, "reason": "ratings"}),
                 ("review_technique", {"category_rated": False}), ("review_technique", {"first": "T1499"})]
        result = workload.decide(pd.DataFrame([flow(**changed) for _, changed in cases]), 0.534, 0.412)
        self.assertEqual(list(result), [expected for expected, _ in cases])

    def test_a_closed_attack_counts_as_missed(self) -> None:
        flows = pd.DataFrame([flow(), flow(predicted="Normal"), flow(predicted="Normal", attack_cat="Normal"), flow(classifier_confidence=0.1)])
        result = workload.outcome(flows, workload.decide(flows, 0.534, 0.412))
        self.assertAlmostEqual(result["false_dismissal_rate"], 1 / 3)
        self.assertAlmostEqual(result["review_share"], 0.25)
        self.assertEqual(result["recommendation"]["right_category"], 1.0)


if __name__ == "__main__":
    unittest.main()
