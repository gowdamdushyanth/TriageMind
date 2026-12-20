import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_grounding_conditions_v1 as study  # noqa: E402


def form(answers):
    return pd.DataFrame({"item_id": ["a", "b"], "supported_by_cited_evidence": [answers[0], ""],
                         "recommendation_supported": ["", answers[1]]})


class GroundingConditions(unittest.TestCase):
    def test_third_reviewer_decides_only_disagreements(self):
        third = pd.DataFrame({"item_id": ["a", "b"], "final_judgement": ["no", "no"]})
        final = study.final_judgements(form(["yes", "yes"]), form(["yes", "no"]), third)
        self.assertEqual(final.to_dict(), {"a": "yes", "b": "no"})

    def test_missing_third_answer_is_an_error(self):
        third = pd.DataFrame({"item_id": ["a"], "final_judgement": ["no"]})
        with self.assertRaises(ValueError):
            study.final_judgements(form(["yes", "yes"]), form(["yes", "no"]), third)

    def test_compare_counts(self):
        rows = pd.DataFrame({"case_id": ["x", "x", "y", "y"], "condition": ["llm_only", "rag"] * 2,
                             "supported": [True, True, True, False]})
        result = study.compare(rows)
        self.assertEqual(result["rag"]["unsupported"], 1)
        self.assertEqual(result["rag_minus_llm_only_points"]["estimate"], -50.0)


if __name__ == "__main__":
    unittest.main()
