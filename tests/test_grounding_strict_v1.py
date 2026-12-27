import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grounding_strict_v1 as study  # noqa: E402


class SecondGroundingStudyTests(unittest.TestCase):
    def test_a_completed_item_replaces_only_its_own_statement(self):
        row = lambda condition, index, final, kind="hypotheses": {  # noqa: E731
            "generation_id": "f1", "case_id": "f1", "claim_type": kind, "claim_index": index, "condition": condition, "final": final}
        frame = pd.DataFrame([row("rag", 0, "no"), row("rag", 1, "yes"), row("rag", 0, "no", "recommendation"), row("rag_completed", 0, "yes"),
                              row("llm_only", 0, "yes"), row("llm_only_completed", 0, "no")])
        rag = study.with_completion(frame, "rag")
        self.assertEqual(rag.right.tolist(), [False, True, False])
        self.assertEqual(rag.right_completed.tolist(), [True, True, False])
        self.assertEqual(rag.changed.tolist(), [True, False, False])
        self.assertEqual(rag.action.tolist(), [False, False, True])
        self.assertEqual(study.with_completion(frame, "llm_only").right_completed.tolist(), [False])

    def test_totals_are_counted_per_flow_and_a_flow_without_statements_counts_zero(self):
        frame = pd.DataFrame({"case_id": ["a", "a", "b"], "action": [False, False, True], "right": [True, False, True]})
        np.testing.assert_array_equal(study.flow_totals(frame, "right", False, ["a", "b"]), [[1, 2], [0, 0]])

    def test_the_check_without_reviewer_1_uses_reviewer_2_in_part_a_only(self):
        import grounding_strict_checks_v1 as checks

        frame = pd.DataFrame({"part": ["part_a", "part_b"], "one": ["no", "no"], "two": ["yes", "yes"], "final": ["no", "no"]})
        self.assertEqual(checks.answers(frame, "without_r1_part_a").final.tolist(), ["yes", "no"])
        self.assertEqual(checks.answers(frame, "part_b").final.tolist(), ["no"])
        self.assertEqual(checks.answers(frame, "reviewer_2").final.tolist(), ["yes", "yes"])
        self.assertEqual(checks.side({"value": -0.02, "ci95": [-0.04, 0.01]}), (-1, 0))
        self.assertEqual(checks.side({"value": 0.02, "ci95": [0.01, 0.04]}), (1, 1))


if __name__ == "__main__":
    unittest.main()
