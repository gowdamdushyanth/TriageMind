"""Grounding form checker (invented rows only; no human answers)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_grounding_forms_v1 import guide_parts, page, problems_in  # noqa: E402
from src.evaluation.grounding_metrics import REVIEWER_FIELDS  # noqa: E402


def row(number, kind):
    blank = {name: "" for name in REVIEWER_FIELDS}
    return {**blank, "item_id": f"G{number}", "case_id": "c", "claim_type": kind, "claim_text": f"text {number}",
            "cited_refs": "LOG-L000007", "cited_evidence_text": "LOG-L000007: state: FIN"}


GUIDE_FOLDER = ROOT / "data/human_study_v1/grounding/gemini_20261213_102830"  # local only, not in git
EXPECTED = [row(1, "observed_facts"), row(2, "recommendation")]


def filled():
    one = {**EXPECTED[0], "reviewer_id": "A", "supported_by_cited_evidence": "yes"}
    return [one, {**EXPECTED[1], "reviewer_id": "A", "recommendation_supported": "no"}]


class TestReturnedFile(unittest.TestCase):
    def test_complete_file_is_accepted(self):
        self.assertEqual(problems_in(filled(), EXPECTED, 1, {"B"}), [])

    def test_faults_are_refused(self):
        for change in ({"supported_by_cited_evidence": ""}, {"claim_text": "edited"}, {"reviewer_id": "Z"},
                       {"recommendation_supported": "yes"}, {"item_id": "G9"}):
            rows = filled()
            rows[0] = {**rows[0], **change}
            self.assertTrue(problems_in(rows, EXPECTED, 1, set()), change)
        self.assertTrue(problems_in(filled(), EXPECTED, 2, {"a"}))
        self.assertTrue(problems_in(filled()[:1], EXPECTED, 1, set()))

    def test_adjudicator_file(self):
        rows = [{"item_id": r["item_id"], "final_judgement": "no", "adjudicator_id": "C", "comment": ""} for r in EXPECTED]
        self.assertEqual(problems_in(rows, EXPECTED, 3, {"A", "B"}), [])
        rows[0]["final_judgement"] = "maybe"
        self.assertTrue(problems_in(rows, EXPECTED, 3, set()))


class TestPage(unittest.TestCase):
    def test_page_holds_the_rows_but_no_answers_or_condition(self):
        leaked = [{**EXPECTED[0], "condition": "llm_only", "reviewer_id": "SECRET"}]
        text = page("t", leaked, REVIEWER_FIELDS, "f.csv", "k", "", {}, "")
        self.assertIn("text 1", text)
        self.assertNotIn("SECRET", text)
        self.assertNotIn("llm_only", text)

    @unittest.skipUnless(GUIDE_FOLDER.is_dir(), "reviewer guide not on this machine")
    def test_every_flow_field_has_a_glossary_entry(self):
        _, glossary = guide_parts(GUIDE_FOLDER)
        for name in ("dur", "spkts", "dbytes", "sttl", "ct_srv_src", "ct_dst_sport_ltm", "response_body_len"):
            self.assertIn(name, glossary)


if __name__ == "__main__":
    unittest.main()
