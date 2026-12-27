"""A technique number that ATT&CK does not have refuses the answer, wherever it stands (pipeline v12; guide's points 38 and 39)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ai.number_check import technique_numbers, unknown_numbers  # noqa: E402

KNOWN = {"T1046", "T1059", "T1059.001"}


class NumberCheck(unittest.TestCase):
    def test_finds_a_number_in_every_writing(self):
        for text in ("T4711", "t4711", "T-4711", "T 4711", "T#4711", "(T4711)", "\uff34\uff14\uff17\uff11\uff11", "T\u200b4711", "T47II".replace("I", "1")):
            self.assertEqual(technique_numbers(text), ["T4711"], text)
        self.assertEqual(technique_numbers("T1O46 and T1059.OO1, T1059/001"), ["T1046", "T1059.001"])

    def test_other_numbers_are_no_technique(self):
        for text in ("TCP 4711", "port 4711", "ST4711", "T47112", "T471", "TOOO0x", ""):
            self.assertEqual(technique_numbers(text), [], text)
        self.assertEqual(technique_numbers("T1046, 500 bytes"), ["T1046"])

    def test_every_text_of_the_answer_is_searched(self):
        for answer in ({"summary_claims": [{"text": "It is T9999.", "evidence_refs": ["L1"]}]}, {"hypotheses": [{"text": "x", "uncertainty": "or T9999"}]}, {"limitations": ["not T9999"]},
                       {"recommended_actions": [{"text": "Read about T9999.001"}]}, {"mitre_mappings": [{"technique_id": "T9999"}]}):
            self.assertEqual(len(unknown_numbers(answer, KNOWN)), 1, answer)
        self.assertEqual(unknown_numbers({"summary_claims": [{"text": "T1046 or T1059.001", "evidence_refs": ["T9999"]}]}, KNOWN), [])

    def test_a_number_from_the_log_may_be_quoted_but_not_given_as_a_technique(self):
        self.assertEqual(unknown_numbers({"summary_claims": [{"text": "User t4711 logged in."}]}, KNOWN, "user=t4711"), [])
        self.assertEqual(len(unknown_numbers({"mitre_mappings": [{"technique_id": "T4711"}]}, KNOWN, "user=t4711")), 1)

    def test_the_saved_result(self):
        saved = json.loads((ROOT / "results/invented_numbers_v1/summary.json").read_text(encoding="utf-8"))
        false = [k for k in saved["planted"] if k != "real, not a candidate"]
        self.assertTrue(saved["adopted"])
        self.assertEqual((sum(saved["planted"][k] for k in false), sum(saved["outcome"]["with the change"][k]["refused"] for k in false)), (3552, 3552))
        self.assertEqual([part["with the change"] for part in saved["unchanged_answers_refused"].values()], [0, 0])


if __name__ == "__main__":
    unittest.main()
