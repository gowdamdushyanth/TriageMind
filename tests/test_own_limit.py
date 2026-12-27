"""An organisation sets the limit for recommendations with its own judged alerts (guide's points 41, 42)."""

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
from src.pipeline.own_limit import LEAST, NO_LIMIT, from_decisions, own_limit  # noqa: E402


def decisions(sure, says="attack", category="Exploits", start=0):
    return [{"input_sha256": f"{start + i}", "tm_category": category, "tm_probability": p, "analyst_says": says} for i, p in enumerate(sure)]


class OwnLimit(unittest.TestCase):
    def test_the_lowest_limit_with_few_errors(self):
        self.assertEqual(own_limit([0.9] * 30 + [0.8] * 30 + [0.6] * 30, [0] * 60 + [1] * 30), 0.8)
        self.assertEqual(own_limit([0.9] * 19, [0] * 19), 0.9)
        for sure, wrong in (([0.9] * 18, [0] * 18), ([], []), ([0.9] * 50, [1] * 50)):
            self.assertIsNone(own_limit(sure, wrong))

    def test_equal_confidences_are_not_split(self):
        self.assertIsNone(own_limit([0.9] * 40, [0] * 30 + [1] * 10))

    def test_every_alert_needs_both_values(self):
        with self.assertRaises(ValueError):
            own_limit([0.9, 0.8], [0])

    def test_decisions_of_the_app(self):
        few = from_decisions(decisions([0.9] * (LEAST - 1)))
        self.assertEqual((few["judged"], few["limit"]), (LEAST - 1, None))
        good = from_decisions(decisions([0.9] * 80) + decisions([0.6] * 40, says="normal", start=80))  # wrong below 0.9
        self.assertEqual((good["judged"], good["wrong"], good["limit"]), (120, 40, 0.9))
        self.assertEqual(from_decisions(decisions([0.9] * 100, says="normal"))["limit"], NO_LIMIT)
        self.assertEqual(from_decisions(decisions([0.9] * 100, says="normal", category="Normal"))["wrong"], 0)
        self.assertEqual(from_decisions(decisions([0.9] * 100, says="cannot tell"))["judged"], 0)

    def test_only_the_newest_answer_counts(self):
        newest_first = decisions([0.9] * 100, says="attack") + decisions([0.9] * 100, says="normal")
        self.assertEqual((from_decisions(newest_first)["judged"], from_decisions(newest_first)["wrong"]), (100, 0))

    def test_the_pipeline_only_gets_more_careful(self):
        from src.risk.abstention import ABSTENTION_MESSAGE
        from test_flow_triage_pipeline import make_pipeline, row

        pipeline = make_pipeline({"Normal": 0.9, "Exploits": 0.1})
        before = pipeline.triage(row())["decision"]
        self.assertNotEqual(before["outcome"], ABSTENTION_MESSAGE)
        self.assertEqual(pipeline.triage(row(), own_limit=0.1)["decision"], before)  # a lower limit changes nothing
        for limit, words in ((0.95, "0.900 < own limit 0.950"), (NO_LIMIT, "no limit keeps")):
            after = pipeline.triage(row(), own_limit=limit)["decision"]
            self.assertEqual(after["outcome"], ABSTENTION_MESSAGE)
            self.assertIn(words, after["reasons"][0])

    def test_the_page_puts_it_in_words(self):
        from app.views.network_flow_view import _own_limit_words, reason_words
        from src.pipeline.flow_triage import NO_OWN_LIMIT

        self.assertIn("95%", reason_words("classifier confidence 0.900 < own limit 0.950"))
        self.assertIn("a person decides every alert", reason_words(NO_OWN_LIMIT))
        for limit, words in ((None, "From 100 on"), (NO_LIMIT, "every alert goes to a person"), (0.8, "at least 80% sure")):
            self.assertIn(words, _own_limit_words({"judged": 120, "wrong": 3, "needed": 100, "limit": limit}))

    def test_the_numbers_match_the_saved_result(self):
        saved = json.loads((ROOT / "results/guide_deferral_v1/summary.json").read_text(encoding="utf-8"))
        ways = saved["ways"]["5% allowed"]
        self.assertEqual(saved["reading"], {"common limit": "does not hold", "own limit": "holds"})
        numbers = (saved["test"]["organisations"], f"{ways['own limit']['share_with_a_recommendation']:.0%}", f"{ways['own limit']['wrong_among_them']:.1%}",
                   f"{saved['if_every_incident_got_a_recommendation']['wrong']:.0%}", f"{ways['common limit']['share_with_a_recommendation']:.1%}")
        self.assertEqual(numbers, (159, "48%", "2.5%", "33%", "0.1%"))
        module = re.sub(r"\s+", " ", (ROOT / "src/pipeline/own_limit.py").read_text(encoding="utf-8"))
        self.assertIn("Test on 159 organisations that played no part before: 48% of the later incidents got a recommendation and 2.5% of these were wrong", module)


if __name__ == "__main__":
    unittest.main()
