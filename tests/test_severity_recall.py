import json
import unittest
from pathlib import Path

from scripts.evaluate_severity_recall_v1 import TOLERANCE, choose

SUMMARY = Path(__file__).resolve().parents[1] / "results/severity_recall_v1/summary.json"


def scores(**by_bonus):
    return {float(b.replace("b", "").replace("_", ".")): {"macro_f1": {"mean": f1}, "recall_High+": {"mean": recall}}
            for b, (f1, recall) in by_bonus.items()}


class TestSeverityRecallChoice(unittest.TestCase):
    def test_takes_the_best_recall_within_the_allowed_loss(self):
        self.assertEqual(choose(scores(b0=(0.66, 0.69), b0_5=(0.65, 0.81), b1=(0.61, 0.83))), 0.5)

    def test_keeps_the_plain_search_when_every_other_one_loses_too_much(self):
        self.assertEqual(choose(scores(b0=(0.66, 0.69), b1=(0.66 - TOLERANCE - 0.01, 0.99))), 0.0)

    @unittest.skipUnless(SUMMARY.exists(), "result not on this machine")
    def test_saved_result_follows_the_rule_and_left_the_app_alone(self):
        saved = json.loads(SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(saved["chosen_bonus"], choose({float(b): s for b, s in saved["cross_validated_on_300"].items()}))
        self.assertFalse(saved["adoption_rule_met"])
        self.assertFalse(saved["app_configuration_changed"])


if __name__ == "__main__":
    unittest.main()
