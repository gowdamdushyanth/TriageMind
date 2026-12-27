"""The added three-reviewer analysis of the second timed study, on made-up answers."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import workload_study_v2_third as third  # noqa: E402


def made_up(right_with: bool, right_alone: bool) -> pd.DataFrame:
    rows = []
    for slot, with_block in ((1, "B"), (2, "A"), (3, "B")):
        for block in "AB":
            for i in range(10):
                label, condition = i % 2, "with" if block == with_block else "alone"
                right = right_with if condition == "with" else right_alone
                truth = "attack" if label else "normal"
                said = truth if right else ("normal" if label else "attack")
                rows.append({"case_id": f"{block}{i}", "block": block, "slot": slot, "condition": condition, "attack": said,
                             "action": "escalate" if said == "attack" else "close", "category": "Exploits", "seconds": "10.0" if condition == "with" else "20.0",
                             "dataset_label": label, "dataset_attack_cat": "Exploits" if label else "Normal", "tm_category": "Exploits" if label else "Normal"})
    return third.score(pd.DataFrame(rows))


class ThirdReviewerTests(unittest.TestCase):
    def setUp(self):
        self.resamples, third.interval.__defaults__ = third.interval.__defaults__, (200,)

    def tearDown(self):
        third.interval.__defaults__ = self.resamples

    def test_a_clear_gain_is_found(self):
        result = third.evaluate(made_up(True, False))
        main = result["three_people"]["decision_right"]
        self.assertEqual((main["estimate"], main["low"], main["high"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(result["three_people"]["time_ratio_with_over_without"]["estimate"], 0.5)
        self.assertEqual(result["three_people"]["attack_closed"]["estimate"], -1.0)
        self.assertEqual(result["paired_test_reviewers_3_and_2"]["right_only_with"], 20)
        self.assertEqual(result["following_triagemind"]["triagemind_right"]["followed"], 30)

    def test_no_difference_gives_zero(self):
        result = third.evaluate(made_up(True, True))
        self.assertEqual(result["three_people"]["decision_right"]["estimate"], 0.0)
        self.assertIsNone(result["paired_test_reviewers_3_and_2"]["exact_p_two_sided"])
        self.assertEqual(result["agreement_1_and_3"]["both"]["same"], 20)

    def test_a_harder_block_does_not_look_like_a_gain(self):
        answers = made_up(True, True)
        answers.loc[answers["block"] == "A", "decision_right"] = 0.0
        self.assertEqual(third.effect(answers, "decision_right"), 0.0)

    def test_the_interval_estimate_equals_the_plain_estimate(self):
        answers = made_up(True, False)
        answers.loc[::3, "decision_right"] = 0.0
        self.assertAlmostEqual(third.interval(answers, "decision_right")["estimate"], third.effect(answers, "decision_right"))


if __name__ == "__main__":
    unittest.main()
