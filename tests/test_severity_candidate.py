"""Pre-registered severity candidate check (synthetic inputs only; no human labels)."""

import math
import unittest

from src.evaluation.severity_candidate import (
    HIGH_RECALL_FLOOR, MIN_HIGH_CASES, T_I_BOTH_FEATURES, candidate_decision, paired_bootstrap_difference, predict, t_i_both,
)


class TestSeverityCandidate(unittest.TestCase):
    def test_t_i_both_is_the_mean_of_eight_normalised_features(self):
        bounds = {name: math.e - 1 for name in T_I_BOTH_FEATURES}  # log1p(bound) = 1
        row = {name: 0.0 for name in T_I_BOTH_FEATURES}
        row["dbytes"] = math.e - 1  # normalises to 1.0
        self.assertAlmostEqual(t_i_both(row, bounds), 1 / 8)
        with self.assertRaises(ValueError):
            t_i_both({k: v for k, v in row.items() if k != "dload"}, bounds)

    def test_predict_uses_weights_and_thresholds(self):
        components = {"a": [0, 0, 0, 0, 1.0], "b": [0, 0, 0, 0, 0.2]}
        weights = {"P_A": 0, "C_A": 0, "E_X": 0, "I_P": 0, "T_I": 1.0}
        self.assertEqual(predict(components, ["a", "b"], weights, (0.3, 0.6, 0.9)), ["Critical", "Low"])

    def test_decision_rule(self):
        adopted = {"macro_f1_over_present_classes": 0.60, "high_recall": 0.95}
        better = {"macro_f1_over_present_classes": 0.70, "high_recall": 0.85}
        worse = {"macro_f1_over_present_classes": 0.55, "high_recall": 1.0}
        missing_high = {"macro_f1_over_present_classes": 0.70, "high_recall": 0.50}
        self.assertEqual(candidate_decision(adopted, better, MIN_HIGH_CASES, 0.86)["decision"], "ADOPT_CANDIDATE")
        self.assertEqual(candidate_decision(adopted, worse, MIN_HIGH_CASES, 0.86)["decision"], "KEEP_ADOPTED")
        self.assertEqual(candidate_decision(adopted, missing_high, MIN_HIGH_CASES, 0.86)["decision"], "KEEP_ADOPTED")
        # Too few adjudicated High cases: condition 2 falls back to the cross-validated High recall.
        few = candidate_decision(adopted, missing_high, MIN_HIGH_CASES - 1, 0.86)
        self.assertEqual(few["decision"], "ADOPT_CANDIDATE")
        self.assertIn("cross-validation", few["condition_2_high_recall"]["judged_on"])
        self.assertEqual(candidate_decision(adopted, missing_high, 0, HIGH_RECALL_FLOOR - 0.01)["decision"], "KEEP_ADOPTED")
        self.assertEqual(candidate_decision({"macro_f1_over_present_classes": None}, better, 9, 0.9)["decision"], "NOT_DECIDED")

    def test_paired_bootstrap_difference(self):
        truth = ["Low", "Medium", "High"] * 10
        perfect, constant = list(truth), ["Low"] * 30
        result = paired_bootstrap_difference(truth, perfect, constant, replicates=200)
        self.assertGreater(result["difference"], 0.5)
        self.assertLessEqual(result["ci95"][0], result["difference"])
        self.assertGreaterEqual(result["ci95"][1], result["ci95"][0])


if __name__ == "__main__":
    unittest.main()
