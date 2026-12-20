"""Scoring rules of the UWF ATT&CK mapping benchmark and the UNSW-NB15 limits analysis, on small hand-checked inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_unsw_limits_v1 as limits  # noqa: E402
import evaluate_attack_mapping_uwf_v1 as uwf  # noqa: E402


class MappingScoreTests(unittest.TestCase):
    def test_every_technique_counts_equally(self):
        truth = pd.Series(["A"] * 9 + ["B"])
        self.assertAlmostEqual(uwf.balanced(np.array([True] * 9 + [False]), truth), 0.5)

    def test_threshold_is_the_lowest_that_reaches_the_target(self):
        truth = pd.Series(["A", "A", "A", "A"])
        score, right = np.array([0.3, 0.5, 0.8, 0.9]), np.array([False, False, True, True])
        self.assertEqual(uwf.lowest_threshold(score, right, truth, np.ones(4, bool)), 0.51)
        self.assertEqual(uwf.lowest_threshold(score, np.zeros(4, bool), truth, np.ones(4, bool)), 1.01)

    def test_missing_technique_scores_zero(self):
        scores = uwf.rank_scores(np.array([np.inf, 1.0]), pd.Series(["A", "B"]))
        self.assertEqual((scores["recall_at_1"], scores["mrr"]), (0.5, 0.5))

    def test_cards_do_not_reveal_the_label_or_addresses(self):
        row = pd.Series({**dict.fromkeys(uwf.NUMERIC, -1.0), "proto": "tcp", "service": "none", "conn_state": "S0", "history": "S",
                         "technique": "T1595", "src_ip_zeek": "10.0.0.1"})
        for text in uwf.cards(row).values():
            self.assertNotIn("T1595", text)
            self.assertNotIn("10.0.0.1", text)


class LimitTests(unittest.TestCase):
    def test_majority_rule(self):
        vector, label = pd.Series([1, 1, 1, 2]), pd.Series(["x", "x", "y", "y"])
        self.assertEqual(limits.majority(vector, label).tolist(), ["x", "x", "x", "y"])

    def test_families_join_only_strongly_overlapping_categories(self):
        vector, label = pd.Series([1, 2, 1, 2, 3, 4]), pd.Series(["a", "a", "b", "b", "b", "c"])
        self.assertEqual(limits.families(vector, label)[0], {"a": "a+b", "b": "a+b", "c": "c"})

    def test_risk_coverage_areas(self):
        area = limits.areas(np.array([0.9, 0.8]), np.array([False, True]))
        self.assertAlmostEqual(area["aurc"], 0.25)
        self.assertAlmostEqual(area["augrc"], 0.25)
        tied = limits.areas(np.array([0.5, 0.5]), np.array([False, True]))
        self.assertAlmostEqual(tied["aurc"], 0.5)


if __name__ == "__main__":
    unittest.main()
