"""Saved XGBoost and example-search results say what the README and the app say, and their helpers work."""

import json
import unittest
from pathlib import Path

import numpy as np

from scripts.evaluate_example_search_sigma_v1 import mrr_difference, summary

ROOT = Path(__file__).resolve().parents[1]


def saved(name):
    path = ROOT / "results" / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class TestHelpers(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(summary(np.array([1, 2, 20]))["recall_at_1"], 1 / 3)
        gap = mrr_difference(np.array([2, 2, 2]), np.array([1, 1, 1]), ["a", "a", "b"])
        self.assertEqual((gap["difference"], gap["low"], gap["high"]), (0.5, 0.5, 0.5))


class TestSavedResults(unittest.TestCase):
    @unittest.skipUnless(saved("example_search_sigma_v1"), "result not on this machine")
    def test_chosen_search_wins_on_the_test_half(self):
        data = saved("example_search_sigma_v1")
        self.assertEqual(data["chosen"], "D")
        self.assertGreater(data["test_half_differences"]["form"]["D - B"]["low"], 0)

    @unittest.skipUnless(saved("example_search_flows_v1"), "result not on this machine")
    def test_network_alerts_keep_the_rated_search(self):
        data = saved("example_search_flows_v1")
        strict = data["results"]["strict"]
        self.assertLess(strict["examples"]["lower"]["mrr"], strict["app"]["lower"]["mrr"])
        self.assertTrue(data["decision"].startswith("open"))

    @unittest.skipUnless(saved("unsw_xgboost_v1"), "result not on this machine")
    def test_xgboost_used_the_official_files(self):
        data = saved("unsw_xgboost_v1")
        self.assertTrue(data["training_sha256"].startswith("bec7dd5e") and data["test_sha256"].startswith("734fe664"))
        self.assertEqual(set(data["grouped_five_fold"]), {"balanced", "unweighted", "tuned"})


if __name__ == "__main__":
    unittest.main()
