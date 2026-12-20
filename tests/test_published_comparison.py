import json
import unittest
from pathlib import Path

import numpy as np

from scripts.compare_published_unsw_v1 import DIVEKAR, OUT, SUPPORT, ZOGHI, published, scores

CONTEXT = Path(__file__).resolve().parents[1] / "results/classifier_context_v1/summary.json"


class TestPublishedComparison(unittest.TestCase):
    def test_scores_from_a_small_matrix(self):
        result = scores(np.array([[8, 2], [1, 9]]))
        self.assertAlmostEqual(result["accuracy"], 0.85)
        self.assertAlmostEqual(result["macro_f1"], (16 / 19 + 18 / 21) / 2)

    def test_published_tables_fit_the_official_test_file(self):
        self.assertEqual(int(SUPPORT.sum()), 82332)
        self.assertTrue(all(len(f1) == 10 for f1, _, _ in DIVEKAR.values()))
        self.assertTrue(all(np.shape(matrix) == (10, 10) for _, matrix in ZOGHI.values()))
        published()  # raises when a typed table does not match its printed totals

    def test_paper_accuracy_is_reproduced(self):
        rows = {r["model"]: r for r in published()}
        best = rows["The same with its two overlap rules (its best)"]
        self.assertAlmostEqual(best["balanced_accuracy"], np.mean([.4830, .6947, .2715, .7646, .7225, .9615, .9724, .8487, .9471, .8182]), places=2)

    @unittest.skipUnless((OUT / "summary.json").exists(), "result not on this machine")
    def test_saved_table_is_current(self):
        rows = [r for r in json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["rows"] if r["source"] != "ours"]
        self.assertEqual([round(r.get("macro_f1", 0), 6) for r in rows], [round(r.get("macro_f1", 0), 6) for r in published()])


class TestClassifierContext(unittest.TestCase):
    @unittest.skipUnless(CONTEXT.exists(), "result not on this machine")
    def test_gain_holds_when_unrated_techniques_count_against_it(self):
        strict = json.loads(CONTEXT.read_text(encoding="utf-8"))["results"]["strict"]["all"]
        self.assertGreater(strict["mrr_with_minus_without"]["without_upper_bound"]["ci95"][0], 0)
        self.assertGreater(strict["worst_case_all_60_flows"]["with_minus_without"]["ci95"][0], 0)


if __name__ == "__main__":
    unittest.main()
