"""Unit tests for the statistical helpers added on 11 Dec 2026 (synthetic inputs, no data files)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_grouped_three_model_folds_v1 import corrected_t  # noqa: E402
from explain_unsw_shap_v6 import aggregates, ranks, row_feature_scores, top_overlap  # noqa: E402


class TestCorrectedT(unittest.TestCase):
    def test_nadeau_bengio_value(self):
        diffs = pd.Series([0.01, 0.02, 0.03, 0.02, 0.02])
        out = corrected_t(diffs, test_fraction=0.2)
        # mean 0.02, sample variance 5e-5, corrected variance 5e-5 * (1/5 + 0.2/0.8) = 2.25e-5
        self.assertAlmostEqual(out["t"], 0.02 / np.sqrt(2.25e-5), places=9)
        self.assertEqual(out["df"], 4)
        self.assertLess(out["ci95"][0], 0.02)
        self.assertGreater(out["ci95"][1], 0.02)

    def test_zero_variance_returns_no_statistic(self):
        out = corrected_t(pd.Series([0.01] * 5), test_fraction=0.2)
        self.assertIsNone(out["t"])
        self.assertIsNone(out["p"])


class TestShapAggregation(unittest.TestCase):
    def test_ranks_descending_and_stable(self):
        self.assertEqual(ranks(np.array([3.0, 1.0, 2.0])).tolist(), [1, 3, 2])
        self.assertEqual(ranks(np.array([1.0, 1.0])).tolist(), [1, 2])

    def test_row_feature_scores_groups_encoded_columns(self):
        values = np.array([[[1.0, -3.0], [2.0, 2.0], [-4.0, 0.0]]])  # 1 row, 3 encoded columns, 2 classes
        mapping = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # encoded 0,1 -> raw 0; encoded 2 -> raw 1
        self.assertEqual(row_feature_scores(values, mapping).tolist(), [[4.0, 2.0]])

    def test_class_balanced_and_prevalence_weighted(self):
        scores = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
        labels = np.array(["A", "A", "B"])
        balanced, prevalence = aggregates(scores, labels, ["A", "B"], {"A": 3, "B": 1})
        self.assertEqual(balanced.tolist(), [1.0, 2.0])
        self.assertEqual(prevalence.tolist(), [1.5, 1.0])

    def test_top_overlap(self):
        a = pd.Series({"x": 3, "y": 2, "z": 1})
        b = pd.Series({"x": 1, "y": 3, "z": 2})
        self.assertEqual(top_overlap(a, b, k=2), 1)


if __name__ == "__main__":
    unittest.main()
