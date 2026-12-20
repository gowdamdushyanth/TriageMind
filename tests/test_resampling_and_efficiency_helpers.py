"""Unit tests for the helpers of evaluate_unsw_resampling_v1.py and benchmark_flow_pipeline_v2.py
(synthetic inputs, no data files)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_flow_pipeline_v2 import describe, working_set_bytes  # noqa: E402
from evaluate_unsw_resampling_v1 import MAX_DUPLICATION, resample  # noqa: E402


def labels(counts):
    return np.repeat(np.arange(len(counts)), counts)


class TestResample(unittest.TestCase):
    counts = [1000, 100, 10, 500, 50, 5]  # median class size 75

    def sizes(self, treatment, seed=0):
        y = labels(self.counts)
        positions = resample(y, treatment, np.random.default_rng(seed))
        return np.bincount(y[positions], minlength=len(self.counts)).tolist(), positions, y

    def test_none_and_weighted_keep_every_row_once(self):
        for treatment in ("none", "weighted"):
            sizes, positions, y = self.sizes(treatment)
            self.assertEqual(sizes, self.counts)
            self.assertEqual(positions.tolist(), list(range(len(y))))

    def test_under_cuts_large_classes_to_the_median_without_repeats(self):
        sizes, positions, _ = self.sizes("under")
        self.assertEqual(sizes, [75, 75, 10, 75, 50, 5])
        self.assertEqual(len(np.unique(positions)), len(positions))

    def test_over_raises_small_classes_to_the_median_with_the_duplication_cap(self):
        sizes, _, _ = self.sizes("over")
        self.assertEqual(MAX_DUPLICATION, 10)
        self.assertEqual(sizes, [1000, 100, 75, 500, 75, 50])  # 10 -> 75; 50 -> 75; 5 -> 50 (cap 10 x 5)

    def test_under_over_does_both(self):
        sizes, _, _ = self.sizes("under_over")
        self.assertEqual(sizes, [75, 75, 75, 75, 75, 50])

    def test_original_rows_are_kept_when_oversampling(self):
        _, positions, y = self.sizes("over")
        small = np.flatnonzero(y == 2)
        self.assertTrue(set(small.tolist()) <= set(positions.tolist()))

    def test_same_seed_same_rows_and_sorted(self):
        _, first, _ = self.sizes("under_over", seed=7)
        _, second, _ = self.sizes("under_over", seed=7)
        self.assertEqual(first.tolist(), second.tolist())
        self.assertTrue(np.all(np.diff(first) >= 0))

    def test_absent_classes_are_ignored(self):
        y = labels([0, 40, 0, 10])
        positions = resample(y, "under_over", np.random.default_rng(0))
        self.assertEqual(np.bincount(y[positions], minlength=4).tolist(), [0, 25, 0, 25])


class TestEfficiencyHelpers(unittest.TestCase):
    def test_describe(self):
        out = describe([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(out["n"], 4)
        self.assertAlmostEqual(out["mean"], 0.25)
        self.assertAlmostEqual(out["median"], 0.25)
        self.assertAlmostEqual(out["max"], 0.4)
        self.assertEqual(describe([]), {"n": 0})

    def test_working_set_reports_peak_at_least_current(self):
        memory = working_set_bytes()
        self.assertEqual(set(memory), {"peak", "current"})
        if sys.platform == "win32":
            self.assertIsInstance(memory["peak"], int)
            self.assertGreaterEqual(memory["peak"], memory["current"])
            self.assertGreater(memory["current"], 0)


if __name__ == "__main__":
    unittest.main()
