import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_unsw_group_disjoint import make_exact_groups
from scripts.run_unsw_calibration_abstention import (
    ece,
    multiclass_brier,
    risk_coverage_rows,
    select_abstention_threshold,
    selective_performance,
    split_report,
)


class TestCalibrationResearchCalculations(unittest.TestCase):
    def test_multiclass_brier_is_mean_rowwise_sum_of_squared_errors(self):
        result = multiclass_brier(
            np.array(["a", "b"], dtype=object),
            np.array([[0.8, 0.2], [0.25, 0.75]]),
            ["a", "b"],
        )
        self.assertAlmostEqual(result, 0.1025)

    def test_equal_width_ece_uses_confidence_accuracy_gap(self):
        result = ece(np.array([0.1, 0.9]), np.array([True, False]), bins=15)
        self.assertAlmostEqual(result, 0.9)

    def test_risk_coverage_is_one_minus_accuracy_among_covered_rows(self):
        rows = risk_coverage_rows(
            np.array(["b", "b", "a"], dtype=object),
            np.array([[0.9, 0.1], [0.4, 0.6], [0.55, 0.45]]),
            ["a", "b"],
            "synthetic",
            "validation",
        )
        full_coverage = next(row for row in rows if row["coverage"] == 1.0)
        self.assertAlmostEqual(full_coverage["selective_risk"], 1 / 3)

    def test_threshold_selection_respects_coverage_floor_then_minimizes_risk(self):
        rows = [
            {"threshold": 0.8, "coverage": 0.5, "selective_risk": 0.0},
            {"threshold": 0.5, "coverage": 0.8, "selective_risk": 0.1},
            {"threshold": 0.2, "coverage": 1.0, "selective_risk": 0.2},
        ]
        chosen = select_abstention_threshold(rows, min_coverage=0.75)
        self.assertEqual(chosen["threshold"], 0.5)

    def test_selective_performance_reports_accepted_rejected_and_accepted_metrics(self):
        result = selective_performance(
            np.array(["a", "b", "b"], dtype=object),
            np.array([[0.95, 0.05], [0.55, 0.45], [0.10, 0.90]]),
            ["a", "b"],
            threshold=0.8,
        )
        self.assertEqual(result["accepted_rows"], 2)
        self.assertEqual(result["rejected_rows"], 1)
        self.assertAlmostEqual(result["coverage"], 2 / 3)
        self.assertAlmostEqual(result["accepted_performance"]["accuracy"], 1.0)
        self.assertEqual(result["accepted_performance"]["per_class"]["a"]["support"], 1)

    def test_selective_performance_handles_zero_accepted_rows(self):
        result = selective_performance(
            np.array(["a"], dtype=object),
            np.array([[0.55, 0.45]]),
            ["a", "b"],
            threshold=0.8,
        )
        self.assertEqual(result["accepted_rows"], 0)
        self.assertEqual(result["rejected_rows"], 1)
        self.assertIsNone(result["accepted_performance"])

    def test_exact_duplicate_vectors_share_one_group(self):
        frame = pd.DataFrame({"x": [1, 1, 2], "category": ["a", "a", "b"]})
        groups, _ = make_exact_groups(frame)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_split_report_accepts_disjoint_groups_and_rejects_crossing_groups(self):
        labels = pd.Series(["a", "b", "a", "b", "a", "b"])
        groups = np.arange(6, dtype="uint64")
        split_report(
            labels, groups,
            np.array([0, 1]), np.array([2, 3]), np.array([4, 5]),
        )
        with self.assertRaisesRegex(RuntimeError, "cross fit/calibration"):
            split_report(
                labels, groups,
                np.array([0, 1]), np.array([0, 3]), np.array([4, 5]),
            )


if __name__ == "__main__":
    unittest.main()
