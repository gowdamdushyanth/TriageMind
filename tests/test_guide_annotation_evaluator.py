import unittest

import pandas as pd

from scripts.evaluate_guide_severity_annotations import raw_agreement


class TestGuideAnnotationEvaluator(unittest.TestCase):
    def test_raw_agreement_reports_matches_denominator_and_proportion(self):
        mask = pd.Series([True, True, False, True])
        first = pd.Series(["LOW", "MEDIUM", "HIGH", "CRITICAL"])
        second = pd.Series(["LOW", "HIGH", "LOW", "CRITICAL"])

        self.assertEqual(
            raw_agreement(mask, first, second),
            {"matching_pairs": 2, "total_pairs": 3, "proportion": 2 / 3},
        )

    def test_raw_agreement_returns_null_for_empty_subset(self):
        mask = pd.Series([False, False])
        labels = pd.Series(["LOW", "HIGH"])

        self.assertEqual(
            raw_agreement(mask, labels, labels),
            {"matching_pairs": 0, "total_pairs": 0, "proportion": None},
        )


if __name__ == "__main__":
    unittest.main()
