import unittest

import pandas as pd

from scripts.analyze_unsw_grouped_conflict_subgroups_v1 import (
    derive_group_table,
    subgroup_metrics,
    validate_grouped_predictions,
)


class TestUNSWGroupedConflictSubgroups(unittest.TestCase):
    def setUp(self):
        self.oof = pd.DataFrame(
            {
                "training_row_index": list(range(5)),
                "fold": [1, 2, 2, 3, 3],
                "feature_group_fingerprint_hex": ["a", "b", "b", "c", "c"],
                "y_true": ["A", "A", "A", "A", "B"],
                "rf_y_pred": ["A", "A", "A", "A", "A"],
                "dt_y_pred": ["A", "A", "A", "A", "B"],
            }
        )

    def test_assigns_singleton_repeated_consistent_and_conflicting_groups(self):
        groups = derive_group_table(self.oof, "feature_group_fingerprint_hex")
        found = dict(zip(groups.feature_group_fingerprint_hex, groups.subgroup))
        self.assertEqual(found["a"], "singleton_vector")
        self.assertEqual(found["b"], "repeated_label_consistent_vector")
        self.assertEqual(found["c"], "repeated_label_conflicting_vector")

    def test_rejects_feature_groups_crossing_outer_folds(self):
        bad = self.oof.copy()
        bad.loc[2, "fold"] = 4
        with self.assertRaisesRegex(ValueError, "crosses saved outer folds"):
            derive_group_table(bad, "feature_group_fingerprint_hex")

    def test_reports_fixed_class_metrics_and_conflict_ceiling(self):
        groups = derive_group_table(self.oof, "feature_group_fingerprint_hex")
        summary, per_class = subgroup_metrics(
            self.oof,
            groups,
            ["A", "B"],
            {"random_forest": "rf_y_pred", "decision_tree": "dt_y_pred"},
        )
        conflict = summary[
            (summary.subgroup == "repeated_label_conflicting_vector")
            & (summary.model == "random_forest")
        ].iloc[0]
        self.assertEqual(conflict.rows, 2)
        self.assertEqual(conflict.empirical_vector_majority_consistency, 0.5)
        self.assertEqual(conflict.accuracy, 0.5)
        self.assertEqual(len(per_class), 3 * 2 * 2)

    def test_metrics_are_computed_for_each_model_and_subgroup(self):
        groups = derive_group_table(self.oof, "feature_group_fingerprint_hex")
        summary, _ = subgroup_metrics(
            self.oof,
            groups,
            ["A", "B"],
            {"decision_tree": "dt_y_pred"},
        )
        self.assertEqual(len(summary), 3)

    def test_rejects_non_deterministic_prediction_for_same_vector(self):
        bad = self.oof.copy()
        bad.loc[2, "rf_y_pred"] = "B"
        with self.assertRaisesRegex(ValueError, "different OOF predictions"):
            validate_grouped_predictions(
                bad,
                "feature_group_fingerprint_hex",
                {"random_forest": "rf_y_pred"},
            )


if __name__ == "__main__":
    unittest.main()
