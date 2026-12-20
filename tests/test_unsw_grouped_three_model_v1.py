import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.evaluate_unsw_grouped_three_model_v1 import (
    DiskGateError,
    ResourceGateError,
    enforce_disk_gate,
    enforce_resource_gate,
    fit_with_inner_group_search,
    make_pipeline,
    metrics_for,
    validate_inputs,
)


class TestUNSWGroupedThreeModelHelpers(unittest.TestCase):
    def setUp(self):
        self.categorical = ["proto", "service", "state"]
        self.numeric = ["dur", "spkts", "sbytes"]
        self.features = self.categorical + self.numeric
        self.frame = pd.DataFrame(
            {
                "proto": ["tcp", "udp", "tcp", "icmp", "udp", "tcp"],
                "service": ["http", "dns", "http", "-", "dns", "http"],
                "state": ["FIN", "CON", "FIN", "INT", "CON", "FIN"],
                "dur": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "spkts": [1, 2, 3, 4, 5, 6],
                "sbytes": [10, 20, 30, 40, 50, 60],
                "id": list(range(6)),
                "label": [0, 1, 0, 1, 0, 1],
                "attack_cat": ["Normal", "DoS", "Normal", "DoS", "Normal", "DoS"],
            }
        )
        fingerprints = pd.util.hash_pandas_object(self.frame[self.features], index=False)
        self.oof = pd.DataFrame(
            {
                "training_row_index": np.arange(6),
                "fold": [1, 1, 2, 2, 3, 3],
                "y_true": self.frame["attack_cat"],
                "feature_group_fingerprint_hex": [f"{int(value):016x}" for value in fingerprints],
            }
        )
        self.config = {
            "target_column": "attack_cat",
            "excluded_columns": ["id", "label", "attack_cat"],
            "expected_predictor_count": len(self.features),
            "expected_predictor_columns": self.features,
            "expected_training_rows": 6,
            "categorical_columns": self.categorical,
            "folds": [1, 2, 3],
        }

    def test_same_exact_vectors_must_not_cross_groups(self):
        self.frame.loc[2, self.features] = self.frame.loc[0, self.features]
        duplicate_hash = int(pd.util.hash_pandas_object(self.frame[self.features], index=False).iloc[0])
        self.oof.loc[2, "feature_group_fingerprint_hex"] = f"{duplicate_hash:016x}"
        with self.assertRaisesRegex(ValueError, "cross saved folds"):
            validate_inputs(self.frame, self.oof, self.config)

    def test_unseen_categories_are_supported_and_hgb_is_dense_compatible(self):
        model = make_pipeline(
            "hist_gradient_boosting",
            {"learning_rate": 0.1, "max_iter": 5, "max_leaf_nodes": 7,
             "max_depth": None, "min_samples_leaf": 2, "l2_regularization": 0.0},
            "balanced", 42, self.categorical, self.numeric,
        )
        model.fit(self.frame[self.features], self.frame["attack_cat"])
        prediction = model.predict(pd.DataFrame({
            "proto": ["new_proto"], "service": ["new_service"], "state": ["new_state"],
            "dur": [0.2], "spkts": [2], "sbytes": [20],
        }))
        self.assertEqual(len(prediction), 1)
        self.assertIsInstance(model.named_steps["classifier"], HistGradientBoostingClassifier)

    def test_all_models_accept_same_balanced_weight_condition(self):
        model_configs = {
            "random_forest": {"n_estimators": 5, "min_samples_leaf": 1,
                              "max_features": "sqrt", "n_jobs": 1},
            "decision_tree": {"criterion": "gini", "splitter": "best", "max_depth": None,
                              "min_samples_leaf": 1, "min_samples_split": 2},
            "hist_gradient_boosting": {"learning_rate": 0.1, "max_iter": 5,
                                       "max_leaf_nodes": 7, "max_depth": None,
                                       "min_samples_leaf": 2, "l2_regularization": 0.0},
        }
        for name, config in model_configs.items():
            with self.subTest(model=name):
                pipeline = make_pipeline(name, config, "balanced", 42,
                                         self.categorical, self.numeric)
                pipeline.fit(self.frame[self.features], self.frame["attack_cat"])
                self.assertTrue(set(pipeline.predict(self.frame[self.features])).issubset({"Normal", "DoS"}))

    def test_resource_gate_refuses_before_loading_when_under_threshold(self):
        config = {"minimum_available_ram_gib": 6.0}
        with self.assertRaises(ResourceGateError):
            enforce_resource_gate(config, int(5.99 * 1024**3))

    def test_disk_gate_refuses_when_reserve_is_not_met(self):
        with self.assertRaises(DiskGateError):
            enforce_disk_gate({"minimum_free_disk_gib": 2.0}, int(1.99 * 1024**3))

    def test_metrics_include_all_requested_macro_and_class_fields(self):
        result = metrics_for(["A", "B", "A"], ["A", "B", "B"], ["A", "B"])
        self.assertIn("accuracy", result)
        self.assertIn("balanced_accuracy", result)
        self.assertIn("f1_macro", result)
        self.assertEqual([row["class"] for row in result["per_class"]], ["A", "B"])

    def test_model_specific_tuning_uses_grouped_inner_folds(self):
        rows = 60
        x = pd.DataFrame({
            "proto": ["tcp", "udp"] * (rows // 2),
            "service": ["http", "dns"] * (rows // 2),
            "state": ["FIN", "CON"] * (rows // 2),
            "dur": np.linspace(0.0, 1.0, rows),
            "spkts": np.arange(rows),
            "sbytes": np.arange(rows) * 2,
        })
        y = np.array(["A", "B"] * (rows // 2))
        groups = np.repeat(np.arange(6), 10)
        base = make_pipeline(
            "decision_tree",
            {"criterion": "gini", "splitter": "best", "max_depth": None,
             "min_samples_leaf": 1, "min_samples_split": 2},
            None, 42, self.categorical, self.numeric,
        )
        model, info = fit_with_inner_group_search(
            base,
            {"param_grid": {"classifier__min_samples_leaf": [1, 2],
                            "classifier__class_weight": [None, "balanced"]}},
            x, y, groups, ["A", "B"], 42,
            {"inner_splits": 3, "scoring": "macro_f1_fixed_all_classes"},
        )
        self.assertEqual(info["inner_fold_count"], 3)
        self.assertEqual(info["selection_metric"], "macro_f1_fixed_all_classes")
        self.assertIn("classifier__class_weight", info["best_params"])
        self.assertEqual(len(model.predict(x)), rows)


if __name__ == "__main__":
    unittest.main()
