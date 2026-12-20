import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.triage.network_classifier import (
    MAX_CSV_UPLOAD_BYTES,
    build_training_reference_row,
    format_flow_context,
    predict_attack_categories,
    single_feature_reference_sensitivity,
    validate_upload_size,
    verify_flow_candidates,
)


class TestNetworkClassifier(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.feature_names_in_ = np.array(["dur", "proto"])
        self.model.named_steps = {
            "classifier": SimpleNamespace(
                classes_=np.array(["Normal", "Attack"])
            )
        }
        self.model.predict.return_value = np.array(["Attack"])
        self.model.predict_proba.return_value = np.array([[0.1, 0.9]])

    def test_labels_are_not_passed_as_model_features(self):
        rows = pd.DataFrame(
            {
                "id": [1],
                "dur": [2.5],
                "proto": ["tcp"],
                "attack_cat": ["Normal"],
                "label": [0],
            }
        )

        result = predict_attack_categories(self.model, rows)

        feature_frame = self.model.predict.call_args.args[0]
        self.assertEqual(list(feature_frame.columns), ["dur", "proto"])
        self.assertEqual(result.loc[0, "predicted_attack_category"], "Attack")
        self.assertAlmostEqual(result.loc[0, "model_score_uncalibrated"], 0.9)

    def test_missing_feature_is_rejected(self):
        rows = pd.DataFrame({"dur": [2.5]})

        with self.assertRaisesRegex(ValueError, "missing 1 required"):
            predict_attack_categories(self.model, rows)

    def test_context_preserves_feature_values_without_severity_claim(self):
        row = pd.Series({"dur": 2.5, "proto": "tcp", "attack_cat": "Normal"})

        context = format_flow_context(row, ["dur", "proto"], "Attack", 0.9)

        self.assertIn("dur: 2.5", context)
        self.assertIn("proto: tcp", context)
        self.assertNotIn("attack_cat: Normal", context)
        self.assertIn("not severity", context.lower())

    def test_upload_size_boundary_and_large_file_rejection(self):
        validate_upload_size(MAX_CSV_UPLOAD_BYTES)
        with self.assertRaisesRegex(ValueError, "offline batch workflow"):
            validate_upload_size(MAX_CSV_UPLOAD_BYTES + 1)

    def test_invalid_upload_size_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            validate_upload_size(-1)

    def test_flow_candidates_are_checked_against_local_corpus(self):
        candidates = [
            {"id": "T1059", "name": "Command and Scripting Interpreter"},
            {"id": "T9999", "name": "Not in corpus"},
            {"name": "Malformed candidate"},
        ]

        verified, rejected = verify_flow_candidates(
            candidates, lambda technique_id: technique_id == "T1059"
        )

        self.assertEqual([item["id"] for item in verified], ["T1059"])
        self.assertEqual(len(rejected), 2)

    def test_training_reference_uses_numeric_median_and_categorical_mode(self):
        training = pd.DataFrame(
            {
                "dur": [1.0, 3.0, 5.0],
                "proto": ["tcp", "udp", "tcp"],
            }
        )

        reference = build_training_reference_row(training, ["dur", "proto"])

        self.assertEqual(reference.loc[0, "dur"], 3.0)
        self.assertEqual(reference.loc[0, "proto"], "tcp")
        self.assertEqual(list(reference.columns), ["dur", "proto"])

    def test_training_reference_rejects_all_missing_predictor(self):
        training = pd.DataFrame({"dur": [np.nan, np.nan]})

        with self.assertRaisesRegex(ValueError, "no observed values"):
            build_training_reference_row(training, ["dur"])

    def test_one_feature_sensitivity_is_ranked_and_uses_original_top_class(self):
        class ProbabilityModel:
            feature_names_in_ = np.array(["dur", "proto"])
            classes_ = np.array(["Normal", "Attack"])

            def predict_proba(self, frame):
                attack = min(0.95, 0.1 + float(frame.iloc[0]["dur"]) * 0.1)
                return np.array([[1.0 - attack, attack]])

        row = pd.Series({"dur": 5.0, "proto": "udp"})
        reference = pd.DataFrame([{"dur": 1.0, "proto": "tcp"}])

        result = single_feature_reference_sensitivity(
            ProbabilityModel(), row, reference
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["feature"], "dur")
        self.assertEqual(result.iloc[0]["original_predicted_class"], "Attack")
        self.assertAlmostEqual(result.iloc[0]["probability_delta"], -0.4)

    def test_one_feature_sensitivity_rejects_multiple_rows(self):
        with self.assertRaisesRegex(ValueError, "exactly one flow row"):
            single_feature_reference_sensitivity(
                self.model,
                pd.DataFrame({"dur": [1.0, 2.0], "proto": ["tcp", "udp"]}),
                pd.DataFrame([{"dur": 0.0, "proto": "tcp"}]),
            )


if __name__ == "__main__":
    unittest.main()
