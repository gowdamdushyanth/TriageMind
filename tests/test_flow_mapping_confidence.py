"""Flow mapping confidence: threshold rule, estimator contract, and the severity fold criticality (no data files)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_flow_mapping_confidence_v1 import choose_tau, new_model, wilson  # noqa: E402
from src.model_file import file_sha256  # noqa: E402
from src.retrieval.mapping_confidence import SEMANTIC_FEATURE_NAMES, MappingConfidenceEstimator  # noqa: E402


class TestThresholdRule(unittest.TestCase):
    def test_lowest_threshold_reaching_the_target_precision(self):
        prob = np.asarray([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        relevant = np.asarray([1, 1, 0, 1, 0, 0])
        # accepting >= 0.6 gives 3/4 = 0.75; >= 0.5 gives 3/5 = 0.6 < 0.7
        self.assertEqual(choose_tau(prob, relevant, 0.7), 0.6)
        self.assertEqual(choose_tau(prob, np.zeros(6, int), 0.7), float("inf"))

    def test_wilson_interval_contains_the_estimate(self):
        low, high = wilson(7, 11)
        self.assertLess(low, 7 / 11)
        self.assertGreater(high, 7 / 11)
        self.assertIsNone(wilson(0, 0))


class TestSemanticEstimatorContract(unittest.TestCase):
    def _write(self, folder: Path, method: str, features: list[str]) -> None:
        import joblib

        x = np.asarray([[0.2, 0.0], [0.3, 0.01], [0.5, 0.05], [0.6, 0.08]])
        joblib.dump(new_model().fit(x, [0, 0, 1, 1]), folder / "calibrator.joblib")
        (folder / "metadata.json").write_text(json.dumps({"tau_map": 0.5, "retrieval_method": method, "feature_names": features, "status": "test",
                                                          "artifact_sha256": file_sha256(folder / "calibrator.joblib")}), encoding="utf-8")

    def test_semantic_estimator_loads_and_scores_two_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "semantic", SEMANTIC_FEATURE_NAMES)
            estimator = MappingConfidenceEstimator(Path(tmp))
            self.assertEqual(estimator.retrieval_method, "semantic")
            self.assertGreater(estimator.confidence([0.6, 0.08]), estimator.confidence([0.2, 0.0]))
            with self.assertRaises(ValueError):
                estimator.confidence([0.6, 0.08, 1.0, 1.0])

    def test_feature_contract_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "semantic", ["cos_top1", "cos_margin", "agree_top1", "bm25_top1_rel"])
            with self.assertRaises(ValueError):
                MappingConfidenceEstimator(Path(tmp))


class TestFoldCriticality(unittest.TestCase):
    def test_table_comes_from_training_labels_only(self):
        from evaluate_severity_objectives_cv_v1 import fold_criticality

        category = {"a": "DoS", "b": "DoS", "c": "Shellcode", "d": "Normal"}
        truth = {"a": "High", "b": "Medium", "c": "Low", "d": "Medium"}
        table = fold_criticality(["a", "b", "c", "d"], category, truth, ["Normal", "DoS", "Shellcode", "Worms"])
        self.assertAlmostEqual(table["DoS"], 0.75)
        self.assertEqual(table["Shellcode"], 0.0)
        self.assertEqual(table["Normal"], 0.0)
        self.assertAlmostEqual(table["Worms"], (1.0 + 0.5 + 0.0 + 0.5) / 4)


if __name__ == "__main__":
    unittest.main()
