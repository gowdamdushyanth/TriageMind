import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_ablation_study import load_and_validate_matrix, readiness_status


ROOT = Path(__file__).resolve().parents[1]


class TestAblationRunnerPlan(unittest.TestCase):
    def test_all_five_arms_load_with_shared_flow_contract(self):
        matrix = load_and_validate_matrix(ROOT / "configs/ablation_matrix.json")
        self.assertEqual({arm["id"] for arm in matrix["arms"]}, {"A1", "A2", "A3", "A4", "A5"})
        self.assertEqual(matrix["shared_evaluation_contracts"]["network_flow"]["target"], "attack_cat")

    def test_plan_marks_unlabelled_and_api_arms_blocked(self):
        matrix = load_and_validate_matrix(ROOT / "configs/ablation_matrix.json")
        statuses = readiness_status(matrix, Path(__file__).resolve().parent / "fixtures/retrieval_evaluation_template.csv")
        self.assertEqual(statuses["A2"]["status"], "EXECUTABLE")
        self.assertEqual(statuses["A3"]["status"], "BLOCKED")
        self.assertEqual(statuses["A3"]["eligible_adjudicated_queries"], 0)
        self.assertEqual(statuses["A4"]["status"], "BLOCKED")
        self.assertEqual(statuses["A5"]["status"], "BLOCKED")

    def test_a1_and_a2_must_use_identical_classifier(self):
        source = ROOT / "configs/ablation_matrix.json"
        matrix = json.loads(source.read_text(encoding="utf-8"))
        next(arm for arm in matrix["arms"] if arm["id"] == "A2")["structured_flow_path"]["classifier"] = "different-model"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad_matrix.json"
            path.write_text(json.dumps(matrix), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identical classifier"):
                load_and_validate_matrix(path)


if __name__ == "__main__":
    unittest.main()
