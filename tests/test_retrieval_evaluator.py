import csv
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_mitre_retrieval import load_queries, ranking_metrics


class TestSyntheticRetrievalEvaluator(unittest.TestCase):
    """Synthetic fixtures validate evaluator behavior, not retrieval quality."""

    FIXTURE_TEMPLATE = Path(__file__).resolve().parent / "fixtures/retrieval_evaluation_template.csv"

    def _write_queries(self, rows):
        temp_dir = tempfile.TemporaryDirectory()
        path = Path(temp_dir.name) / "synthetic_queries.csv"
        columns = [
            "scenario_id", "category", "query_or_behavior", "scenario_family_id",
            "adjudicated_acceptable_ids", "split", "annotation_status",
            "insufficient_context",
        ]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return temp_dir, path

    def test_metrics_use_exact_ids_and_fixed_k_denominators(self):
        techniques = [{"id": "T1110"}, {"id": "T1110.001"}, {"id": "T1059"}]
        ranking = [(1, 0.9), (2, 0.7), (0, 0.5)]
        metrics = ranking_metrics(ranking, {"T1110"}, techniques)
        self.assertEqual(metrics["mrr"], 1 / 3)
        self.assertEqual(metrics["hit_at_1"], 0.0)
        self.assertEqual(metrics["recall_at_3"], 1.0)
        self.assertEqual(metrics["precision_at_3"], 1 / 3)

    def test_parent_does_not_implicitly_match_subtechnique(self):
        techniques = [{"id": "T1110.001"}, {"id": "T1110"}]
        exact_parent_only = ranking_metrics([(0, 0.9), (1, 0.8)], {"T1110"}, techniques)
        adjudicated_parent_and_child = ranking_metrics(
            [(0, 0.9), (1, 0.8)], {"T1110", "T1110.001"}, techniques
        )
        self.assertEqual(exact_parent_only["mrr"], 0.5)
        self.assertEqual(adjudicated_parent_and_child["mrr"], 1.0)

    def test_synthetic_development_and_test_families_are_accepted(self):
        temp_dir, path = self._write_queries([
            {"scenario_id": "SYN-DEV", "category": "test", "query_or_behavior": "synthetic dev",
             "scenario_family_id": "FAM-DEV", "adjudicated_acceptable_ids": "T1110",
             "split": "development", "annotation_status": "reviewed", "insufficient_context": "false"},
            {"scenario_id": "SYN-TEST", "category": "test", "query_or_behavior": "synthetic test",
             "scenario_family_id": "FAM-TEST", "adjudicated_acceptable_ids": "T1059;T1110.001",
             "split": "test", "annotation_status": "adjudicated", "insufficient_context": "false"},
        ])
        with temp_dir:
            rows, audit = load_queries(path, {"T1110", "T1110.001", "T1059"}, False, True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(audit["evaluation_mode"], "adjudicated_development_test")
        self.assertEqual(rows[1]["relevant_ids"], ["T1059", "T1110.001"])

    def test_family_crossing_the_split_is_rejected(self):
        base = {"category": "test", "adjudicated_acceptable_ids": "T1110",
                "annotation_status": "adjudicated", "insufficient_context": "false"}
        temp_dir, path = self._write_queries([
            {**base, "scenario_id": "DEV", "query_or_behavior": "dev", "scenario_family_id": "FAM",
             "split": "development"},
            {**base, "scenario_id": "TEST", "query_or_behavior": "test", "scenario_family_id": "FAM",
             "split": "test"},
        ])
        with temp_dir, self.assertRaisesRegex(ValueError, "cross development/test"):
            load_queries(path, {"T1110"}, False, True)

    def test_non_adjudicated_test_ids_are_rejected(self):
        temp_dir, path = self._write_queries([
            {"scenario_id": "DEV", "category": "test", "query_or_behavior": "dev",
             "scenario_family_id": "F1", "adjudicated_acceptable_ids": "T1110",
             "split": "development", "annotation_status": "reviewed", "insufficient_context": "false"},
            {"scenario_id": "TEST", "category": "test", "query_or_behavior": "test",
             "scenario_family_id": "F2", "adjudicated_acceptable_ids": "T1110",
             "split": "test", "annotation_status": "reviewed", "insufficient_context": "false"},
        ])
        with temp_dir, self.assertRaisesRegex(ValueError, "adjudicated"):
            load_queries(path, {"T1110"}, False, True)

    def test_duplicate_scenario_ids_are_rejected(self):
        base = {"category": "test", "query_or_behavior": "synthetic", "scenario_family_id": "F1",
                "adjudicated_acceptable_ids": "T1110", "split": "development",
                "annotation_status": "reviewed", "insufficient_context": "false"}
        temp_dir, path = self._write_queries([
            {**base, "scenario_id": "DUP"}, {**base, "scenario_id": "DUP"},
        ])
        with temp_dir, self.assertRaisesRegex(ValueError, "must be unique"):
            load_queries(path, {"T1110"}, False, True)

    def test_blank_64_slot_template_has_no_research_queries(self):
        with self.assertRaisesRegex(ValueError, "No query rows"):
            load_queries(self.FIXTURE_TEMPLATE, {"T1110"}, False, True)


if __name__ == "__main__":
    unittest.main()
