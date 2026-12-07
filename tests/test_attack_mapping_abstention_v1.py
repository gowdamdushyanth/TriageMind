import unittest

from scripts.evaluate_attack_mapping_abstention_v1 import evaluate, validate_rows


def row(case, family, split, confidence, sufficient, supported, *, condition="BLIND-A"):
    suff = "YES" if sufficient else "NO"
    support = "YES" if supported else "NO"
    return {
        "case_id": case,
        "source_family_id": family,
        "split": split,
        "condition_id": condition,
        "generation_status": "OK",
        "model_mapping_id": "T1059.001",
        "model_confidence": str(confidence),
        "model_abstained": "NO",
        "reviewer1_sufficient_evidence": suff,
        "reviewer1_mapping_supported": support,
        "reviewer1_rationale": "fixture rationale one",
        "reviewer2_sufficient_evidence": suff,
        "reviewer2_mapping_supported": support,
        "reviewer2_rationale": "fixture rationale two",
        "adjudicated_sufficient_evidence": suff,
        "adjudicated_mapping_supported": support,
        "adjudication_rationale": "fixture adjudication rationale",
    }


class AttackMappingAbstentionTests(unittest.TestCase):
    def test_development_threshold_is_selected_without_using_evaluation(self):
        rows = [
            row("D1", "FD1", "development", 0.90, True, True),
            row("D2", "FD2", "development", 0.20, False, False),
            row("E1", "FE1", "evaluation", 0.95, False, False),
            row("E2", "FE2", "evaluation", 0.50, True, True),
        ]
        result = evaluate(rows, min_coverage=0.5, reference_threshold=0.7)
        threshold = result["results"]["BLIND-A"]["selected_development_threshold"]["threshold"]
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.9)
        test = result["results"]["BLIND-A"]["partitions"]["development_selected"]["partitions"]["evaluation"]
        self.assertEqual(test["completed"], 2)

    def test_rejects_family_crossing_splits(self):
        rows = [
            row("D1", "F-SAME", "development", 0.9, True, True),
            row("E1", "F-SAME", "evaluation", 0.9, True, True),
        ]
        with self.assertRaisesRegex(ValueError, "Source families cross"):
            validate_rows(rows)

    def test_rejects_unadjudicated_blank_template(self):
        with self.assertRaisesRegex(ValueError, "No annotation rows"):
            evaluate([], min_coverage=0.8, reference_threshold=0.7)

    def test_mapping_on_insufficient_case_counts_as_accepted_error(self):
        rows = [
            row("D1", "FD1", "development", 0.9, True, True),
            row("D2", "FD2", "development", 0.8, True, True),
            row("E1", "FE1", "evaluation", 0.95, False, False),
            row("E2", "FE2", "evaluation", 0.95, True, True),
        ]
        result = evaluate(rows, min_coverage=0.8, reference_threshold=0.7)
        item = result["results"]["BLIND-A"]["partitions"]["fixed_0_70"]["partitions"]["evaluation"]
        self.assertEqual(item["accepted_by_screen"], 2)
        self.assertAlmostEqual(item["accepted_mapping_error"], 0.5)
        self.assertEqual(item["appropriate_hold_rate_for_insufficient_cases"], 0.0)


if __name__ == "__main__":
    unittest.main()
