import json
import unittest

from src.severity.evaluation import evaluate_review_pair
from src.severity.rubric import IMPACT_DIMENSIONS


def row(case_id, severity, sufficiency="SUFFICIENT", evidence="same-packet"):
    result = {
        "case_id": case_id,
        "source_dataset": "synthetic-test-fixture",
        "source_record_id": case_id,
        "source_reference": f"fixture#{case_id}",
        "evidence_packet_reference": evidence,
        "evidence_items_json": json.dumps([
            {"evidence_id": "E1"},
            {"evidence_id": "E2"},
        ]),
        "evidence_sufficiency": sufficiency,
        "severity": severity,
        "rationale": "Synthetic test rationale supported by E1.",
        "confidence_level": "MODERATE",
        "likelihood_rating_0_4": "2" if sufficiency == "SUFFICIENT" else "",
        "impact_rating_0_4": "2" if sufficiency == "SUFFICIENT" else "",
        "likelihood_evidence_ids": "E1" if sufficiency == "SUFFICIENT" else "",
        "impact_evidence_ids": "E2" if sufficiency == "SUFFICIENT" else "",
        "missing_information": "",
    }
    if sufficiency == "INSUFFICIENT":
        result["missing_information"] = "The synthetic packet lacks enough impact evidence."
    for dimension in IMPACT_DIMENSIONS:
        result[f"{dimension}_status"] = "UNKNOWN"
        result[f"{dimension}_level"] = ""
        result[f"{dimension}_evidence_ids"] = ""
        result[f"{dimension}_notes"] = ""
    if sufficiency == "SUFFICIENT":
        result["technical_impact_status"] = "SUPPORTED"
        result["technical_impact_level"] = "LOW"
        result["technical_impact_evidence_ids"] = "E1"
    return result


class SeverityEvaluationTests(unittest.TestCase):
    def test_pairs_by_id_despite_independent_order_and_excludes_insufficient(self):
        r1 = [row("A", "LOW"), row("B", "HIGH"), row("C", "", "INSUFFICIENT")]
        r2 = [row("C", "", "INSUFFICIENT"), row("B", "MEDIUM"), row("A", "LOW")]
        metrics, queue, scores = evaluate_review_pair(r1, r2)
        self.assertEqual(metrics["complete_paired_severity_ratings"], 2)
        self.assertEqual(
            metrics["severity_agreement_on_jointly_sufficient_pairs"]["raw_agreement"],
            0.5,
        )
        self.assertEqual(len(queue), 3)
        self.assertEqual(len(scores), 6)
        self.assertEqual(queue[0]["preliminary_status"], "AGREEMENT_REVIEW")
        self.assertTrue(all(not item["adjudicator_final_severity"] for item in queue))

    def test_different_evidence_context_fails_closed(self):
        r1 = [row("A", "LOW", evidence="packet-a")]
        r2 = [row("A", "LOW", evidence="packet-b")]
        with self.assertRaises(ValueError):
            evaluate_review_pair(r1, r2)

    def test_mismatched_case_sets_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_review_pair([row("A", "LOW")], [row("B", "LOW")])

    def test_insufficient_case_cannot_have_a_severity_label(self):
        with self.assertRaises(ValueError):
            evaluate_review_pair(
                [row("A", "LOW", "INSUFFICIENT")],
                [row("A", "", "INSUFFICIENT")],
            )

    def test_unknown_evidence_reference_fails_closed(self):
        invalid = row("A", "LOW")
        invalid["likelihood_evidence_ids"] = "not-in-packet"
        with self.assertRaisesRegex(ValueError, "unknown evidence IDs"):
            evaluate_review_pair([invalid], [row("A", "LOW")])

    def test_sufficient_rating_without_numeric_risk_inputs_is_incomplete(self):
        missing_risk = row("A", "LOW")
        missing_risk["likelihood_rating_0_4"] = ""
        missing_risk["likelihood_evidence_ids"] = ""
        metrics, queue, scores = evaluate_review_pair([missing_risk], [row("A", "LOW")])
        self.assertEqual(metrics["complete_paired_severity_ratings"], 0)
        self.assertEqual(queue[0]["preliminary_status"], "INCOMPLETE_REVIEW")
        scores_by_reviewer = {item["reviewer"]: item["risk_index_0_100"] for item in scores}
        self.assertEqual(scores_by_reviewer["reviewer_1"], "")
        self.assertNotEqual(scores_by_reviewer["reviewer_2"], "")

    def test_insufficient_review_cannot_contain_risk_ratings(self):
        invalid = row("A", "", "INSUFFICIENT")
        invalid["likelihood_rating_0_4"] = "1"
        invalid["likelihood_evidence_ids"] = "E1"
        with self.assertRaisesRegex(ValueError, "numeric risk ratings blank"):
            evaluate_review_pair([invalid], [row("A", "", "INSUFFICIENT")])

    def test_severity_requires_explicit_sufficiency_decision(self):
        invalid = row("A", "LOW")
        invalid["evidence_sufficiency"] = ""
        with self.assertRaisesRegex(ValueError, "before marking evidence sufficiency"):
            evaluate_review_pair([invalid], [row("A", "LOW")])

    def test_metrics_include_source_stratified_counts(self):
        vcdb_1 = row("V1", "LOW")
        vcdb_2 = row("V1", "LOW")
        witfoo_1 = row("W1", "HIGH")
        witfoo_2 = row("W1", "MEDIUM")
        for value in (vcdb_1, vcdb_2):
            value["source_dataset"] = "VCDB"
        for value in (witfoo_1, witfoo_2):
            value["source_dataset"] = "WitFoo Precinct6"
        metrics, _, _ = evaluate_review_pair([vcdb_1, witfoo_1], [witfoo_2, vcdb_2])
        self.assertEqual(metrics["source_stratified"]["VCDB"]["case_count"], 1)
        self.assertEqual(metrics["source_stratified"]["WitFoo Precinct6"]["case_count"], 1)
        self.assertEqual(metrics["source_stratified"]["VCDB"]["complete_paired_severity_ratings"], 1)

    def test_spreadsheet_safe_evidence_id_list_is_accepted(self):
        reviewer_1 = row("A", "LOW")
        reviewer_2 = row("A", "LOW")
        for value in (reviewer_1, reviewer_2):
            value["evidence_items_json"] = ""
            value["available_evidence_ids"] = "E1;E2"
            value["evidence_items_file_reference"] = "evidence_items.csv#case_id=A"
        metrics, _, _ = evaluate_review_pair([reviewer_1], [reviewer_2])
        self.assertEqual(metrics["complete_paired_severity_ratings"], 1)

    def test_evidence_id_list_must_match_normalized_evidence_table(self):
        reviewer_1 = row("A", "LOW")
        reviewer_2 = row("A", "LOW")
        for value in (reviewer_1, reviewer_2):
            value["evidence_items_json"] = ""
            value["available_evidence_ids"] = "E1;E2"
        with self.assertRaisesRegex(ValueError, "do not match the evidence-items file"):
            evaluate_review_pair([reviewer_1], [reviewer_2], evidence_ids_by_case={"A": {"E1"}})

    def test_abnormality_factor_citations_are_validated_when_present(self):
        reviewer_1 = row("A", "LOW")
        reviewer_2 = row("A", "LOW")
        for value in (reviewer_1, reviewer_2):
            value["abnormality_status"] = "SUPPORTED"
            value["abnormality_level"] = "LOW"
            value["abnormality_evidence_ids"] = "missing-id"
            value["abnormality_notes"] = "Synthetic abnormality fixture."
        with self.assertRaisesRegex(ValueError, "unknown evidence IDs"):
            evaluate_review_pair([reviewer_1], [reviewer_2])


if __name__ == "__main__":
    unittest.main()

