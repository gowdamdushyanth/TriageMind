import csv
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_grounding import evaluate


TEMPLATE = Path(__file__).resolve().parents[1] / "data/grounding/generation_claim_annotation_template.csv"


def synthetic_row(item_id, item_type, *, supported, unsupported_info="", insufficient=False,
                 citation=True, mapping_correct="", identifier_valid=""):
    """A unit-test fixture only; these labels are not human evaluations."""
    with TEMPLATE.open(newline="", encoding="utf-8-sig") as stream:
        fields = next(csv.reader(stream))
    row = {field: "" for field in fields}
    row.update({
        "run_id": "SYNTHETIC_TEST_ONLY",
        "variant": "synthetic_fixture",
        "model_id": "test-model",
        "model_version": "0",
        "prompt_sha256": "a" * 64,
        "retrieval_method": "synthetic",
        "attack_corpus_version": "synthetic-test-corpus",
        "input_record_id": "SYNTHETIC-INCIDENT-1",
        "input_evidence_reference": "synthetic-fixture://evidence-1",
        "retrieved_passage_ids": "SYNTHETIC-PASSAGE-1",
        "retrieved_passage_references": "synthetic-fixture://passage-1",
        "item_id": item_id,
        "item_type": item_type,
        "item_text": f"Synthetic {item_type} text for {item_id}",
        "source_claim_reference": f"synthetic-source-{item_id}",
        "annotation_status": "adjudicated",
        "evaluator_1_supported": "insufficient_evidence" if insufficient else str(supported).lower(),
        "evaluator_1_support_rationale": "Synthetic fixture rationale for reviewer 1.",
        "evaluator_2_supported": "insufficient_evidence" if insufficient else str(supported).lower(),
        "evaluator_2_support_rationale": "Synthetic fixture rationale for reviewer 2.",
        "adjudicated_supported": "" if insufficient else str(supported).lower(),
        "evaluator_1_insufficient_evidence": str(insufficient).lower(),
        "evaluator_2_insufficient_evidence": str(insufficient).lower(),
        "insufficient_evidence": str(insufficient).lower(),
        "adjudicated_uncertainty_appropriate": "true",
        "adjudication_rationale": "Synthetic fixture adjudication rationale.",
        "adjudicated_unsupported_information": "" if insufficient or item_type == "technique_id" else str(unsupported_info).lower(),
        "evaluator_1_unsupported_information": "" if insufficient or item_type == "technique_id" else str(unsupported_info).lower(),
        "evaluator_2_unsupported_information": "" if insufficient or item_type == "technique_id" else str(unsupported_info).lower(),
    })
    if citation:
        row.update({
            "model_citation_text": "Synthetic citation to SYNTHETIC-PASSAGE-1",
            "evaluator_1_citation_correct": str(supported).lower(),
            "evaluator_1_citation_rationale": "Synthetic citation rationale for reviewer 1.",
            "evaluator_2_citation_correct": str(supported).lower(),
            "evaluator_2_citation_rationale": "Synthetic citation rationale for reviewer 2.",
            "adjudicated_citation_correct": str(supported).lower(),
        })
    if item_type == "technique_id":
        row.update({
            "identifier_valid": identifier_valid or "true",
            "evaluator_1_mapping_correct": str(mapping_correct).lower(),
            "evaluator_1_mapping_rationale": "Synthetic mapping rationale for reviewer 1.",
            "evaluator_2_mapping_correct": str(mapping_correct).lower(),
            "evaluator_2_mapping_rationale": "Synthetic mapping rationale for reviewer 2.",
            "adjudicated_mapping_correct": str(mapping_correct).lower(),
        })
    return row


class TestGroundingEvaluation(unittest.TestCase):
    def _evaluate_rows(self, rows):
        temp_dir = tempfile.TemporaryDirectory()
        path = Path(temp_dir.name) / "synthetic_annotations.csv"
        with TEMPLATE.open(newline="", encoding="utf-8-sig") as stream:
            fields = next(csv.reader(stream))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return temp_dir, path

    def test_synthetic_supported_unsupported_partial_and_insufficient_examples(self):
        rows = [
            synthetic_row("claim-supported", "claim", supported=True, unsupported_info=False),
            synthetic_row("claim-unsupported", "claim", supported=False, unsupported_info=True),
            synthetic_row("claim-partial", "claim", supported=False, unsupported_info=True),
            synthetic_row("action-unsupported", "action", supported=False, unsupported_info=True, citation=False),
            synthetic_row("mapping-unsupported", "technique_id", supported=False,
                          mapping_correct=False, identifier_valid=True),
            synthetic_row("claim-insufficient", "claim", supported=False, insufficient=True, citation=False),
        ]
        temp_dir, path = self._evaluate_rows(rows)
        with temp_dir:
            result = evaluate(path)
        self.assertEqual(result["grounded_claim_rate"], 1 / 3)
        self.assertAlmostEqual(result["unsupported_claim_rate"], 2 / 3)
        self.assertEqual(result["unsupported_action_rate"], 1.0)
        self.assertEqual(result["attack_technique_mapping_accuracy"], 0.0)
        self.assertEqual(result["citation_correctness_rate"], 0.25)
        self.assertEqual(result["counts"]["items_with_citations"], 4)
        self.assertEqual(result["counts"]["items_without_citations"], 2)
        self.assertEqual(result["unsupported_information_rate"], 0.75)
        self.assertEqual(result["uncertainty_handling_rate"], 1.0)
        self.assertAlmostEqual(result["insufficient_evidence_rate"], 1 / 6)

    def test_blank_annotation_template_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one annotation row"):
            evaluate(TEMPLATE)

    def test_unadjudicated_rows_are_rejected_for_final_metrics(self):
        row = synthetic_row("claim-1", "claim", supported=True, unsupported_info=False)
        row["annotation_status"] = "reviewed"
        temp_dir, path = self._evaluate_rows([row])
        with temp_dir, self.assertRaisesRegex(ValueError, "every included row to be adjudicated"):
            evaluate(path)

    def test_incomplete_citation_annotations_are_rejected(self):
        row = synthetic_row("claim-1", "claim", supported=True, unsupported_info=False)
        row["adjudicated_citation_correct"] = ""
        temp_dir, path = self._evaluate_rows([row])
        with temp_dir, self.assertRaisesRegex(ValueError, "incomplete adjudicated_citation_correct"):
            evaluate(path)

    def test_insufficient_evidence_cannot_receive_guessed_support_label(self):
        row = synthetic_row("claim-1", "claim", supported=False, insufficient=True, citation=False)
        row["adjudicated_supported"] = "false"
        temp_dir, path = self._evaluate_rows([row])
        with temp_dir, self.assertRaisesRegex(ValueError, "guessed supported/unsupported label"):
            evaluate(path)


if __name__ == "__main__":
    unittest.main()
