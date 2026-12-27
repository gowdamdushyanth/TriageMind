import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.ai import gemini_client
from src.ai.gemini_client import GeminiTriageClient


class FakeRetriever:
    corpus_version = "19.2-test"
    technique_ids = {"T1059.001": {"id": "T1059.001"}}

    def retrieve(self, **_kwargs):
        return [{
            "id": "T1059.001", "name": "PowerShell",
            "description": "Synthetic local ATT&CK description.",
            "tactics": ["execution"], "score": 0.82,
            "corpus_version": self.corpus_version,
        }]


def mock_response():
    return {
        "severity": "High",
        "confidence_score": 0.91,
        "summary_claims": [{"text": "A PowerShell process was logged.", "evidence_refs": ["LOG-L000001"]}],
        "observed_facts": [{"text": "process=powershell.exe", "evidence_refs": ["LOG-L000001"]}],
        "hypotheses": [{"text": "This may warrant review.", "uncertainty": "The line does not establish intent.", "evidence_refs": ["LOG-L000001"]}],
        "mitre_mappings": [{
            "candidate_ref": "ATTACK-CAND-001", "technique_id": "T1059.001",
            "technique_name": "PowerShell", "evidence_refs": ["LOG-L000001"], "confidence": 0.91,
        }],
        "recommended_actions": [{"text": "Review the process tree.", "evidence_refs": ["LOG-L000001"]}],
        "limitations": ["Synthetic mocked output."],
    }


class GeminiClientGroundedV2IntegrationTests(unittest.TestCase):
    def client(self):
        client = GeminiTriageClient.__new__(GeminiTriageClient)
        client.client = SimpleNamespace(models=object())
        client.model = "offline-test-model"
        client.mitre_retriever = FakeRetriever()
        return client

    def test_mocked_generation_produces_cited_review_required_report(self):
        response_text = json.dumps(mock_response())
        with patch.object(
            gemini_client,
            "generate_with_bounded_retry",
            return_value=SimpleNamespace(text=response_text),
        ) as generate:
            report = self.client().analyze_logs(
                title="Synthetic test", category="Execution",
                log_source="synthetic fixture",
                logs="2026-01-01T00:00:00Z process=powershell.exe",
                retrieval_method="keyword",
            )
        self.assertEqual(generate.call_count, 1)
        self.assertFalse(report.is_demo_mode)
        self.assertIn("Source: LOG-L000001 (line 1)", report.summary)
        self.assertEqual(report.mitre_mappings[0]["candidate_ref"], "ATTACK-CAND-001")
        self.assertIn("GROUNDING STATUS: REVIEW REQUIRED", " ".join(report.limitations))
        self.assertIn("semantic_entailment_not_verified", " ".join(report.limitations))

    def test_bad_citation_response_is_rejected_before_report_creation(self):
        value = mock_response()
        value["summary_claims"][0]["evidence_refs"] = ["LOG-L999999"]
        with patch.object(
            gemini_client,
            "generate_with_bounded_retry",
            return_value=SimpleNamespace(text=json.dumps(value)),
        ):
            with self.assertRaisesRegex(ValueError, "Grounding verification rejected"):
                self.client().analyze_logs(
                    title="Synthetic test", category="Execution",
                    log_source="synthetic fixture", logs="process=powershell.exe",
                    retrieval_method="keyword",
                )

    def test_a_technique_number_that_does_not_exist_rejects_the_answer(self):
        for text, log, refused in (("This looks like T9999.", "process=powershell.exe", True), ("This looks like T1059.001.", "process=powershell.exe", False),
                                   ("The user t4711 started it.", "process=powershell.exe user=t4711", False)):
            value = mock_response()
            value["limitations"] = [text]
            with patch.object(gemini_client, "generate_with_bounded_retry", return_value=SimpleNamespace(text=json.dumps(value))):
                run = lambda: self.client().analyze_logs(title="Synthetic test", category="Execution", log_source="synthetic fixture", logs=log, retrieval_method="keyword")  # noqa: E731
                if refused:
                    with self.assertRaisesRegex(ValueError, "technique_number_does_not_exist"):
                        run()
                else:
                    self.assertIn(text, run().limitations)


if __name__ == "__main__":
    unittest.main()
