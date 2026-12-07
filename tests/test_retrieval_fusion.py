import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.triage.mitre_retrieval import MitreRetriever


class TestWeightedHybridRetrieval(unittest.TestCase):
    def setUp(self):
        self.retriever = MitreRetriever.__new__(MitreRetriever)
        self.retriever.techniques = [{"text": "first"}, {"text": "second"}]
        self.retriever._keyword_search = Mock(
            return_value=[(1, 0.8), (0, 0.0)]
        )
        self.retriever._semantic_search = Mock(
            return_value=[(0, 0.2), (1, 0.0)]
        )

    def test_alpha_zero_uses_lexical_scores(self):
        results = self.retriever._hybrid_search("query", 2, alpha=0.0)

        self.assertEqual(results[0][0], 1)
        self.assertAlmostEqual(results[0][1], 0.8)

    def test_alpha_one_uses_normalized_semantic_scores(self):
        results = self.retriever._hybrid_search("query", 2, alpha=1.0)

        self.assertEqual(results[0][0], 0)
        self.assertAlmostEqual(results[0][1], 0.6)

    def test_midpoint_combines_semantic_and_lexical_scores(self):
        results = self.retriever._hybrid_search("query", 2, alpha=0.5)
        scores = dict(results)

        self.assertAlmostEqual(scores[0], 0.3)
        self.assertAlmostEqual(scores[1], 0.65)
        self.assertEqual(results[0][0], 1)

    def test_keyword_retrieval_returns_insufficient_evidence_when_no_tokens_match(self):
        retriever = MitreRetriever.__new__(MitreRetriever)
        retriever.techniques = [{
            "id": "T1059.001", "name": "PowerShell", "description": "desc",
            "platforms": ["Windows"], "text": "powershell command interpreter",
        }]
        retriever.corpus_version = "test"
        self.assertEqual(retriever.retrieve("unrelated-token", method="keyword"), [])
        self.assertIn("No relevant", retriever.format_evidence(
            "unrelated-token", method="keyword"
        ))

    def test_retrieval_rejects_empty_query_and_deduplicates_ids(self):
        retriever = MitreRetriever.__new__(MitreRetriever)
        entry = {
            "id": "T1059.001", "name": "PowerShell", "description": "desc",
            "platforms": ["Windows"], "text": "powershell command interpreter",
        }
        retriever.techniques = [entry, dict(entry)]
        retriever.corpus_version = "test"
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            retriever.retrieve("   ", method="keyword")
        rows = retriever.retrieve("powershell", top_k=5, method="keyword")
        self.assertEqual([row["id"] for row in rows], ["T1059.001"])
        self.assertIn("tactics", rows[0])

    def test_local_stix_tactics_and_data_sources_are_returned_without_changing_rank_text(self):
        bundle = {
            "objects": [
                {"type": "x-mitre-collection", "name": "Enterprise ATT&CK", "x_mitre_version": "test-version"},
                {
                    "type": "attack-pattern",
                    "name": "PowerShell",
                    "description": "An adversary executes commands.",
                    "x_mitre_platforms": ["Windows"],
                    "x_mitre_data_sources": ["Process: Process Creation", "Command: Command Execution"],
                    "kill_chain_phases": [
                        {"kill_chain_name": "mitre-attack", "phase_name": "execution"},
                        {"kill_chain_name": "other-chain", "phase_name": "ignored"},
                    ],
                    "external_references": [{
                        "source_name": "mitre-attack",
                        "external_id": "T1059.001",
                        "url": "https://attack.mitre.org/techniques/T1059/001/",
                    }],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "attack.json"
            path.write_text(json.dumps(bundle), encoding="utf-8")
            with patch("src.triage.mitre_retrieval.MITRE_FILE", path):
                techniques, version = MitreRetriever._load_corpus()
        self.assertEqual(version, "test-version")
        self.assertEqual(techniques[0]["tactics"], ["execution"])
        self.assertEqual(len(techniques[0]["data_sources"]), 2)
        self.assertEqual(techniques[0]["reference_url"], "https://attack.mitre.org/techniques/T1059/001/")
        self.assertNotIn("execution", techniques[0]["text"])


if __name__ == "__main__":
    unittest.main()
