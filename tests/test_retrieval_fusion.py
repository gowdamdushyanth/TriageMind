import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from src.triage.mitre_retrieval import MitreRetriever


class TestLegacyScoreHybridRetrieval(unittest.TestCase):
    """The pre-2026-12-11 app fusion, kept only for the before/after comparison."""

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
        results = self.retriever._legacy_score_hybrid_search("query", 2, alpha=0.0)

        self.assertEqual(results[0][0], 1)
        self.assertAlmostEqual(results[0][1], 0.8)

    def test_alpha_one_uses_normalized_semantic_scores(self):
        results = self.retriever._legacy_score_hybrid_search("query", 2, alpha=1.0)

        self.assertEqual(results[0][0], 0)
        self.assertAlmostEqual(results[0][1], 0.6)

    def test_midpoint_combines_semantic_and_lexical_scores(self):
        results = self.retriever._legacy_score_hybrid_search("query", 2, alpha=0.5)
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


class TestEvaluatedHybridRetrieval(unittest.TestCase):
    """The hybrid used by the app must be the benchmark's rank-normalised BM25 + semantic fusion."""

    def _retriever(self, semantic):
        import numpy as np
        retriever = MitreRetriever.__new__(MitreRetriever)
        retriever.config = {"bm25_k1": 1.5, "bm25_b": 0.75, "hybrid_alpha": 0.7, "default_method": "hybrid", "rrf_constant": 60}
        retriever.techniques = [
            {"id": "T1", "name": "a", "description": "", "platforms": [], "text": "network scanning of remote hosts"},
            {"id": "T2", "name": "b", "description": "", "platforms": [], "text": "credential dumping from memory"},
            {"id": "T3", "name": "c", "description": "", "platforms": [], "text": "exfiltration over web service"},
        ]
        retriever.corpus_version = "test"
        retriever._semantic_scores = Mock(return_value=np.asarray(semantic, dtype=np.float32))
        return retriever

    def test_default_method_and_alpha_come_from_config(self):
        retriever = self._retriever([0.1, 0.9, 0.2])
        rows = retriever.retrieve("scanning remote hosts", top_k=3)
        self.assertEqual(rows[0]["retrieval_method"], "hybrid")
        self.assertEqual(rows[0]["alpha"], 0.7)

    def test_hybrid_matches_shared_ranking_module(self):
        import numpy as np
        from src.retrieval import ranking
        retriever = self._retriever([0.1, 0.9, 0.2])
        query = "scanning remote hosts"
        sem_ranks = ranking.ranks_from_scores(np.asarray([0.1, 0.9, 0.2], dtype=np.float32))
        lex_ranks = ranking.ranks_from_scores(retriever._bm25_scores(query), positive_only=True)
        expected = ranking.hybrid_order(sem_ranks, lex_ranks, 0.7, ["T1", "T2", "T3"]).tolist()
        got = [row["id"] for row in retriever.retrieve(query, top_k=3)]
        self.assertEqual(got, [["T1", "T2", "T3"][i] for i in expected])

    def test_alpha_zero_is_pure_bm25_and_alpha_one_is_pure_semantic(self):
        retriever = self._retriever([0.1, 0.9, 0.2])
        self.assertEqual(retriever.retrieve("credential dumping", top_k=1, alpha=0.0)[0]["id"], "T2")
        self.assertEqual(retriever.retrieve("network scanning", top_k=1, alpha=0.0)[0]["id"], "T1")
        self.assertEqual(retriever.retrieve("network scanning", top_k=1, alpha=1.0)[0]["id"], "T2")

    def test_invalid_alpha_and_method_rejected(self):
        retriever = self._retriever([0.1, 0.9, 0.2])
        with self.assertRaises(ValueError):
            retriever.retrieve("x y", alpha=1.5)
        with self.assertRaises(ValueError):
            retriever.retrieve("x y", method="magic")

    def test_bm25_excludes_documents_without_matching_terms(self):
        retriever = self._retriever([0.1, 0.9, 0.2])
        self.assertEqual(retriever.retrieve("zzzz", method="bm25"), [])


if __name__ == "__main__":
    unittest.main()
