import unittest

import numpy as np

from src.retrieval import ranking
from src.retrieval.mapping_confidence import FEATURE_NAMES, SEMANTIC_FEATURE_NAMES, features_for, mapping_features, semantic_mapping_features
from src.triage.attack_mitigations import load_mitigation_index


class TestRankingPrimitives(unittest.TestCase):
    def test_ranks_ties_by_index_and_positive_only(self):
        ranks = ranking.ranks_from_scores(np.asarray([0.0, 2.0, 2.0, 1.0], dtype=np.float32), positive_only=True)
        self.assertEqual(ranks.tolist(), [4, 0, 1, 2])

    def test_metrics(self):
        metrics = ranking.ranking_metrics(np.asarray([0, 2, 9, 50]), n_docs=50)
        self.assertEqual(metrics["recall_at_1"], 0.25)
        self.assertEqual(metrics["recall_at_3"], 0.5)
        self.assertEqual(metrics["recall_at_10"], 0.75)
        self.assertAlmostEqual(metrics["mrr"], (1 + 1 / 3 + 1 / 10) / 4)

    def test_hybrid_extremes(self):
        sem = np.asarray([0, 1, 2], dtype=np.uint16)
        lex = np.asarray([2, 1, 0], dtype=np.uint16)
        ids = ["a", "b", "c"]
        self.assertEqual(ranking.hybrid_order(sem, lex, 1.0, ids).tolist()[0], 0)
        self.assertEqual(ranking.hybrid_order(sem, lex, 0.0, ids).tolist()[0], 2)

    def test_select_alpha_prefers_mrr_then_recall_then_lower_alpha(self):
        rows = [{"alpha": 0.3, "mrr": 0.4, "recall_at_10": 0.6}, {"alpha": 0.7, "mrr": 0.4, "recall_at_10": 0.6},
                {"alpha": 0.5, "mrr": 0.39, "recall_at_10": 0.9}]
        self.assertEqual(ranking.select_alpha(rows), 0.3)

    def test_multi_relevant_metrics_excludes_no_relevant_queries(self):
        out = ranking.multi_relevant_metrics([["a", "b"], ["c", "d"], ["e"]], [{"b"}, {"x"}, set()])
        self.assertEqual(out["queries_scored"], 2)
        self.assertEqual(out["queries_without_relevant_item"], 1)
        self.assertEqual(out["recall_at_3"], 0.5)
        self.assertAlmostEqual(out["mrr"], 0.25)

    def test_mapping_features_describe_hybrid_top1(self):
        feats, top1 = mapping_features(np.asarray([0.9, 0.2, 0.1], dtype=np.float32),
                                       np.asarray([5.0, 0.0, 1.0], dtype=np.float32), 0.7, ["a", "b", "c"])
        self.assertEqual(top1, 0)
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertEqual(feats[2], 1.0)
        self.assertAlmostEqual(feats[3], 1.0)


    def test_semantic_mapping_features_describe_semantic_top1_with_index_ties(self):
        feats, top1 = semantic_mapping_features(np.asarray([0.3, 0.5, 0.5, 0.1], dtype=np.float32))
        self.assertEqual(top1, 1)
        self.assertEqual(len(feats), len(SEMANTIC_FEATURE_NAMES))
        self.assertAlmostEqual(feats[0], 0.5)
        self.assertAlmostEqual(feats[1], 0.0)

    def test_features_for_names_the_top1_of_the_requested_ranking(self):
        class Retriever:
            techniques = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
            config = {"hybrid_alpha": 0.0}

            def _semantic_scores(self, query):
                return np.asarray([0.9, 0.2, 0.1], dtype=np.float32)

            def _bm25_scores(self, query):
                return np.asarray([0.0, 0.0, 4.0], dtype=np.float32)

        self.assertEqual(features_for(Retriever(), "q", "semantic")[1], "a")
        self.assertEqual(features_for(Retriever(), "q", "hybrid")[1], "c")
        with self.assertRaises(ValueError):
            features_for(Retriever(), "q", "bm25")

    def test_bounded_relevance_metrics(self):
        rankings = [["x", "a", "b"], ["c", "d", "e"], ["f"]]
        relevant = [{"a"}, {"e"}, set()]
        judged = [{"a", "b"}, {"c", "d", "e"}, {"f"}]
        out = ranking.bounded_relevance_metrics(rankings, relevant, judged, ks=(1, 3))
        self.assertAlmostEqual(out["lower"]["mrr"], (1 / 2 + 1 / 3) / 2)
        self.assertAlmostEqual(out["upper"]["mrr"], (1 + 1 / 3) / 2)
        self.assertAlmostEqual(out["condensed"]["mrr"], (1 + 1 / 3) / 2)
        self.assertEqual(out["lower"]["queries_scored"], 2)
        self.assertAlmostEqual(out["judged_at_k"]["judged_at_1"], 2 / 3)
        self.assertAlmostEqual(out["judged_at_k"]["judged_at_3"], 6 / 7)
        with self.assertRaises(ValueError):
            ranking.bounded_relevance_metrics([["a"]], [{"a"}], [set()])


class TestMitigations(unittest.TestCase):
    def test_only_active_mitigates_relationships_are_used(self):
        bundle = {"objects": [
            {"type": "attack-pattern", "id": "ap1", "external_references": [{"source_name": "mitre-attack", "external_id": "T1046"}]},
            {"type": "course-of-action", "id": "c1", "name": "Segment", "description": "x",
             "external_references": [{"source_name": "mitre-attack", "external_id": "M1030"}]},
            {"type": "course-of-action", "id": "c2", "name": "Old", "x_mitre_deprecated": True,
             "external_references": [{"source_name": "mitre-attack", "external_id": "M9999"}]},
            {"type": "relationship", "relationship_type": "mitigates", "source_ref": "c1", "target_ref": "ap1"},
            {"type": "relationship", "relationship_type": "mitigates", "source_ref": "c2", "target_ref": "ap1"},
            {"type": "relationship", "relationship_type": "uses", "source_ref": "c1", "target_ref": "ap1"},
        ]}
        index = load_mitigation_index(bundle=bundle)
        self.assertEqual([m["mitigation_id"] for m in index["T1046"]], ["M1030"])


if __name__ == "__main__":
    unittest.main()
