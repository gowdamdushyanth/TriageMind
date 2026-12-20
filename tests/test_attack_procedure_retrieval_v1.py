import unittest

import numpy as np

from scripts.evaluate_attack_procedure_retrieval_v1 import (
    assign_source_splits,
    clean_description,
    make_bm25,
    ranking_metrics,
    ranks_from_scores,
)


class TestAttackProcedureRetrievalHelpers(unittest.TestCase):
    """Small deterministic tests for corpus-free benchmark utilities."""

    def test_clean_description_preserves_link_text_and_removes_markup(self):
        result = clean_description(
            "Uses [remote access](https://example.invalid) (Citation: source) <b>quietly</b>."
        )
        self.assertEqual(result, "Uses remote access quietly .")

    def test_source_groups_are_deterministic_and_disjoint(self):
        rows = [
            {"source_ref": f"group-{group}", "query_id": f"query-{group}-{item}"}
            for group in range(20)
            for item in range(2)
        ]
        config = {
            "seed": 42,
            "source_group_split": {
                "train_fraction": 0.7,
                "development_fraction": 0.15,
                "test_fraction": 0.15,
            },
        }
        first = assign_source_splits(rows, config)
        second = assign_source_splits(rows, config)
        self.assertEqual(first, second)
        source_partitions = {}
        for row in first:
            source_partitions.setdefault(row["source_ref"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in source_partitions.values()))
        self.assertEqual(
            {row["split"] for row in first}, {"train", "development", "test"}
        )

    def test_bm25_ranks_matching_document_above_nonmatching_document(self):
        score = make_bm25(
            ["credential theft malware", "normal traffic report"], k1=1.5, b=0.75
        )
        scores = score("credential theft")
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(int(np.argmax(scores)), 0)

    def test_absent_retrieval_contributes_zero_to_mrr(self):
        metrics = ranking_metrics(np.asarray([0, 4]), n_docs=4)
        self.assertEqual(metrics["recall_at_1"], 0.5)
        self.assertEqual(metrics["mrr"], 0.5)

    def test_positive_only_ranking_marks_zero_score_as_unretrieved(self):
        ranks = ranks_from_scores(np.asarray([0.8, 0.0, 0.3]), positive_only=True)
        self.assertEqual(int(ranks[0]), 0)
        self.assertEqual(int(ranks[1]), 3)
        self.assertEqual(int(ranks[2]), 1)


if __name__ == "__main__":
    unittest.main()
