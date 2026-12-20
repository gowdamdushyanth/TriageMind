"""Search over real attack examples (invented texts and vectors; no model is loaded)."""

import unittest

import numpy as np

from src.retrieval import ranking
from src.retrieval.attack_examples import ExampleIndex, atomic_commands
from src.triage.mitre_retrieval import MitreRetriever, incident_query

VECTORS = {"steal passwords": [1, 0, 0], "scan ports": [0, 1, 0], "delete files": [0, 0, 1]}


def unit(*values):
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def retriever():
    found = MitreRetriever.__new__(MitreRetriever)
    found.config, found.corpus_version = {}, "test"
    found.techniques = [{"id": f"T{i}", "name": text, "description": text, "platforms": [], "text": text} for i, text in enumerate(VECTORS)]
    found.embeddings = np.asarray(list(VECTORS.values()), dtype=np.float32)
    found._example_config = {"semantic_weight": 0.7, "example_weight": 0.9}
    found._example_records = [{"query": "mimikatz sekurlsa", "target_id": "T0", "source_name": "Group A"},
                              {"query": "nmap against the subnet", "target_id": "T1", "source_name": "Group B"}]
    found._examples = ExampleIndex([r["query"] for r in found._example_records] + list(VECTORS), np.array([0, 1, 0, 1, 2]),
                                   np.vstack([unit(1, 0, .1), unit(.1, 1, 0), found.embeddings]), 3)
    found._encode_query = lambda query: unit(.6, 0, .7)  # in meaning closest to "delete files"
    return found


class TestExampleSearch(unittest.TestCase):
    def test_exact_words_of_a_real_example_lift_its_technique(self):
        found = retriever()
        self.assertEqual(found.retrieve("mimikatz sekurlsa", method="hybrid", alpha=1.0)[0]["id"], "T2")
        rows = {r["id"]: r for r in found.retrieve("mimikatz sekurlsa", top_k=3, method="examples")}
        self.assertGreater(rows["T0"]["score"], rows["T1"]["score"])
        self.assertEqual(rows["T0"]["similar_example"]["source"], "Group A")
        self.assertIsNone(rows["T2"]["similar_example"])  # its only "example" is its own description

    def test_index_keeps_the_best_example_of_each_technique(self):
        semantic, lexical, order, similarity = retriever()._examples.search("nmap", unit(0, 1, 0))
        self.assertAlmostEqual(float(semantic[1]), 1.0, places=6)  # the description, not the weaker example
        self.assertEqual([bool(v) for v in lexical], [False, True, False])
        self.assertEqual(len(order), 5)
        self.assertTrue(np.all(np.diff(similarity) <= 0))

    def test_weight_zero_is_the_description_ranking(self):
        ranks = np.array([2, 0, 1], dtype=np.uint16)
        scores = ranking.example_search_scores(ranks, np.array([.9, .1, .2]), np.array([3., 0, 0]), 0.7, 0.0, ["a", "b", "c"])
        self.assertEqual(np.argsort(-scores).tolist(), [1, 2, 0])

    def test_sizes_must_match(self):
        with self.assertRaises(ValueError):
            ExampleIndex(["a"], np.array([0, 1]), np.eye(2, dtype=np.float32), 2)

    def test_commands_get_their_default_values_and_lose_technique_ids(self):
        import tempfile
        from pathlib import Path

        text = """discovery:
  T1046:
    atomic_tests:
    - name: Port scan
      auto_generated_guid: g1
      input_arguments: {host: {default: 127.0.0.1}}
      executor: {command: 'nmap #{host} > T1046.txt'}
  T0000:
    atomic_tests:
    - {name: old, auto_generated_guid: g2, executor: {command: x}}
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.yaml"
            path.write_text(text, encoding="utf-8")
            self.assertEqual(atomic_commands(path, {"T1046"}), [("T1046", "Port scan\nnmap 127.0.0.1 >  .txt")])

    def test_incident_text_has_no_labels(self):
        self.assertEqual(incident_query("Title", "line 1\nline 2"), "Title\nline 1\nline 2")


if __name__ == "__main__":
    unittest.main()
