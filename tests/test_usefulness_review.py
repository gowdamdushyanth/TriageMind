"""Usefulness review (invented ratings only; no human answers)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from usefulness_review_v1 import answer_text, choose_flows, page, plain, problems_in, read_csv, score  # noqa: E402

KEY = [{"item_id": f"USE-{2 * i + j:03d}", "flow_id": f"f{i}", "condition": c} for i in range(6) for j, c in enumerate(("rag", "llm_only"))]


def ratings(reviewer, value):
    return [{"item_id": k["item_id"], "reviewer_id": reviewer, "relevance": str(value(k)), "usefulness": "3", "comment": ""} for k in KEY]


class TestUsefulnessReview(unittest.TestCase):
    def test_flows_are_spread_over_attack_types(self):
        chosen = choose_flows({f"{kind}{i}": kind for kind in "abc" for i in range(9)}, 12, 1)
        self.assertEqual([sum(flow[0] == kind for flow in chosen) for kind in "abc"], [4, 4, 4])
        self.assertEqual(len(set(chosen)), 12)

    def test_reference_numbers_are_removed(self):
        self.assertEqual(plain("Scan seen [LOG-L000002, LOG-L000003] as in ATTACK-CAND-001."), "Scan seen as in .")
        shown = answer_text('{"mitre_mappings": [{"candidate_ref": "ATTACK-CAND-001", "technique_id": "T1", "technique_name": "n"}]}')
        self.assertEqual(shown["Possible ATT&CK techniques"], ["T1 n"])

    def test_page_does_not_tell_how_an_answer_was_written(self):
        text = page([{"item_id": "USE-001", "card": ["proto: tcp"], "answer": {"Summary": ["x"]}}], 1, {})
        for word in ("llm_only", '"rag"', "condition", "flow_id"):
            self.assertNotIn(word, text)

    def test_incomplete_or_repeated_files_are_refused(self):
        good = ratings("A", lambda k: 4)
        ids = [k["item_id"] for k in KEY]
        self.assertEqual(problems_in(good, ids, "B"), [])
        self.assertTrue(problems_in(good, ids, "a"))
        self.assertTrue(problems_in(good[1:], ids, ""))
        self.assertTrue(problems_in([{**good[0], "relevance": "6"}, *good[1:]], ids, ""))

    def test_score_is_rag_minus_no_rag(self):
        result = score(*(ratings(r, lambda k: 4 if k["condition"] == "rag" else 2) for r in "AB"), KEY)["results"]
        self.assertEqual(result["relevance"]["difference"], 2)
        self.assertEqual(result["usefulness"]["difference"], 0)
        self.assertEqual(result["relevance"]["agreement_quadratic_kappa"], 1)

    def test_saved_result_repeats_from_the_returned_files(self):
        folder = ROOT / "data/human_study_v1/usefulness"
        if not (folder / "returned").is_dir():
            self.skipTest("the reviewers' files are kept locally")
        first, second, key = (read_csv(folder / name) for name in ("returned/usefulness_reviewer_1.csv", "returned/usefulness_reviewer_2.csv", "PRIVATE_key.csv"))
        self.assertEqual(problems_in(first, [row["item_id"] for row in key], second[0]["reviewer_id"]), [])
        saved = json.loads((ROOT / "results/human_study_v1/usefulness/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(score(first, second, key)["results"], saved["results"])


if __name__ == "__main__":
    unittest.main()
