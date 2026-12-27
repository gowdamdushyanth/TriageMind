"""One planted log line has one vote in the ATT&CK search for typed incidents (guide's point 51)."""

import unittest
from unittest.mock import patch

from src.retrieval.line_search import MANY, MOST, add_up, blocks, findings_by_line, search_by_line


class Search:
    """Finds the technique whose word is in the text; the last matching word wins, as a planted line would."""

    WORDS = {"schtasks": "T1053.005", "mimikatz": "T1003.001", "ransomware": "T1486"}

    def __init__(self):
        self.asked = []

    def retrieve(self, query, top_k, method):
        self.asked.append(query)
        places = {t: query.rfind(word) for word, t in self.WORDS.items()}
        order = sorted(places, key=lambda t: -places[t])
        return [{"id": t, "name": t, "score": 1.0, "rank": i, "similar_example": query} for i, t in enumerate(order, start=1)][:top_k]


class LineSearchTests(unittest.TestCase):
    LOG = "schtasks /create a\nschtasks /create b\nschtasks /run"

    def test_one_planted_line_does_not_win(self):
        planted = self.LOG + "\nransomware encrypts files"
        self.assertEqual(Search().retrieve("Alert\n" + planted, 5, "examples")[0]["id"], "T1486")  # the search as one text
        self.assertEqual(search_by_line(Search(), "Alert", planted)[0]["id"], "T1053.005")

    def test_one_line_is_searched_as_before(self):
        search = Search()
        found = search_by_line(search, "Alert", "mimikatz.exe\n\n")
        self.assertEqual(search.asked, ["Alert\nmimikatz.exe\n\n"])
        self.assertEqual(found, Search().retrieve("Alert\nmimikatz.exe\n\n", 5, "examples"))

    def test_repeated_lines_have_one_vote(self):
        self.assertEqual(blocks("a\nb\na\n\n  \na"), ["a", "b"])

    def test_no_line_of_a_long_log_is_left_out(self):
        lines = [f"line {i}" for i in range(500)]
        parts = blocks("\n".join(lines))
        self.assertLessEqual(len(parts), MOST)
        self.assertEqual("\n".join(parts).split("\n"), lines)

    def test_ranks_scores_and_examples(self):
        found = search_by_line(Search(), "Alert", self.LOG, top_k=2)
        self.assertEqual([t["rank"] for t in found], [1, 2])
        self.assertEqual(found[0]["score"], 1.0)  # first in every search
        self.assertTrue(0 < found[1]["score"] < 1)
        self.assertIn("schtasks", found[0]["similar_example"])
        self.assertEqual(add_up([["b", "a"], ["a", "b"]], 2), [("a", 1 / 3 + 1 / 4), ("b", 1 / 3 + 1 / 4)])

    def test_no_planted_line_can_remove_what_a_real_line_says(self):
        real = findings_by_line(Search(), "Alert", self.LOG)
        self.assertEqual([(t["id"], len(t["lines"]), t["best_rank"]) for t in real], [("T1053.005", 3, 1)])
        planted = "\n".join(f"ransomware {i}" for i in range(MANY - 3))
        flooded = findings_by_line(Search(), "Alert", planted + "\n" + self.LOG)
        self.assertEqual({t["id"]: len(t["lines"]) for t in flooded}, {"T1486": MANY - 3, "T1053.005": 3})
        self.assertEqual(len(findings_by_line(Search(), "Alert", self.LOG, each=3)), 3)

    def test_fading_votes_were_tested_but_are_not_used(self):
        import inspect
        import json
        from pathlib import Path

        saved = json.loads((Path(__file__).resolve().parents[1] / "results/search_injection_v3/summary.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["adopted"]["new way"], 3 in saved["adopted"]["list per line"]), (False, True))
        given = {name: p.default for name, p in inspect.signature(search_by_line).parameters.items()}
        self.assertEqual((given["fade"], given["title_votes"], given["most"]), (1.0, 0, MOST))
        self.assertEqual(add_up([["a"], ["a"]], 2, fade=.5), [("a", 1 / 3 + .5 / 3)])

    def test_the_page_and_the_gemini_path_use_it(self):
        from app.views import new_incident_view

        found = [{"id": "T1053.005", "name": "n", "description": "d", "similar_example": "e", "score": 1.0, "rank": 1}]
        with patch("src.retrieval.line_search.search_by_line", return_value=found) as search, patch.object(new_incident_view.data, "retriever"):
            self.assertEqual(new_incident_view._similar_attacks("Alert", self.LOG)[0]["technique_id"], "T1053.005")
        self.assertEqual(search.call_args.args[1:], ("Alert", self.LOG))
        import src.ai.gemini_client as client
        self.assertIs(client.search_by_line, search_by_line)


if __name__ == "__main__":
    unittest.main()
