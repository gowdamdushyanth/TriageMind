"""The ten knowledge questions: the form holds no answers, and a returned form is checked and scored."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import reviewer_knowledge_v1 as quiz  # noqa: E402


def filled(folder: str, right: int, **other: str) -> Path:
    row = {f"q{n}": choices[place] if n <= right else quiz.UNKNOWN for n, (_, choices, place) in enumerate(quiz.QUESTIONS, 1)}
    row |= {"reviewer_id": "r2", "looked_up": "no", "form_opened_utc": "2026-12-28T10:00:00.000Z", "saved_utc": "2026-12-28T10:05:00.000Z"} | other
    path = Path(folder) / "f.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, quiz.HEADER)
        writer.writeheader()
        writer.writerow(row)
    return path


class KnowledgeTests(unittest.TestCase):
    def test_form_does_not_show_which_answer_is_right(self):
        page = quiz.page()
        self.assertEqual(page.count("<fieldset"), len(quiz.QUESTIONS) + 1)
        for word in ("correct", "right answer", "score", "pass mark", "http://", "https://"):
            self.assertNotIn(word, page.lower())
        self.assertEqual(len({place for _, _, place in quiz.QUESTIONS}), 4)  # the right one is not always at the same place

    def test_scoring_and_pass_mark(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(quiz.score(quiz.read(filled(folder, 7)))["passes"])
            self.assertFalse(quiz.score(quiz.read(filled(folder, 6)))["passes"])
            self.assertFalse(quiz.score(quiz.read(filled(folder, 10, looked_up="yes")))["passes"])
            self.assertEqual(quiz.score(quiz.read(filled(folder, 8)))["wrong_or_not_known"], [9, 10])

    def test_faulty_forms_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for change in ({"reviewer_id": "SELFTEST"}, {"q3": "maybe"}, {"looked_up": ""}, {"saved_utc": "2026-12-28T10:00:05.000Z"}):
                with self.subTest(change), self.assertRaises(ValueError):
                    quiz.read(filled(folder, 9, **change))


if __name__ == "__main__":
    unittest.main()
