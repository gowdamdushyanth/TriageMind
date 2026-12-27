"""The reviewer background questionnaire (scripts/reviewer_background_v1.py): the form, the checks of a returned file, the counts."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reviewer_background_v1 as rb  # noqa: E402


def answers(**changes):
    row = {"reviewer_id": "R7", "role": "intern in security", "role_other": "", "years": "less than 1", "alert_triage": "a few times",
           "attack_familiarity": "I have read about it", "flow_familiarity": "somewhat", "training": "a university course",
           "forms_filled": "severity, third round (80 alerts); ATT&CK relevance", "ai_or_search_used": "no", "ai_or_search_detail": "",
           "discussed": "no", "discussed_detail": "", "time_per_form": "about an hour", "consent": "I agree",
           "form_opened_utc": "2026-12-23T08:00:00.000Z", "saved_utc": "2026-12-23T08:04:10.000Z"}
    return {**row, **changes}


class TestReviewerBackground(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        base = Path(self.folder.name)
        self.patches = [mock.patch.object(rb, "FOLDER", base / "pack"), mock.patch.object(rb, "FORM", base / "pack/form.html"),
                        mock.patch.object(rb, "RETURNED", base / "pack/returned"), mock.patch.object(rb, "OUT", base / "out")]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.folder.cleanup()

    def write(self, row, header=None):
        path = Path(self.folder.name) / f"answer_{len(list(Path(self.folder.name).glob('answer_*')))}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header or rb.HEADER, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_form_has_every_question_works_offline_and_asks_no_name(self):
        with mock.patch("builtins.print"):
            rb.build()
        page = rb.FORM.read_text(encoding="utf-8")
        for field, *_ in rb.QUESTIONS:
            self.assertIn(f'data-field="{field}"', page)
        self.assertIn("default-src 'none'", page)  # no network access from the page
        self.assertNotIn("http", page.split("<script>")[1])
        for word in ("e-mail address\"", "name=\"name\"", "employer\""):
            self.assertNotIn(word, page)
        for name in rb.FORMS:  # every form that came back can be ticked, under the heading for the right reviewer
            self.assertIn(f'value="{rb.html.escape(name)}"', page)
            self.assertNotIn(";", name)  # the saved answer joins the ticked names with a semicolon
        self.assertLess(page.index("If you are reviewer 1 or reviewer 2:"), page.index("If you are reviewer 3:"))
        with self.assertRaises(SystemExit):
            rb.build()  # never overwritten

    def test_answers_from_the_first_and_the_second_form_are_both_accepted(self):
        self.assertEqual(rb.problems([answers()]), [])  # the first form's choices
        self.assertEqual(rb.problems([answers(forms_filled="; ".join(rb.FIRST_TWO))]), [])
        self.assertEqual(rb.problems([answers(forms_filled="; ".join(rb.THIRD))]), [])

    def test_the_list_of_returned_forms_counts_only_the_answers_of_that_reviewer(self):
        study = Path(self.folder.name) / "study"
        path = study / rb.FIRST_TWO["Severity review, 34 cases, fifth round"].format(r="1")
        path.parent.mkdir(parents=True)
        path.write_text("case,severity,reviewer_id\n1,High,R1\n2,,R1\n3,Low,R2\n", encoding="utf-8")
        with mock.patch.object(rb, "STUDY", study):
            self.assertEqual(rb.returned(), {"R1": {"Severity review, 34 cases, fifth round": 1}})

    def test_a_good_file_is_copied_unchanged_and_counted(self):
        path = self.write(answers())
        with mock.patch("builtins.print"):
            rb.receive(path)
            rb.receive(self.write(answers(reviewer_id="Reviewer 8", role="SOC or security analyst", years="3 to 5")))
            result = rb.summary()
        self.assertEqual((rb.RETURNED / "reviewer_background_R7.csv").read_bytes(), path.read_bytes())
        self.assertTrue((rb.RETURNED / "reviewer_background_Reviewer_8.csv").exists())  # an ID with a space is fine
        self.assertEqual(result["reviewers"], 2)
        self.assertEqual(result["counts"]["role"]["intern in security"], 1)
        self.assertEqual(result["counts"]["forms_filled"]["ATT&CK relevance"], 2)

    def test_faulty_files_are_refused_and_nothing_is_copied(self):
        bad = [answers(consent=""), answers(years="ten"), answers(forms_filled="something else"), answers(reviewer_id="R 7/x"),
               answers(saved_utc="yesterday")]
        for row in bad:
            with self.assertRaises(SystemExit):
                rb.receive(self.write(row))
        with self.assertRaises(SystemExit):
            rb.receive(self.write({k: v for k, v in answers().items() if k != "training"}, [h for h in rb.HEADER if h != "training"]))
        self.assertFalse(rb.RETURNED.exists() and any(rb.RETURNED.iterdir()))
        with mock.patch("builtins.print"):
            rb.receive(self.write(answers()))
        with self.assertRaises(SystemExit):
            rb.receive(self.write(answers()))  # the same reviewer twice


if __name__ == "__main__":
    unittest.main()
