"""The form for a person who looks after real machines (guide's point 18). Answers here are made up."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import priority_real_machines_v1 as study  # noqa: E402
from src.risk.priority_v2 import HARM, importance_from_harm, load_table  # noqa: E402

LEVELS = study.LEVELS
KEY = pd.DataFrame([{"number": n + 1, "turn": n // 4 + 3 * (n % 4), "official_test_id": n, "flow_severity": LEVELS[n % 4], "alert": "x"} for n in range(32)])


class RealMachines(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, path in (("PACK", Path(folder.name) / "pack"), ("OUT", Path(folder.name) / "out")):
            patch = mock.patch.object(study, name, path)
            patch.start()
            self.addCleanup(patch.stop)
        (study.PACK / "returned").mkdir(parents=True)
        KEY.to_csv(study.PACK / "PRIVATE_key.csv", index=False)

    def answer(self, choose, change=None) -> Path:
        """A returned file with ten machines. ``choose(severity, importance)`` gives the priority."""
        harms, table = list(HARM), []
        machines = [dict(zip(study.ASKED, (harms[i % 4], harms[0], harms[(i // 4) % 4]))) for i in range(10)]
        level = [importance_from_harm(**{q: m[c] for c, q in study.ASKED.items()})["importance"] for m in machines]
        base = {"person_id": "lab1", "role": "yes", "agreed": "yes", "opened_utc": "a", "saved_utc": "b"}
        table += [{**base, "part": "machine", "number": i + 1, "machine": f"machine, {i}", **m, "own_importance": level[i]} for i, m in enumerate(machines)]
        table += [{**base, "part": "alert", "number": r.number, "machine": f"machine, {r.turn % 10}", "priority": choose(r.flow_severity, level[r.turn % 10])} for r in KEY.itertuples()]
        if change:
            change(table)
        with study.returned(1).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, study.HEADER)
            writer.writeheader()
            writer.writerows(table)
        return study.returned(1)

    def result(self, choose) -> dict:
        machines, alerts, wrong = study.read(self.answer(choose))
        self.assertEqual(wrong, [])
        return study.score(machines, alerts, KEY)

    def test_a_person_who_decides_like_the_table(self):
        table = load_table()
        found = self.result(lambda severity, importance: table[severity][importance])
        self.assertEqual((found["exact"]["app"], found["importance"]["equal"], found["reading"]), (1.0, 10, "holds on real machines"))

    def test_a_person_who_ignores_the_machine(self):
        found = self.result(lambda severity, importance: severity)
        self.assertEqual((found["exact"]["severity"], found["reading"]), (1.0, "does not hold"))

    def test_a_person_who_always_says_the_same(self):
        self.assertEqual(self.result(lambda severity, importance: "Critical")["reading"], "does not hold")

    def test_files_that_are_not_complete(self):
        for change, words in ((lambda t: t[12].update(priority=""), "without a priority"), (lambda t: t[0].update(if_stopped=""), "about a machine is missing"), (lambda t: t[11].update(machine="other"), "another machine"),
                              (lambda t: t.pop(), "not those of the form"), (lambda t: [r.update(agreed="no") for r in t], "did not agree"), (lambda t: t[5].update(person_id="b"), "ID")):
            self.assertIn(words, " ".join(study.read(self.answer(lambda s, i: s, change))[2]))

    def test_the_page_says_nothing_about_the_answers(self):
        text = study.page(1, KEY)
        for word in ("PRIVATE", "official_test_id", "NIST", "TriageMind", "expected"):
            self.assertNotIn(word, text)
        self.assertIn("Content-Security-Policy", text)

    @unittest.skipUnless((ROOT / "data/human_study_v1/priority_v1/PRIVATE_key.csv").is_file(), "the reviewers' forms are not in git")
    def test_the_alerts(self):
        cases = study.select()
        self.assertEqual(cases["flow_severity"].value_counts().to_dict(), dict.fromkeys(LEVELS, 8))
        used = pd.read_csv(ROOT / "data/human_study_v1/priority_v1/PRIVATE_key.csv")["official_test_id"]
        self.assertFalse(set(cases["official_test_id"]) & set(used))
        for level, part in cases.groupby("flow_severity"):
            self.assertEqual(part["turn"].diff().dropna().unique().tolist(), [1], level)


if __name__ == "__main__":
    unittest.main()
