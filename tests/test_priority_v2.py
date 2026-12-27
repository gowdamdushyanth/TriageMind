import json
import tempfile
import unittest
from pathlib import Path

from src.risk.priority import IMPORTANCE, LEVELS
from src.risk.priority_v2 import HARM, importance_from_harm, load_table, organisational_priority

ROOT = Path(__file__).resolve().parents[1]


class TestLearnedTable(unittest.TestCase):
    def test_the_table_is_the_one_of_the_saved_experiment(self):
        saved = json.loads((ROOT / "results/learned_priority_v1/summary.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["adopted"])
        self.assertEqual(load_table(), saved["table"])

    def test_more_severe_or_more_important_never_lowers_the_priority(self):
        table = load_table()
        for row in table.values():
            values = [LEVELS.index(row[i]) for i in IMPORTANCE]
            self.assertEqual(values, sorted(values))
        for importance in IMPORTANCE:
            values = [LEVELS.index(table[s][importance]) for s in LEVELS]
            self.assertEqual(values, sorted(values))

    def test_explanations(self):
        self.assertEqual(organisational_priority("High", "Critical")["priority"], "High")
        self.assertIn("the same level", organisational_priority("High", "Critical")["explanation"])
        self.assertIn("2 levels lower", organisational_priority("High", "Low")["explanation"])
        self.assertIn("one level higher", organisational_priority("Low", "High")["explanation"])
        self.assertEqual(organisational_priority("Medium", None)["priority"], "Medium")

    def test_unknown_values_and_broken_tables_are_refused(self):
        for severity, importance in (("Severe", "High"), ("High", "Very high")):
            with self.assertRaises(ValueError):
                organisational_priority(severity, importance)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "table.json")
            path.write_text(json.dumps({"table": {"Low": {"Low": "Low"}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_table(path)


class TestImportanceFromHarm(unittest.TestCase):
    def test_the_highest_impact_counts(self):
        found = importance_from_harm("none or limited", "severe", "serious")
        self.assertEqual((found["importance"], found["because_of"]), ("High", "integrity"))
        self.assertEqual(importance_from_harm(*["none or limited"] * 3)["importance"], "Low")
        self.assertEqual(importance_from_harm("none or limited", "none or limited", "catastrophic")["importance"], "Critical")
        self.assertEqual(tuple(HARM.values()), IMPORTANCE)

    def test_an_unknown_answer_is_refused(self):
        with self.assertRaises(ValueError):
            importance_from_harm("bad", "serious", "serious")


if __name__ == "__main__":
    unittest.main()
