"""The priority can come from the learned table, from NIST or from the organisation itself (guide's point 18)."""

import json
import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.risk.priority_v2 import LEVELS, NIST_TABLE, checked, load_table, organisational_priority  # noqa: E402


class PriorityTables(unittest.TestCase):
    def test_the_nist_table(self):
        self.assertEqual([[NIST_TABLE[s][i] for i in LEVELS] for s in LEVELS], [["Low", "Low", "Low", "Medium"], ["Low", "Medium", "Medium", "High"], ["Low", "Medium", "High", "Critical"], ["Low", "Medium", "High", "Critical"]])
        self.assertIs(checked(NIST_TABLE), NIST_TABLE)
        self.assertEqual(organisational_priority("Critical", "Low", NIST_TABLE)["priority"], "Low")

    def test_a_table_with_a_hole_is_refused(self):
        table = {s: dict(row) for s, row in NIST_TABLE.items()}
        table["High"]["Low"] = None
        with self.assertRaises(ValueError):
            checked(table)

    def test_the_saved_comparison(self):
        from priority_outside_check_v1 import result

        saved, now = json.loads((ROOT / "results/priority_outside_check_v1/summary.json").read_text(encoding="utf-8")), result()
        self.assertEqual({k: saved[k] for k in now}, now)
        for table in now["agreement"].values():
            self.assertEqual(table["learned from two reviewers"]["at_most_one_level_apart"], table["learned from two reviewers"]["cells"])

    def test_the_page_offers_all_three(self):
        def page():
            from app.views import network_flow_view as view

            view._render_priority({"flow_id": "x", "severity": {"severity": "Critical"}})

        app = AppTest.from_function(page, default_timeout=60).run()
        self.assertEqual(len(app.radio), 0)  # no importance, no table
        app.selectbox(key="importance_x").select("Low").run()
        said = lambda: " ".join(m.value for m in [*app.markdown, *app.caption])  # noqa: E731
        self.assertIn(load_table()["Critical"]["Low"], app.markdown[0].value)
        app.radio(key="priority_table").set_value("NIST SP 800-30").run()
        self.assertIn("Low", app.markdown[0].value)
        self.assertIn("Table I-2", said())
        app.radio(key="priority_table").set_value("Our own table").run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("From your own table", said())


if __name__ == "__main__":
    unittest.main()
