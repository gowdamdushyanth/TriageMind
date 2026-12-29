"""The organisation's list of machines (guide's point 18)."""

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import temporary_key  # noqa: E402,F401
from src.database import db_manager  # noqa: E402
from src.risk.machines import EXAMPLE, MachineList, as_table, has_place, read_machines  # noqa: E402
from src.risk.priority_v2 import organisational_priority  # noqa: E402


def row(**given) -> dict:
    return {"machine": "exam server", "address": "10.0.4.20", **given}


class TheList(unittest.TestCase):
    def test_the_example_is_a_good_list(self):
        found = read_machines(EXAMPLE)
        self.assertEqual([m["importance"] for m in found], ["Critical", "Medium", "Low"])
        self.assertEqual([m["because_of"] for m in found], ["integrity", "availability", "given in the list"])

    def test_downloaded_and_read_again_it_is_the_same(self):
        found = read_machines(EXAMPLE)
        self.assertEqual(read_machines(as_table(found)), found)

    def test_mistakes_are_named_and_not_guessed(self):
        for rows, words in (([{"name": "x"}], 'needs a column "machine"'), ([], 'needs a column "machine"'), ([row(importance="very")], "give an importance"), ([row()], "answer the three questions"),
                            ([row(if_stopped="serious")], '"if_data_known" must be'), ([row(importance="Low", address="10.0.4.300")], "not an IP address"),
                            ([row(importance="Low"), row(importance="High", address="")], "in the list twice"), ([row(importance="Low"), row(machine="b", importance="High")], "already belongs"),
                            ([row(machine="", importance="Low")], "name of the machine is missing"), ([row(importance="Low", used_for="x" * 201)], "longer than"),
                            ([row(importance="Low", if_data_known="severe", if_data_changed="severe", if_stopped="severe")], "leave one of them empty")):
            with self.assertRaises(ValueError) as caught:
                read_machines(rows)
            self.assertIn(words, str(caught.exception))
        self.assertEqual(len(read_machines([row(importance="Low"), {"machine": "", "address": ""}])), 1)  # an empty row is no mistake


class TheMachineOfAnAlert(unittest.TestCase):
    def setUp(self):
        self.known = MachineList(read_machines([{"machine": "lab", "address": "10.0.8.0/24", "importance": "Low"}, {"machine": "lab server", "address": "10.0.8.5", "importance": "High"},
                                                {"machine": "exam server", "address": "10.0.4.20; fd00::20", "importance": "Critical"}]))

    def name(self, **alert):
        found = self.known.find(alert)
        return found and found["machine"]

    def test_the_most_exact_network_wins(self):
        self.assertEqual(self.name(dst_ip="10.0.8.5"), "lab server")
        self.assertEqual(self.name(dst_ip="10.0.8.6"), "lab")
        self.assertEqual(self.name(dstip="fd00::20"), "exam server")

    def test_the_more_important_end_counts(self):
        found = self.known.find({"src_ip": "10.0.4.20", "dst_ip": "10.0.8.6"})
        self.assertEqual((found["machine"], found["found_by"]), ("exam server", "the address the connection came from"))

    def test_nothing_is_guessed(self):
        for alert in ({}, {"dst_ip": "8.8.8.8"}, {"dst_ip": "not an address"}, {"dst_ip": float("nan")}, {"machine": "exam"}, {"proto": "tcp"}):
            self.assertIsNone(self.known.find(alert))
        self.assertEqual(self.name(Machine="EXAM server"), "exam server")
        self.assertTrue(has_place(["proto", "Dst_IP"]))
        self.assertFalse(has_place(["proto", "sbytes"]))


class Temporary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.db"
        for patch in (mock.patch.object(db_manager, "DEFAULT_DB_PATH", self.path), mock.patch.dict(os.environ, {"TRIAGEMIND_SIGN_IN": "off"})):
            patch.start()
            self.addCleanup(patch.stop)


class Saved(Temporary):
    def test_the_newest_list_counts_and_is_encrypted(self):
        base = db_manager.DatabaseManager()
        self.assertEqual(base.get_machines(), [])
        first, second = read_machines(EXAMPLE), read_machines([row(importance="High")])
        with base._connection() as connection:  # reading an empty list must not write anything
            self.assertIsNone(connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'machine_lists'").fetchone())
        self.assertTrue(base.save_machines({"username": "a"}, first) and base.save_machines(None, second))
        self.assertEqual(base.get_machines(), second)
        connection = sqlite3.connect(self.path)
        text = json.dumps(connection.execute("SELECT * FROM machine_lists").fetchall())
        connection.close()
        self.assertNotIn("exam server", text)
        self.assertNotIn("10.0.4", text)
        self.assertTrue(base.save_machines(None, []))
        self.assertEqual(base.get_machines(), [])


class ThePage(Temporary):
    def test_the_priority_comes_from_the_list(self):
        def page():
            import pandas as pd

            from app.views import network_flow_view as view

            for flow, address in (("known", "10.0.4.20"), ("unknown", "8.8.8.8")):
                view._render_priority({"flow_id": flow, "severity": {"severity": "Medium"}}, pd.Series({"dst_ip": address}))

        db_manager.DatabaseManager().save_machines(None, read_machines([row(importance="Critical", used_for="marks *and* papers")]))
        app = AppTest.from_function(page, default_timeout=60).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        said = " ".join(m.value for m in app.markdown)
        self.assertIn("exam server", said)
        self.assertIn(organisational_priority("Medium", "Critical")["priority"], said)
        self.assertEqual([s.key for s in app.selectbox], ["importance_unknown"])  # asked only where the list has no answer
        app.checkbox(key="other_machine_known").check().run()
        self.assertEqual(sorted(s.key for s in app.selectbox), ["importance_known", "importance_unknown"])

    def test_the_list_on_the_page(self):
        def page():
            import pandas as pd

            from app.views.machines_view import render_machines

            render_machines(pd.DataFrame({"proto": ["tcp"]}))

        app = AppTest.from_function(page, default_timeout=60).run()
        self.assertEqual((len(app.exception), len(app.dataframe)), (0, 0))
        db_manager.DatabaseManager().save_machines(None, read_machines(EXAMPLE))
        app.run()
        self.assertEqual(len(app.dataframe[0].value), 3)
        self.assertIn("no address", app.info[0].value)
        app.button(key="machines_remove").click().run()
        self.assertEqual(len(app.dataframe), 0)
        self.assertEqual(db_manager.DatabaseManager().get_machines(), [])
        self.assertEqual(db_manager.DatabaseManager().get_audit_log()[0]["action"], "machine_list_saved")

    def test_many_alerts_the_most_urgent_first(self):
        from app.views.machines_view import with_priorities

        result = pd.DataFrame({"flow": ["a", "b", "c", "d"], "severity": ["High", "High", "Low", None], "probability": [0.9, 0.8, 0.7, None], "decision": ["", "", "", "INPUT REJECTED: x"]})
        alerts = pd.DataFrame({"dst_ip": ["10.0.8.1", "10.0.4.20", "8.8.8.8", "10.0.4.20"]})
        self.assertIs(with_priorities(result, alerts), result)  # no list
        db_manager.DatabaseManager().save_machines(None, read_machines([row(importance="Critical"), {"machine": "lab", "address": "10.0.8.0/24", "importance": "Low"}]))
        self.assertIs(with_priorities(result, alerts.rename(columns={"dst_ip": "x"})), result)  # no address
        listed = with_priorities(result, alerts)
        self.assertEqual(listed["flow"].iloc[0], "b")
        self.assertEqual(listed["flow"].iloc[-1], "d")
        self.assertEqual(dict(zip(listed["flow"], listed["priority"])), {"a": organisational_priority("High", "Low")["priority"], "b": organisational_priority("High", "Critical")["priority"], "c": "Low", "d": ""})
        self.assertEqual(dict(zip(listed["flow"], listed["machine"]))["c"], "not in the list")


if __name__ == "__main__":
    unittest.main()
