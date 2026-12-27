"""The analyst's own decision: a reason before closing an alert that TriageMind calls an attack, saved encrypted next to TriageMind's answer."""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_accepted_techniques_v1 import accepted_lists  # noqa: E402
from evaluate_second_look_v1 import count  # noqa: E402
from src.database.db_manager import DatabaseManager  # noqa: E402
from src.risk.second_look import needs_reason, problem  # noqa: E402

DECISION = {"input_sha256": "a" * 64, "flow_id": "7", "tm_category": "Exploits", "tm_probability": 0.9, "tm_severity": "High",
            "tm_decision": "Human Analyst Review Required", "analyst_says": "normal", "action": "close", "reason": "nightly backup job"}


class SecondLook(unittest.TestCase):
    def test_only_closing_an_attack_needs_a_reason(self):
        self.assertTrue(needs_reason("close", "Exploits"))
        self.assertFalse(needs_reason("escalate", "Exploits"))
        self.assertFalse(needs_reason("close", "Normal"))
        self.assertIn("Write in a few words", problem("normal", "close", "  ok       ok   ", "Exploits"))
        self.assertIsNone(problem("normal", "close", "known backup server", "Exploits"))
        self.assertIsNone(problem("attack", "escalate", "", "Exploits"))
        self.assertIn("both questions", problem(None, "close", "known backup server", "Exploits"))

    def test_the_count_in_the_study(self):
        table = pd.DataFrame({"condition": ["with"] * 4 + ["alone"], "action": ["close", "close", "escalate", "close", "close"],
                              "tm_category": ["DoS", "Normal", "DoS", "DoS", "DoS"], "dataset_label": [1, 1, 1, 0, 1]})
        self.assertEqual(count(table), {"answers": 4, "closed": 3, "asked": 2, "attacks_closed": 2, "attacks_closed_asked": 1, "normal_closed": 1, "normal_closed_asked": 1})

    def test_accepted_lists_need_enough_alerts_and_acceptances(self):
        predicted = {"a": "DoS", "b": "DoS", "c": "DoS", "d": "Worms"}
        lists = accepted_lists(predicted, {"a": {"T1", "T2"}, "b": {"T1"}, "c": set(), "d": {"T1"}}, {"T1": "one", "T2": "two"})
        self.assertEqual(lists, {"DoS": {"alerts": 3, "techniques": [{"technique_id": "T1", "name": "one", "accepted": 2}]}})


class Storage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.db"
        patcher = mock.patch.dict(os.environ, {"TRIAGEMIND_DB_KEY_FILE": str(Path(folder.name) / "db.key")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.database = DatabaseManager(self.path)

    def test_a_decision_is_added_encrypted_and_read_back(self):
        self.assertTrue(self.database.save_flow_decision({"username": "ana"}, DECISION))
        self.assertTrue(self.database.save_flow_decision({"username": "ben"}, {**DECISION, "action": "escalate", "reason": ""}))
        rows = self.database.get_flow_decisions("a" * 64)
        self.assertEqual([(r["username"], r["action"], r["reason"]) for r in rows], [("ben", "escalate", ""), ("ana", "close", "nightly backup job")])
        self.assertEqual(self.database.get_flow_decisions("b" * 64), [])
        connection = sqlite3.connect(self.path)
        stored = connection.execute("SELECT reason FROM flow_decisions").fetchall()
        connection.close()
        self.assertTrue(all(r[0].startswith("enc1:") for r in stored))

    def test_an_incomplete_decision_is_refused(self):
        with self.assertRaises(ValueError):
            self.database.save_flow_decision({}, {"action": "close"})


if __name__ == "__main__":
    unittest.main()
