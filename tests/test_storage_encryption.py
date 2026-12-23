"""Saved incidents are encrypted at rest (src/security/storage_crypto.py, point 54 of the guide's review)."""

import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import temporary_key  # noqa: F401  (a throw-away key for every test here)
from cryptography.fernet import Fernet

from src.database.db_manager import ENCRYPTED_FIELDS, DatabaseManager
from src.security import storage_crypto
from src.triage.models import ExtractedIOCs, TriageReport

ROOT = Path(__file__).resolve().parents[1]
SECRET = "Failed password for admin from 203.0.113.77 port 4242 ssh2"


def report(incident_id="INC-ENC-1"):
    iocs = ExtractedIOCs(ipv4_addresses=["203.0.113.77"])
    return TriageReport(incident_id=incident_id, title="SSH brute force on host-17", category="Authentication", log_source="Linux auth",
                        severity="High", confidence_score=0.7, summary=f"Summary mentions {SECRET}", observed_evidence=["LOG-L000001"],
                        ai_hypotheses=["guessing"], mitre_mappings=[{"technique_id": "T1110"}], recommended_actions=["lock account"],
                        limitations=["test"], raw_logs=SECRET, iocs=iocs, created_at="2026-12-23T00:00:00+00:00", is_demo_mode=True)


class TestEncryptionAtRest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.database = Path(self.folder.name) / "t.db"
        self.key = Path(self.folder.name) / "key"
        self.environment = mock.patch.dict(os.environ, {"TRIAGEMIND_DB_KEY_FILE": str(self.key)})
        self.environment.start()
        os.environ.pop("TRIAGEMIND_DB_KEY", None)

    def tearDown(self):
        self.environment.stop()
        self.folder.cleanup()

    def raw(self):
        with closing(sqlite3.connect(self.database)) as connection:
            connection.row_factory = sqlite3.Row
            return dict(connection.execute("SELECT * FROM incidents").fetchone())

    def insert_plain(self, summary, logs, iocs):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("INSERT INTO incidents VALUES (?, ?, 'c', 'l', 'Low', 0.5, ?, '[]', '[]', '[]', '[]', '[]', ?, ?, 't', 0)",
                               ("OLD-1", "old title", summary, logs, iocs))

    def test_saved_text_is_encrypted_and_reads_back_the_same(self):
        manager = DatabaseManager(self.database)
        self.assertTrue(manager.save_incident(report()))
        stored = self.raw()
        for field in ENCRYPTED_FIELDS:
            self.assertTrue(stored[field].startswith("enc1:"), field)
        self.assertNotIn(b"203.0.113.77", self.database.read_bytes())
        self.assertNotIn(b"host-17", self.database.read_bytes())
        self.assertEqual(stored["severity"], "High")  # the list can be sorted without the key
        incident = manager.get_incident_by_id("INC-ENC-1")
        self.assertEqual(incident["raw_logs"], SECRET)
        self.assertEqual(incident["title"], "SSH brute force on host-17")
        self.assertEqual(incident["mitre_mappings"], [{"technique_id": "T1110"}])
        self.assertIn("203.0.113.77", incident["iocs"]["ipv4_addresses"])

    def test_wrong_key_or_changed_record_is_refused_not_misread(self):
        manager = DatabaseManager(self.database)
        manager.save_incident(report())
        self.key.write_bytes(Fernet.generate_key())
        self.assertEqual(manager.get_all_incidents(), [])
        self.assertIsNone(manager.get_incident_by_id("INC-ENC-1"))
        with self.assertRaisesRegex(ValueError, "wrong key"):
            storage_crypto.decrypt(self.raw()["summary"])

    def test_missing_key_is_reported(self):
        DatabaseManager(self.database).save_incident(report())
        self.key.unlink()
        with self.assertRaisesRegex(ValueError, "no key"):
            storage_crypto.decrypt(self.raw()["summary"])

    def test_key_from_the_environment_and_key_file_never_overwritten(self):
        with mock.patch.dict(os.environ, {"TRIAGEMIND_DB_KEY": Fernet.generate_key().decode()}):
            DatabaseManager(self.database).save_incident(report())
            self.assertFalse(self.key.exists())
            self.assertEqual(DatabaseManager(self.database).get_incident_by_id("INC-ENC-1")["raw_logs"], SECRET)
        storage_crypto.encrypt("a")
        first = self.key.read_bytes()
        storage_crypto.encrypt("b")
        self.assertEqual(self.key.read_bytes(), first)

    def test_rows_saved_before_encryption_are_still_read_without_a_key(self):
        manager = DatabaseManager(self.database)
        self.insert_plain("old summary", "old logs", '{"ipv4_addresses": []}')
        self.assertEqual(manager.get_incident_by_id("OLD-1")["summary"], "old summary")
        self.assertFalse(self.key.exists())

    def test_migration_encrypts_old_rows_removes_the_plain_text_and_can_be_undone(self):
        manager = DatabaseManager(self.database)
        self.insert_plain(f"old {SECRET}", SECRET, '{"ipv4_addresses": ["203.0.113.77"]}')
        before = manager.get_incident_by_id("OLD-1")
        environment = {**os.environ, "TRIAGEMIND_DB_KEY_FILE": str(self.key), "PYTHONIOENCODING": "utf-8"}
        script = [sys.executable, str(ROOT / "scripts/encrypt_saved_incidents_v1.py"), "--database", str(self.database)]
        out = subprocess.run(script, capture_output=True, text=True, env=environment, cwd=ROOT, stdin=subprocess.DEVNULL, check=True).stdout
        self.assertIn("1 of 1 incidents changed", out)
        self.assertNotIn(b"203.0.113.77", self.database.read_bytes())
        self.assertEqual(manager.get_incident_by_id("OLD-1"), before)
        again = subprocess.run(script, capture_output=True, text=True, env=environment, cwd=ROOT, stdin=subprocess.DEVNULL, check=True).stdout
        self.assertIn("0 of 1 incidents changed", again)
        subprocess.run(script + ["--decrypt"], capture_output=True, text=True, env=environment, cwd=ROOT, stdin=subprocess.DEVNULL, check=True)
        self.assertEqual(self.raw()["raw_logs"], SECRET)
        self.assertEqual(manager.get_incident_by_id("OLD-1"), before)


if __name__ == "__main__":
    unittest.main()
