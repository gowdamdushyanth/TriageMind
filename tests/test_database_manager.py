import sqlite3
import tempfile
import unittest

import temporary_key  # noqa: F401  (a throw-away encryption key, never the user's own)
from pathlib import Path

from src.database.db_manager import DatabaseManager
from src.triage.models import ExtractedIOCs, TriageReport


def synthetic_report(identifier: str) -> TriageReport:
    return TriageReport(
        incident_id=identifier,
        title="Synthetic test only",
        category="Test",
        log_source="Fixture",
        severity="Informational",
        confidence_score=0.0,
        summary="Synthetic test record.",
        observed_evidence=[],
        ai_hypotheses=[],
        mitre_mappings=[],
        recommended_actions=[],
        limitations=["Synthetic fixture; not research data."],
        raw_logs="synthetic",
        iocs=ExtractedIOCs(),
    )


class TestDatabaseManagerTemporaryDatabase(unittest.TestCase):
    def test_save_and_read_use_temporary_database(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = DatabaseManager(Path(folder) / "test.sqlite3")
            self.assertTrue(manager.save_incident(synthetic_report("SYNTH-1")))
            saved = manager.get_incident_by_id("SYNTH-1")
            self.assertEqual(saved["summary"], "Synthetic test record.")
            self.assertEqual(saved["raw_logs"], "synthetic")

    def test_connection_context_closes_connection_after_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = DatabaseManager(Path(folder) / "test.sqlite3")
            with manager._connection() as active:
                self.assertEqual(active.execute("SELECT 1").fetchone()[0], 1)
                connection = active
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")


if __name__ == "__main__":
    unittest.main()
