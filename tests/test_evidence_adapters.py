import csv
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_severity_review_pack import _write_adjudication_template
from src.evidence.vcdb import make_vcdb_packet, vcdb_candidate
from src.evidence.witfoo import make_witfoo_packet, witfoo_candidate


class EvidenceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.vcdb_record = {
            "incident_id": "PUBLIC-INCIDENT-001",
            "summary": "A public source reported unauthorized access and a limited data disclosure.",
            "reference": "https://example.invalid/report/1",
            "action": {"hacking": {"variety": ["SQL injection"], "notes": "private note omitted"}},
            "attribute": {"confidentiality": {"data_disclosure": "confirmed"}},
            "timeline": {"incident": {"year": 2024}},
            "victim": {"industry": "healthcare", "victim_id": "V-1"},
            "plus": {"analysis_status": "Reviewed", "analyst_notes": "Reviewed source record."},
        }

    def test_vcdb_candidate_uses_source_completeness_not_severity(self):
        self.assertTrue(vcdb_candidate(self.vcdb_record))
        self.assertFalse(
            vcdb_candidate(
                {
                    **self.vcdb_record,
                    "plus": {"analysis_status": "Finalized", "analyst_notes": "Encoded by AI"},
                }
            )
        )

    def test_vcdb_packet_preserves_source_pointers_and_no_severity_label(self):
        packet = make_vcdb_packet(self.vcdb_record, "VCDB/data/json/validated/PUBLIC-INCIDENT-001.json")
        data = packet.to_dict()
        self.assertEqual(packet.record_granularity, "incident")
        self.assertTrue(any(item.source_pointer == "/summary" for item in packet.evidence_items))
        self.assertTrue(any("/attribute/confidentiality/data_disclosure" in item.source_pointer for item in packet.evidence_items))
        self.assertNotIn("severity", data)
        self.assertFalse(any("private note omitted" in item.text for item in packet.evidence_items))

    def test_witfoo_packet_uses_telemetry_and_omits_automated_labels(self):
        incident_id = "00000000-0000-0000-0000-000000000001"
        rows = [
            {
                "incident_id": incident_id,
                "timestamp": 1722000000.0,
                "artifact_id": "artifact-1",
                "message_type": "authentication",
                "stream_name": "test-stream",
                "action": "login",
                "message_sanitized": "sanitized event A",
                "severity": "critical",
                "label_binary": "malicious",
                "suspicion_score": 0.99,
            },
            {
                "incident_id": incident_id,
                "timestamp": 1722000001.0,
                "artifact_id": "artifact-2",
                "message_type": "process",
                "stream_name": "test-stream",
                "action": "execution",
                "message_sanitized": "sanitized event B",
            },
        ]
        self.assertTrue(witfoo_candidate(incident_id, rows))
        packet = make_witfoo_packet(incident_id, rows)
        serialized = str(packet.to_dict()).lower()
        evidence_text = " ".join(item.text.lower() for item in packet.evidence_items)
        self.assertIn("sanitized event a", serialized)
        self.assertNotIn("malicious", evidence_text)
        self.assertNotIn("0.99", evidence_text)
        self.assertNotIn("critical", evidence_text)
        self.assertNotIn("'severity':", serialized)

    def test_blank_adjudication_template_starts_pending_not_unresolved(self):
        packet = make_vcdb_packet(self.vcdb_record, "VCDB/data/json/validated/PUBLIC-INCIDENT-001.json")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "adjudication.csv"
            _write_adjudication_template(path, [packet])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(row["adjudication_status"], "PENDING")
        self.assertEqual(row["adjudicator_final_severity"], "")
        self.assertEqual(row["adjudication_explanation"], "")


if __name__ == "__main__":
    unittest.main()

