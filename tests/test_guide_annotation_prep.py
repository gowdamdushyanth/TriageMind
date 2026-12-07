import csv
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_guide_severity_sample import build_annotation_pack
from scripts.prepare_synopsis_guide_alert_review import _aggregate_selected_incidents, _evidence_items


class TestGuideAnnotationPreparation(unittest.TestCase):
    def test_pack_samples_incidents_and_excludes_existing_labels(self):
        fields = [
            "OrgId",
            "IncidentId",
            "AlertId",
            "AlertTitle",
            "Category",
            "EntityType",
            "EvidenceRole",
            "Roles",
            "ThreatFamily",
            "OSFamily",
            "ResourceType",
            "IncidentGrade",
            "Severity",
            "ActionGrouped",
            "LastVerdict",
            "SuspicionLevel",
            "MitreTechniques",
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "GUIDE_train.csv"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for incident in range(205):
                    for alert in range(2):
                        writer.writerow(
                            {
                                "OrgId": f"org-{incident % 3}",
                                "IncidentId": f"incident-{incident}",
                                "AlertId": f"alert-{incident}-{alert}",
                                "AlertTitle": "Suspicious process event",
                                "Category": "Execution",
                                "EntityType": "Process",
                                "EvidenceRole": "Related",
                                "Roles": "Source",
                                "ThreatFamily": "",
                                "OSFamily": "Windows",
                                "ResourceType": "Endpoint",
                                "IncidentGrade": "TruePositive",
                                "Severity": "Critical",
                                "ActionGrouped": "Contain",
                                "LastVerdict": "Malicious",
                                "SuspicionLevel": "High",
                                "MitreTechniques": "T1059",
                            }
                        )

            pack = root / "annotation.csv"
            key = root / "private" / "sample_key.csv"
            manifest = build_annotation_pack(
                source=source,
                sample_size=200,
                seed=42,
                pack_path=pack,
                key_path=key,
            )

            with pack.open("r", encoding="utf-8", newline="") as file:
                pack_rows = list(csv.DictReader(file))
            with key.open("r", encoding="utf-8", newline="") as file:
                key_rows = list(csv.DictReader(file))

        self.assertEqual(len(pack_rows), 200)
        self.assertEqual(len(key_rows), 200)
        self.assertEqual(manifest["unique_incidents_seen"], 205)
        self.assertIn("Suspicious process event", pack_rows[0]["deidentified_evidence_summary"])
        self.assertNotIn("TruePositive", pack_rows[0]["deidentified_evidence_summary"])
        self.assertNotIn("Critical", pack_rows[0]["deidentified_evidence_summary"])
        self.assertNotIn("T1059", pack_rows[0]["deidentified_evidence_summary"])

    def test_synopsis_pack_selects_one_earliest_alert_and_withholds_labels(self):
        fields = [
            "OrgId", "IncidentId", "AlertId", "Timestamp", "AlertTitle", "DetectorId",
            "EntityType", "EvidenceRole", "Roles", "OSFamily", "ResourceType",
            "Category", "IncidentGrade", "ThreatFamily", "MitreTechniques", "SuspicionLevel",
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "guide.csv"
            rows = [
                {"OrgId": "org-1", "IncidentId": "incident-1", "AlertId": "alert-late", "Timestamp": "200", "AlertTitle": "code-2", "DetectorId": "det-2", "EntityType": "Device", "EvidenceRole": "Related", "Roles": "Source", "OSFamily": "Windows", "ResourceType": "Endpoint", "Category": "Execution", "IncidentGrade": "TruePositive", "ThreatFamily": "family", "MitreTechniques": "T1059", "SuspicionLevel": "High"},
                {"OrgId": "org-1", "IncidentId": "incident-1", "AlertId": "alert-early", "Timestamp": "100", "AlertTitle": "code-1", "DetectorId": "det-1", "EntityType": "Account", "EvidenceRole": "Impacted", "Roles": "Target", "OSFamily": "Windows", "ResourceType": "Endpoint", "Category": "Execution", "IncidentGrade": "TruePositive", "ThreatFamily": "family", "MitreTechniques": "T1059", "SuspicionLevel": "High"},
            ]
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            key = {("org-1", "incident-1"): {"incident_sample_id": "GUIDE-0001"}}
            cases = _aggregate_selected_incidents(source, key)
            evidence = _evidence_items("GUIDE-0001", cases["GUIDE-0001"], 2)

        self.assertEqual(cases["GUIDE-0001"]["selected_alert_id"], "alert-early")
        serialized = " ".join(item["evidence_text"] for item in evidence)
        self.assertIn("code-1", serialized)
        self.assertNotIn("TruePositive", serialized)
        self.assertNotIn("T1059", serialized)
        self.assertNotIn("family", serialized)


if __name__ == "__main__":
    unittest.main()
