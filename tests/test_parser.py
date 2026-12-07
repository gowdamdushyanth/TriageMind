import unittest

from src.triage.parser import LogTriageParser


class TestIOCExtraction(unittest.TestCase):

    def test_executable_names_are_not_domains(self):
        text = "Process=powershell.exe ParentProcess=winword.exe"

        result = LogTriageParser.extract_iocs(text)

        self.assertEqual(result.domains, [])

    def test_legitimate_domain_is_extracted(self):
        text = "Connection to updates.example.com failed"

        result = LogTriageParser.extract_iocs(text)

        self.assertIn("updates.example.com", result.domains)

    def test_ipv4_address_is_extracted(self):
        text = "Failed password for root from 203.0.113.25"

        result = LogTriageParser.extract_iocs(text)

        self.assertIn("203.0.113.25", result.ipv4_addresses)

    def test_md5_and_sha256_are_extracted(self):
        text = (
            "MD5: d41d8cd98f00b204e9800998ecf8427e "
            "SHA256: "
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855"
        )

        result = LogTriageParser.extract_iocs(text)

        self.assertIn(
            "d41d8cd98f00b204e9800998ecf8427e",
            result.file_hashes,
        )

        self.assertIn(
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855",
            result.file_hashes,
        )


class TestOfflineAnalysis(unittest.TestCase):

    def test_malware_keywords_produce_critical_severity(self):
        report = LogTriageParser.analyze_offline(
            title="Malware Alert Test",
            category="Malware",
            log_source="Endpoint Detection",
            logs="Malware detected: suspicious payload; C2 beacon observed",
        )

        self.assertEqual(report.severity, "Critical")
        self.assertEqual(report.confidence_score, 0.75)

        technique_ids = {
            mapping["technique_id"]
            for mapping in report.mitre_mappings
        }

        self.assertIn("T1071", technique_ids)

    def test_report_preserves_original_logs(self):
        logs = "Failed password for root from 203.0.113.25"

        report = LogTriageParser.analyze_offline(
            title="SSH Authentication Test",
            category="Authentication",
            log_source="Linux Authentication Logs",
            logs=logs,
        )

        self.assertEqual(report.raw_logs, logs)
        self.assertTrue(report.incident_id.startswith("TM-"))
        self.assertTrue(report.is_demo_mode)

    def test_empty_logs_are_rejected(self):
        with self.assertRaises(ValueError):
            LogTriageParser.analyze_offline(
                title="Empty Log Test",
                category="Other",
                log_source="Other",
                logs="",
            )

    def test_unmatched_logs_produce_informational_report(self):
        report = LogTriageParser.analyze_offline(
            title="Routine Activity Test",
            category="Other",
            log_source="System Logs",
            logs=(
                "User logged in successfully. "
                "Application started normally."
            ),
        )

        self.assertEqual(report.severity, "Informational")
        self.assertEqual(report.confidence_score, 0.5)
        self.assertEqual(report.mitre_mappings, [])
        self.assertIn(
            "No configured rule matched the submitted log text.",
            report.observed_evidence,
        )

if __name__ == "__main__":
    unittest.main()