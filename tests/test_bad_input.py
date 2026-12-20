"""Unusual input: negated log lines, forms of PowerShell, file names, huge numbers and changed model files."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib

from src.model_file import file_sha256, load_recorded_model
from src.pipeline.flow_triage import ABSTENTION_MESSAGE, FlowInputError, FlowTriagePipeline
from src.risk.risk_assessment import assess_risk_components
from src.triage.parser import LogTriageParser


def severity(logs):
    report = LogTriageParser.analyze_offline(title="t", category="Other", log_source="Other", logs=logs)
    return report.severity, [m["technique_id"] for m in report.mitre_mappings]


class KeywordRules(unittest.TestCase):
    def test_denied_events_raise_nothing(self):
        for logs in ("Scan finished: no malware detected", "0 failed logins today", "Backup done without new malware detected", "No ransomware was found"):
            self.assertEqual(severity(logs), ("Informational", []), logs)

    def test_a_real_event_next_to_a_denied_one_still_counts(self):
        self.assertEqual(severity("host A: no malware detected\nhost B: malware detected")[0], "Critical")
        self.assertEqual(severity("Failed password for root from 203.0.113.25 port 0 failed password")[0], "Medium")

    def test_forms_of_encoded_powershell(self):
        for logs in ("powershell -enc AAAA", "PowerShell.exe -EncodedCommand AAAA", "powershell.exe  -NoProfile -W Hidden -ec AAAA", '"C:\\x\\powershell.exe" -enc AAAA'):
            self.assertEqual(severity(logs)[0], "High", logs)
        self.assertEqual(severity("powershell.exe -ExecutionPolicy Restricted -File report.ps1")[0], "Informational")

    def test_risk_proxy_ignores_denied_malware(self):
        def score(logs):
            return assess_risk_components(logs=logs, severity="Low", confidence=0.5, category="Other", category_criticality=0.5).components.attack_probability

        self.assertLess(score("no malware detected"), score("malware detected"))


class Indicators(unittest.TestCase):
    def test_files_and_mail_names_are_not_domains(self):
        found = LogTriageParser.extract_iocs("report.pdf setup.zip b.tmp index.php user.name@mail.example.org evil.example.com")
        self.assertEqual(found.domains, ["evil.example.com", "mail.example.org"])

    def test_sha1_is_found_once(self):
        self.assertEqual(LogTriageParser.extract_iocs("a" * 40 + " " + "b" * 64).file_hashes, ["a" * 40, "b" * 64])


class FlowInput(unittest.TestCase):
    def setUp(self):
        self.stub = SimpleNamespace(feature_names=["proto", "state", "sload"], categorical={"proto", "state"})

    def test_huge_number_is_refused_with_a_reason(self):
        with self.assertRaisesRegex(FlowInputError, "sload is too large"):
            FlowTriagePipeline.validate_row(self.stub, {"proto": "tcp", "state": "FIN", "sload": 1e39})

    def test_capital_protocol_is_the_same_protocol(self):
        frame = FlowTriagePipeline.validate_row(self.stub, {"proto": "TCP", "state": "FIN", "sload": 1.0})
        self.assertEqual((frame["proto"][0], frame["state"][0]), ("tcp", "FIN"))

    def test_mapping_confidence_that_is_not_a_number_goes_to_an_analyst(self):
        stub = SimpleNamespace(tau_classifier=0.5, mapping_estimator=SimpleNamespace(tau_map=0.4))
        outcome, _, selected = FlowTriagePipeline._decide(stub, "Exploits", 0.9, [{"id": "T1190", "name": "x"}], math.nan)
        self.assertEqual((outcome, selected), (ABSTENTION_MESSAGE, None))


class ModelFile(unittest.TestCase):
    def test_only_the_recorded_file_is_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump({"a": 1}, path)
            metadata = json.loads(json.dumps({"artifact_sha256": file_sha256(path)}))
            self.assertEqual(load_recorded_model(path, metadata), {"a": 1})
            with self.assertRaisesRegex(ValueError, "No SHA-256"):
                load_recorded_model(path, {})
            joblib.dump({"a": 2}, path)
            with self.assertRaisesRegex(ValueError, "not the recorded one"):
                load_recorded_model(path, metadata)


if __name__ == "__main__":
    unittest.main()
