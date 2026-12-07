import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.ai.generation_trace import archive_generation_trace
from src.ai.gemini_response import (
    generate_with_bounded_retry,
    parse_and_validate_response,
)


LOGS = "2026-01-01 host=ws-01 process=powershell.exe user=alice"
RETRIEVED = {
    "T1059.001": {"id": "T1059.001", "name": "PowerShell", "description": "PowerShell"}
}


def valid_response():
    return {
        "severity": "Medium",
        "confidence_score": 0.7,
        "summary": "A PowerShell process was logged.",
        "observed_evidence": ["process=powershell.exe"],
        "ai_hypotheses": ["Possible script execution; verify context."],
        "mitre_mappings": [{
            "technique_id": "T1059.001",
            "technique_name": "PowerShell",
            "evidence": "process=powershell.exe",
            "confidence": 0.6,
        }],
        "recommended_actions": ["Review the process tree."],
        "limitations": ["A single event does not establish malicious activity."],
    }


class TestGeminiResponseValidation(unittest.TestCase):
    def parse(self, value):
        return parse_and_validate_response(
            json.dumps(value), logs=LOGS, retrieved_by_id=RETRIEVED
        )

    def test_valid_response_and_markdown_fence(self):
        text = "```json\n" + json.dumps(valid_response()) + "\n```"
        parsed = parse_and_validate_response(text, logs=LOGS, retrieved_by_id=RETRIEVED)
        self.assertEqual(parsed["severity"], "Medium")
        self.assertEqual(parsed["mitre_mappings"][0]["technique_id"], "T1059.001")

    def test_missing_fields_invalid_severity_and_out_of_range_scores_rejected(self):
        item = valid_response()
        del item["limitations"]
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            self.parse(item)
        item = valid_response()
        item["severity"] = "Urgent"
        with self.assertRaisesRegex(ValueError, "unsupported severity"):
            self.parse(item)
        item = valid_response()
        item["confidence_score"] = 1.1
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            self.parse(item)

    def test_fabricated_id_wrong_name_and_nonliteral_quote_rejected(self):
        item = valid_response()
        item["mitre_mappings"][0]["technique_id"] = "T9999"
        with self.assertRaisesRegex(ValueError, "outside the retrieved"):
            self.parse(item)
        item = valid_response()
        item["mitre_mappings"][0]["technique_name"] = "Command and Scripting Interpreter"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.parse(item)
        item = valid_response()
        item["mitre_mappings"][0]["evidence"] = "Process=powershell.exe"
        with self.assertRaisesRegex(ValueError, "exact log quote"):
            self.parse(item)

    def test_duplicate_mapping_ids_rejected(self):
        item = valid_response()
        item["mitre_mappings"].append(dict(item["mitre_mappings"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.parse(item)


class TestGeminiRetryAndArchive(unittest.TestCase):
    def test_retries_once_for_transient_error(self):
        class TemporaryError(Exception):
            status_code = 503

        class FakeModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise TemporaryError("temporarily unavailable")
                return SimpleNamespace(text="ok")

        models = FakeModels()
        waits = []
        result = generate_with_bounded_retry(
            models, model="test-model", contents="test", sleep=waits.append
        )
        self.assertEqual(result.text, "ok")
        self.assertEqual(models.calls, 2)
        self.assertEqual(waits, [0.5])

    def test_does_not_retry_permanent_error(self):
        class PermanentError(Exception):
            status_code = 400

        class FakeModels:
            calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                raise PermanentError("bad request")

        models = FakeModels()
        with self.assertRaises(PermanentError):
            generate_with_bounded_retry(
                models, model="test-model", contents="test", sleep=lambda _: None
            )
        self.assertEqual(models.calls, 1)

    def test_archive_is_local_unique_json_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            path = archive_generation_trace(
                {"validation_status": "accepted", "source_evidence": {"logs": "synthetic"}},
                folder,
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["trace_schema"], "triagemind_gemini_trace_v1")
            self.assertEqual(payload["source_evidence"]["logs"], "synthetic")
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
