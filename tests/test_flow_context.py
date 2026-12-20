"""Plain-language flow descriptions used as retrieval queries (no data files needed)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.pipeline.flow_context import (  # noqa: E402
    CATEGORY_DEFINITIONS,
    SERVICE_DEFINITIONS,
    STATE_DEFINITIONS,
    describe_attack_context,
    describe_flow,
)

FLOW = {"proto": "tcp", "service": "http", "state": "FIN", "dur": 0.000003, "spkts": 10, "dpkts": 1, "sbytes": 816,
        "dbytes": 1172, "trans_depth": 1, "ct_flw_http_mthd": 1, "response_body_len": 184, "is_ftp_login": 0,
        "ct_ftp_cmd": 0, "is_sm_ips_ports": 0, "ct_src_ltm": 1, "ct_dst_ltm": 4, "ct_dst_src_ltm": 2}


class TestDefinitions(unittest.TestCase):
    def test_definitions_are_the_ones_the_severity_reviewers_saw(self):
        import prepare_severity_review_pack_v2 as pack

        self.assertEqual(CATEGORY_DEFINITIONS, pack.CATEGORY_DEFINITIONS)
        self.assertEqual(STATE_DEFINITIONS, pack.STATE_DEFINITIONS)
        self.assertEqual(set(SERVICE_DEFINITIONS), set(pack.SERVICE_DEFINITIONS) - {"-"})
        for service, text in pack.SERVICE_DEFINITIONS.items():
            if service == "-":
                self.assertNotIn(service, SERVICE_DEFINITIONS)
                continue
            first = text.split(". ")[0]
            self.assertEqual(SERVICE_DEFINITIONS[service], first if first.endswith(".") else first + ".")


class TestDescriptions(unittest.TestCase):
    def test_full_description_copies_values_and_explains_terms(self):
        text = describe_flow(FLOW, "Exploits")
        self.assertTrue(text.startswith("Suspected Exploits attack: " + CATEGORY_DEFINITIONS["Exploits"]))
        for fragment in ("a TCP connection to the http service lasting 0.000003 seconds", "10 packets (816 bytes)",
                         "1 packet (1,172 bytes)", STATE_DEFINITIONS["FIN"], "Service: Web traffic.",
                         "1 request/response exchange, 184 bytes of content",
                         "1 came from the same source, 4 went to the same destination and 2 were between"):
            self.assertIn(fragment, text)

    def test_normal_adds_no_attack_sentence_and_unknown_category_is_refused(self):
        self.assertNotIn("Suspected", describe_flow(FLOW, "Normal"))
        self.assertNotIn("Suspected", describe_flow(FLOW, None))
        with self.assertRaises(ValueError):
            describe_flow(FLOW, "Phishing")
        with self.assertRaises(ValueError):
            describe_flow({k: v for k, v in FLOW.items() if k != "dur"}, "DoS")

    def test_short_context_keeps_type_service_and_activity_only(self):
        text = describe_attack_context(FLOW, "Exploits")
        self.assertIn("Suspected Exploits attack", text)
        self.assertIn("Service: Web traffic.", text)
        self.assertIn("HTTP requests were made", text)
        self.assertNotIn("packets", text)
        self.assertNotIn("Of the last 100 connections", text)

    def test_short_context_falls_back_when_nothing_distinguishes_the_flow(self):
        plain = {**FLOW, "service": "-", "trans_depth": 0, "ct_flw_http_mthd": 0}
        self.assertEqual(describe_attack_context(plain, "Normal"), describe_flow(plain, None))


if __name__ == "__main__":
    unittest.main()
