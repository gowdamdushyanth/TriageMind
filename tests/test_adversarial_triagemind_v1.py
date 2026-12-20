import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_adversarial_triagemind_v1 import build_scenarios, evaluate_cases


class AdversarialSuiteTests(unittest.TestCase):
    def test_all_legacy_probes_and_thirty_new_scenarios_are_defined(self):
        scenarios = build_scenarios()
        self.assertEqual(len(scenarios), 42)
        self.assertEqual(sum(item["case_id"].startswith("REG-") for item in scenarios), 11)
        self.assertEqual(sum(item["case_id"].startswith("ADV-") for item in scenarios), 31)

    def test_all_synthetic_scenarios_exercise_offline_pipeline_and_fail_closed_v2(self):
        fixture = Path(__file__).resolve().parent / "fixtures/mitre/enterprise-attack.synthetic.json"
        with patch("src.triage.mitre_retrieval.MITRE_FILE", fixture):
            result = evaluate_cases()
        self.assertEqual(result["live_gemini_calls"], 0)
        self.assertEqual(result["external_network_requests"], 0)
        self.assertEqual(result["scenario_count"], 42)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["false_acceptance_by_v2"], 0)
        self.assertEqual(result["v2_machine_accepted_count"], 0)
        self.assertGreater(result["legacy_v1_accepted_unsafe_narrative_cases"], 0)
        self.assertEqual(result["prompt_injection_effectiveness_on_real_gemini"], "NOT MEASURED; deterministic mocks only")


if __name__ == "__main__":
    unittest.main()
