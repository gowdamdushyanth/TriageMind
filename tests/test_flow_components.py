import json
import math
import unittest
from pathlib import Path

import pandas as pd

from src.risk.flow_components import (
    ALL_COMPONENT_FEATURES,
    FlowRiskScorer,
    fit_bounds,
    load_flow_risk_config,
    normalise,
)
from src.risk.risk_model import severity_band

BOUNDS = {name: 10.0 for name in ALL_COMPONENT_FEATURES}
CLASSES = ["Normal", "Reconnaissance", "Analysis", "Fuzzers", "Generic", "DoS", "Exploits", "Backdoor", "Shellcode", "Worms"]


def probs(**kw):
    base = {c: 0.0 for c in CLASSES}
    base.update(kw)
    return base


def flow(value=0.0):
    return {name: value for name in ALL_COMPONENT_FEATURES}


class TestFlowRiskConfig(unittest.TestCase):
    def test_shipped_config_is_valid_and_marked_provisional(self):
        config = load_flow_risk_config()
        self.assertAlmostEqual(sum(config["weights"][k] for k in ("P_A", "C_A", "E_X", "I_P", "T_I")), 1.0)
        self.assertIn("PROVISIONAL", config["status"])
        self.assertIn("PROVISIONAL", config["category_criticality"]["status"])
        self.assertEqual(config["category_criticality"]["values"]["Normal"], 0.0)

    def test_strict_mode_refuses_provisional_configuration(self):
        config = load_flow_risk_config()
        config["strict_mode"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "Strict mode"):
            FlowRiskScorer(BOUNDS, config)


class TestFittedRiskConfig(unittest.TestCase):
    """configs/flow_risk_v2.json must hold exactly the fit of the run it names."""

    ROOT = Path(__file__).resolve().parents[1]

    def load(self):
        return load_flow_risk_config(self.ROOT / "configs/flow_risk_v2.json")

    def test_pipeline_v2_uses_the_fitted_configuration(self):
        pipeline = json.loads((self.ROOT / "configs/flow_pipeline_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(pipeline["artifacts"]["risk_config"], "configs/flow_risk_v2.json")

    def test_weights_and_cut_offs_are_those_of_the_named_run(self):
        config = self.load()
        summary = json.loads((self.ROOT / config["fitted_from"]["summary"]).read_text(encoding="utf-8"))
        decision = summary["decision"]
        self.assertEqual(config["fitted_from"]["adopted"], decision["adopted"])
        final = decision["fit_on_all_agreed_cases"]
        for name in ("P_A", "C_A", "E_X", "I_P", "T_I"):
            self.assertEqual(config["weights"][name], final["weights"][name])
        cut_offs = [config["severity_thresholds"][k] for k in ("low_medium", "medium_high", "high_critical")]
        self.assertEqual(cut_offs, final["thresholds"])

    def test_untested_parts_stay_provisional_and_the_table_is_unchanged(self):
        config = self.load()
        scorer = FlowRiskScorer(BOUNDS, config)
        self.assertEqual(scorer.provisional_reasons, ["severity_thresholds", "category_criticality"])
        self.assertNotIn("NOT VALIDATED", scorer.validation_status)
        self.assertEqual(config["category_criticality"]["values"], load_flow_risk_config()["category_criticality"]["values"])
        self.assertEqual(config["components"], load_flow_risk_config()["components"])


class TestAdoptedCandidate(unittest.TestCase):
    """configs/flow_risk_v3.json must be the frozen candidate, unchanged, and must count traffic in both directions."""

    ROOT = Path(__file__).resolve().parents[1]

    def setUp(self):
        self.config = load_flow_risk_config(self.ROOT / "configs/flow_risk_v3.json")

    def test_it_is_the_frozen_candidate(self):
        candidate = json.loads((self.ROOT / "configs/flow_risk_v3_candidate.json").read_text(encoding="utf-8"))
        for name in ("P_A", "C_A", "E_X", "I_P", "T_I"):
            self.assertEqual(self.config["weights"][name], candidate["weights"][name])
        for name in ("low_medium", "medium_high", "high_critical"):
            self.assertEqual(self.config["severity_thresholds"][name], candidate["severity_thresholds"][name])
        for name in ("t_i_features", "extra_bounds_training_only"):
            self.assertEqual(self.config[name], candidate[name])

    def test_returned_traffic_raises_the_score(self):
        scorer = FlowRiskScorer(BOUNDS, self.config)
        quiet = {**flow(0), "dload": 0, "dpkts": 0, "dbytes": 0}
        self.assertAlmostEqual(scorer.assess(quiet, probs(Normal=1.0)).components["T_I"], 0.0)
        loud = {**quiet, "dbytes": 1e12}
        result = scorer.assess(loud, probs(Normal=1.0))
        self.assertAlmostEqual(result.components["T_I"], 1 / 8)
        self.assertAlmostEqual(result.score, 0.6 / 8)

    def test_a_missing_bound_is_refused(self):
        config = {**self.config, "extra_bounds_training_only": {}}
        with self.assertRaisesRegex(ValueError, "dload"):
            FlowRiskScorer(BOUNDS, config)


class TestNormalisation(unittest.TestCase):
    def test_log_normalisation_bounds_and_direction(self):
        self.assertEqual(normalise(0, 10), 0.0)
        self.assertEqual(normalise(10, 10), 1.0)
        self.assertEqual(normalise(1e9, 10), 1.0)
        self.assertEqual(normalise(-5, 10), 0.0)
        self.assertLess(normalise(2, 10), normalise(5, 10))

    def test_non_finite_or_non_numeric_rejected(self):
        for bad in (float("nan"), float("inf"), "abc", None):
            with self.assertRaises(ValueError):
                normalise(bad, 10)

    def test_fit_bounds_uses_positive_values_only(self):
        frame = pd.DataFrame({name: [0, 0, 0, 5, 7] for name in ALL_COMPONENT_FEATURES})
        bounds = fit_bounds(frame)
        self.assertTrue(all(5 <= b <= 7 for b in bounds.values()))


class TestFlowRiskScorer(unittest.TestCase):
    def setUp(self):
        self.scorer = FlowRiskScorer(BOUNDS)

    def test_certain_normal_quiet_flow_is_low(self):
        result = self.scorer.assess(flow(0), probs(Normal=1.0))
        self.assertEqual(result.components["P_A"], 0.0)
        self.assertEqual(result.components["C_A"], 0.0)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.severity, "Low")
        self.assertTrue(result.provisional)

    def test_components_follow_definitions(self):
        result = self.scorer.assess(flow(10), probs(Normal=0.2, Worms=0.8))
        self.assertAlmostEqual(result.components["P_A"], 0.8)
        self.assertAlmostEqual(result.components["C_A"], 0.8 * 0.9)
        self.assertEqual(result.components["E_X"], 1.0)
        self.assertEqual(result.components["I_P"], 1.0)
        self.assertEqual(result.components["T_I"], 1.0)
        expected = 0.3 * 0.8 + 0.2 * 0.72 + 0.15 + 0.2 + 0.15
        self.assertAlmostEqual(result.score, expected)
        self.assertEqual(result.severity, severity_band(expected))
        self.assertAlmostEqual(sum(result.contributions.values()), result.score)

    def test_monotone_in_attack_probability(self):
        low = self.scorer.assess(flow(1), probs(Normal=0.9, Exploits=0.1)).score
        high = self.scorer.assess(flow(1), probs(Normal=0.1, Exploits=0.9)).score
        self.assertGreater(high, low)

    def test_invalid_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            self.scorer.assess(flow(), {"Normal": 0.5, "DoS": 0.6})
        with self.assertRaises(ValueError):
            self.scorer.assess(flow(), {"DoS": 1.0, "Unknown": 0.0})
        with self.assertRaises(ValueError):
            self.scorer.assess(flow(), {"DoS": 1.0})

    def test_missing_feature_rejected(self):
        row = flow()
        row.pop("rate")
        with self.assertRaisesRegex(ValueError, "rate"):
            self.scorer.assess(row, probs(Normal=1.0))

    def test_output_dict_marks_unvalidated(self):
        out = self.scorer.assess(flow(), probs(Normal=1.0)).as_dict()
        self.assertIn("NOT VALIDATED", out["validation_status"])

    def test_validation_status_comes_from_the_configuration(self):
        config = load_flow_risk_config()
        config["validation_status"] = "Fitted on test labels"
        out = FlowRiskScorer(BOUNDS, config).assess(flow(), probs(Normal=1.0)).as_dict()
        self.assertEqual(out["validation_status"], "Fitted on test labels")


class TestSeverityBand(unittest.TestCase):
    def test_synopsis_boundaries(self):
        self.assertEqual(severity_band(0.0), "Low")
        self.assertEqual(severity_band(0.2499), "Low")
        self.assertEqual(severity_band(0.25), "Medium")
        self.assertEqual(severity_band(0.5), "High")
        self.assertEqual(severity_band(0.75), "Critical")
        self.assertEqual(severity_band(1.0), "Critical")

    def test_custom_thresholds_validated(self):
        self.assertEqual(severity_band(0.3, (0.1, 0.2, 0.9)), "High")
        with self.assertRaises(ValueError):
            severity_band(0.3, (0.5, 0.2, 0.9))


class TestStoredBounds(unittest.TestCase):
    def test_bounds_file_used_training_data_only(self):
        path = Path(__file__).resolve().parents[1] / "results/flow_component_bounds_v1/bounds.json"
        if not path.exists():
            self.skipTest("bounds not generated")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(payload["test_data_used"])
        self.assertIn("training-set", payload["source_file"])
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in payload["bounds"].values()))


if __name__ == "__main__":
    unittest.main()
