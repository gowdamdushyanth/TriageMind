"""Pipeline v6: the learned rule that turns High into Critical, and the priority for the organisation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline.flow_triage import load_pipeline_config
from src.risk.flow_components import load_flow_risk_config
from src.risk.priority import organisational_priority, success_signs
from src.risk.severity_model import CriticalRule, LearnedSeverity

ROOT = Path(__file__).resolve().parents[1]
SERVICES = ("http", "ftp", "ftp-data", "smtp", "pop3", "ssh")
PARTS0 = dict.fromkeys(("P_A", "C_A", "E_X", "I_P", "T_I"), 0.0)


def flow(**changes) -> dict:
    return {"state": "FIN", "service": "http", "dbytes": 150_000, "is_ftp_login": 0} | changes


def fixed_level(level: str) -> LearnedSeverity:
    """A level model that always gives ``level``, so that only the Critical step is tested."""
    model = object.__new__(LearnedSeverity)
    model.names = []
    chances = {name: (0.8 if name == level else 0.1) for name in ("Low", "Medium", "High")}
    model.explain = lambda row: (chances, {})
    return model


class TestCriticalRule(unittest.TestCase):
    rule = CriticalRule(100_000, SERVICES)

    def test_completed_session_with_much_data_back_is_critical(self):
        self.assertIn("136,473 bytes", self.rule.reason(flow(dbytes=136_473)))

    def test_ftp_login_is_enough(self):
        self.assertIn("FTP login", self.rule.reason(flow(service="ftp", dbytes=10, is_ftp_login=1)))

    def test_each_condition_is_needed(self):
        for changed in (flow(dbytes=99_999), flow(state="CON"), flow(service="dns"), flow(service="-")):
            self.assertIsNone(self.rule.reason(changed), changed)

    def test_text_values_are_compared_without_case_or_spaces(self):
        self.assertIsNotNone(self.rule.reason(flow(state=" fin ", service=" HTTP ")))

    def test_only_high_becomes_critical(self):
        for level, expected in (("High", "Critical"), ("Medium", "Medium"), ("Low", "Low")):
            shown = fixed_level(level).assess(flow(), {}, PARTS0, 0.1, 0.75, critical_rule=self.rule)
            self.assertEqual(shown["severity"], expected)
            self.assertEqual(shown["critical_reason"] is not None, expected == "Critical")

    def test_without_a_rule_the_v5_cut_off_applies(self):
        model = fixed_level("High")
        self.assertEqual(model.assess(flow(), {}, PARTS0, 0.80, 0.75)["severity"], "Critical")
        self.assertEqual(model.assess(flow(), {}, PARTS0, 0.70, 0.75)["severity"], "High")

    def test_an_unknown_rule_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "metadata.json").write_text(json.dumps({"rule": "forest"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                CriticalRule.load(Path(folder))


class TestPriority(unittest.TestCase):
    def test_table(self):
        for severity, importance, expected in (("High", "Low", "Medium"), ("High", "Medium", "High"), ("High", "High", "Critical"),
                                               ("Low", "Critical", "High"), ("Critical", "High", "Critical"), ("Low", "Low", "Low"),
                                               ("Medium", "Critical", "High"), ("High", "Critical", "Critical")):
            self.assertEqual(organisational_priority(severity, importance)["priority"], expected, (severity, importance))

    def test_without_importance_the_priority_is_the_severity(self):
        self.assertEqual(organisational_priority("Medium", None)["priority"], "Medium")

    def test_unknown_values_are_refused(self):
        with self.assertRaises(ValueError):
            organisational_priority("Severe", "High")
        with self.assertRaises(ValueError):
            organisational_priority("High", "Very high")


class TestSuccessSigns(unittest.TestCase):
    @staticmethod
    def met(row: dict) -> dict:
        return {s["sign"]: s["met"] for s in success_signs(row)}

    def test_each_sign(self):
        self.assertEqual(self.met(flow()), {"completed_session": True, "important_service": True, "data_returned": True, "ftp_login": False})
        self.assertEqual(self.met(flow(state="INT", service="-", dbytes=9_999, is_ftp_login=1)),
                         {"completed_session": False, "important_service": False, "data_returned": False, "ftp_login": True})

    def test_text_values_are_compared_without_case_or_spaces(self):
        self.assertTrue(self.met(flow(state=" fin ", service="HTTP "))["completed_session"])
        self.assertTrue(self.met(flow(state=" fin ", service="HTTP "))["important_service"])

    def test_missing_fields_count_as_not_met(self):
        self.assertFalse(any(self.met({}).values()))

    def test_the_pipeline_reports_the_signs(self):
        from tests.test_flow_triage_pipeline import make_pipeline, row  # noqa: PLC0415
        report = make_pipeline({"Exploits": 0.9, "Normal": 0.1}).triage(row())
        signs = report["severity"]["success_signs"]
        self.assertEqual([s["sign"] for s in signs], ["completed_session", "important_service", "data_returned", "ftp_login"])
        self.assertEqual([s["met"] for s in signs], [True, False, False, True])  # row(): FIN, service "-", 1 byte back, FTP login 1


class TestSettingsV6(unittest.TestCase):
    def test_v6_changes_only_the_critical_step(self):
        old, new = (load_flow_risk_config(ROOT / f"configs/flow_risk_v{n}.json") for n in (5, 6))
        for key in ("weights", "formula", "t_i_features", "extra_bounds_training_only", "category_criticality", "components", "normalisation"):
            self.assertEqual(old[key], new[key], key)
        self.assertEqual({k: v for k, v in old["severity_thresholds"].items() if k != "status"},
                         {k: v for k, v in new["severity_thresholds"].items() if k != "status"})
        self.assertEqual(old["severity_level"]["model_dir"], new["severity_level"]["model_dir"])
        self.assertEqual(new["severity_level"]["critical_rule_dir"], "models/critical_rule_v6")
        pipeline_old, pipeline_new = load_pipeline_config(ROOT / "configs/flow_pipeline_v5.json"), load_pipeline_config(ROOT / "configs/flow_pipeline_v7.json")
        self.assertEqual(pipeline_new["artifacts"]["risk_config"], "configs/flow_risk_v6.json")
        for key in ("calibrated_classifier", "severity_model", "mapping_confidence_metadata", "retrieval_config"):
            self.assertEqual(pipeline_old["artifacts"][key], pipeline_new["artifacts"][key])

    def test_the_texts_match_the_saved_result(self):
        summary = json.loads((ROOT / "results/critical_rule_v6/summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["adopted_by_the_rule"])
        self.assertEqual(summary["final_rule"], "rubric")
        scores = summary["cross_validated"]["chosen_inside"]
        text = load_flow_risk_config(ROOT / "configs/flow_risk_v6.json")["severity_level"]["critical_rule_validation"]
        for part in (f"Critical recall {scores['critical_recall']:.2f}", f"precision {scores['critical_precision']:.2f}", f"F1 {scores['critical_f1']:.2f}"):
            self.assertIn(part, text)
        self.assertIn(f"{summary['final_setting']:,.0f} bytes", load_flow_risk_config(ROOT / "configs/flow_risk_v6.json")["severity_level"]["critical_rule"])

    def test_the_saved_rule_matches_the_result(self):
        folder = ROOT / "models/critical_rule_v6"
        if not folder.exists():
            self.skipTest("models/ is not in git; scripts/build_app_models_v5.py builds it")
        rule = CriticalRule.load(folder)
        summary = json.loads((ROOT / "results/critical_rule_v6/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(rule.least_bytes, summary["final_setting"])
        self.assertEqual(rule.services, SERVICES)


if __name__ == "__main__":
    unittest.main()
