"""The stricter rule for Critical (scripts/select_critical_rule_v8.py) and its hint, and the leave-one-out list of techniques."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
from src.pipeline.flow_triage import load_pipeline_config  # noqa: E402
from src.risk.flow_components import load_flow_risk_config  # noqa: E402
from src.risk.severity_model import CriticalRule  # noqa: E402
from test_critical_rule_v6 import PARTS0, SERVICES, fixed_level, flow  # noqa: E402

METADATA = {"rule": "rubric", "tested_on": "34 new alerts", "setting": 800_000.0, "services": list(SERVICES), "state": ["FIN", "CON"], "ftp_login": False,
            "hint": {"setting": 100_000.0, "services": list(SERVICES), "state": "FIN", "ftp_login": True}}


class TestStricterRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
            cls.rule = CriticalRule.load(Path(folder))

    def test_the_limit_and_both_states(self):
        self.assertIsNotNone(self.rule.reason(flow(dbytes=800_000)))
        self.assertIn("open session (CON)", self.rule.reason(flow(dbytes=900_000, state="CON")))
        for changed in (flow(dbytes=799_999), flow(dbytes=900_000, state="INT"), flow(dbytes=900_000, service="dns")):
            self.assertIsNone(self.rule.reason(changed), changed)

    def test_a_login_alone_gives_only_a_hint(self):
        login = flow(service="ftp", dbytes=10, is_ftp_login=1)
        self.assertIsNone(self.rule.reason(login))
        self.assertIn("FTP login", self.rule.possible(login))

    def test_a_hint_never_changes_the_level(self):
        for level, dbytes, severity, hint in (("High", 150_000, "High", True), ("High", 900_000, "Critical", False),
                                              ("High", 10, "High", False), ("Medium", 150_000, "Medium", False)):
            shown = fixed_level(level).assess(flow(dbytes=dbytes), {}, PARTS0, 0.1, 0.75, critical_rule=self.rule)
            self.assertEqual((shown["severity"], "possible_critical" in shown), (severity, hint), (level, dbytes))
            self.assertEqual("critical_rule_tested_on" in shown, severity == "Critical")

    def test_the_rule_of_v6_has_no_hint_and_keeps_the_login(self):
        rule = CriticalRule.load(ROOT / "models/critical_rule_v6") if (ROOT / "models/critical_rule_v6/metadata.json").exists() else CriticalRule(100_000, SERVICES)
        self.assertIsNone(rule.possible(flow()))
        self.assertIsNotNone(rule.reason(flow(service="ftp", dbytes=10, is_ftp_login=1)))
        self.assertNotIn("possible_critical", fixed_level("High").assess(flow(dbytes=10), {}, PARTS0, 0.1, 0.75, critical_rule=rule))


class TestSettingsV8(unittest.TestCase):
    def test_v8_changes_only_the_critical_step_the_citations_and_the_display(self):
        old, new = (load_pipeline_config(ROOT / f"configs/flow_pipeline_v{n}.json") for n in (7, 8))
        same = lambda c: {k: v for k, v in c.items() if k not in ("pipeline_version", "changes_from_v7", "artifacts", "complete_citations", "entailment_check", "more_candidates",
                                                          "accepted_techniques", "network_check")}  # noqa: E731
        self.assertEqual(same(old), same(new))
        self.assertTrue(new["complete_citations"])
        self.assertEqual({k for k in new["artifacts"] if new["artifacts"][k] != old["artifacts"][k]}, {"risk_config", "critical_rule"})
        risk_old, risk_new = (load_flow_risk_config(ROOT / f"configs/flow_risk_v{n}.json") for n in (6, 8))
        for key in ("weights", "severity_thresholds", "components", "normalisation", "t_i_features"):
            self.assertEqual(risk_old[key], risk_new[key], key)
        self.assertEqual({k for k in risk_new["severity_level"] if risk_new["severity_level"][k] != risk_old["severity_level"].get(k)},
                         {"critical_rule", "critical_rule_dir", "critical_rule_chosen_by", "critical_rule_validation"})

    def test_the_texts_and_the_rule_match_the_saved_result(self):
        saved = json.loads((ROOT / "results/critical_rule_v8/summary.json").read_text(encoding="utf-8"))
        text = load_flow_risk_config(ROOT / "configs/flow_risk_v8.json")["severity_level"]["critical_rule_validation"]
        test, new = saved["round_5_reading"], saved["earlier_610"]["v8"]
        for part in (f"{test['critical']} of {test['alerts']} alerts", f"{new['right']} of its {new['called']} Critical calls"):
            self.assertIn(part, text)
        self.assertTrue(saved["adopted"])
        self.assertEqual({k: saved["rule"][k] for k in METADATA if k != "tested_on"}, {k: v for k, v in METADATA.items() if k != "tested_on"})


class TestResultBlocks(unittest.TestCase):
    """The blocks for results that arrive later: they draw nothing without a file and use the keys that the scripts write."""

    rate = {"value": 0.97, "ci95": [0.95, 0.99]}
    counts = {"right": 4, "called": 5, "critical": 17}
    files = {
        "results/human_study_v1/severity_round5/summary.json": {
            "flows": 34, "exact_agreement_r1_r2": 33, "rated_by_r3": 1, "level_counts": {"Low": 0, "Medium": 0, "High": 3, "Critical": 31},
            "at_least_returned_bytes": {"800000": {"critical": 31, "alerts": 34, "wilson_95": [0.77, 0.97], "reading": "supported"}}},
        "results/critical_rule_v8/summary.json": {
            "earlier_610": {"v6": {"right": 15, "called": 61, "critical": 17}, "v8": counts}, "adopted": True,
            "official_test_file": {"flows": 82332, "called_critical": {"v6": 622, "v8": 40}}},
        "results/human_study_v1/grounding_strict_v1/summary.json": {
            "flows": 60, "items": 1166, "agreement": 0.98, "cohen_kappa": 0.6, "decided_by_third_person": 25, "completion_adopted_by_the_rule": False,
            "results": dict.fromkeys(("rag", "llm_only", "rag_completed", "llm_only_completed"), {"grounded_claim_rate": rate, "unsupported_action_rate": rate}),
            "rag_minus_llm_only": {"grounded_claim_rate": {"value": -0.01, "ci95": [-0.02, 0.01]}},
            "citation_completion": {"rag": {"changed": 33, "repaired": 1, "broken": 2}}},
    }

    def words(self, name: str, files: dict) -> str:
        from app.views import results_added as added

        with mock.patch.object(added.store, "load", files.get), mock.patch.object(added, "st") as st, mock.patch.object(added, "ui") as ui:
            getattr(added, name)()
            return " ".join(str(call) for call in [*st.mock_calls, *ui.mock_calls])

    def test_round_5(self):
        self.assertEqual(self.words("severity_round5", {}), "")
        text = self.words("severity_round5", self.files)
        for part in ("agreed on 33", "31 Critical", "15 of 61 → 4 of 5", "622 → 40", "is used in the app"):
            self.assertIn(part, text)

    def test_second_gemini_review(self):
        self.assertEqual(self.words("second_gemini_review", {}), "")
        text = self.words("second_gemini_review", self.files)
        for part in ("1,166 items", "-1.0 points (-2.0 to +1.0)", "1 became supported and 2 lost support", "it is not used"):
            self.assertIn(part, text)


class TestLearnedLists(unittest.TestCase):
    def test_a_flow_never_sees_its_own_ratings(self):
        from evaluate_attack_mapping_baselines_v2 import learned_lists

        lists = learned_lists(["a", "b", "c"], {"a": "DoS", "b": "DoS", "c": "Exploits"}, {"a": {"T1"}, "b": {"T2"}, "c": {"T3"}})
        self.assertEqual(lists["a"], ["T2", "T3"])  # the same category first, its own T1 never
        self.assertNotIn("T3", lists["c"])


if __name__ == "__main__":
    unittest.main()
