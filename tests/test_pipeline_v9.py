"""Pipeline v9: the lower limit for Critical that round 6 supports, and the prompt rules for recommended steps."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests")]
from src.ai import prompt_builder_v2 as prompts  # noqa: E402
from src.pipeline.flow_triage import STUDY_CONFIG, load_pipeline_config  # noqa: E402
from src.risk.flow_components import load_flow_risk_config  # noqa: E402
from src.risk.severity_model import CriticalRule  # noqa: E402
from test_critical_rule_v6 import PARTS0, fixed_level, flow  # noqa: E402
from test_critical_rule_v8 import METADATA  # noqa: E402
from test_flow_triage_pipeline import make_pipeline, row  # noqa: E402

LOWER = {"setting": 400_000.0, "categories": ["Exploits", "Worms"]}


def saved(name: str) -> dict:
    return json.loads((ROOT / "results" / name / "summary.json").read_text(encoding="utf-8"))


class TestLowerLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "metadata.json").write_text(json.dumps({**METADATA, "lower": LOWER}), encoding="utf-8")
            cls.rule = CriticalRule.load(Path(folder))

    def test_the_lower_limit_is_only_for_the_tested_categories(self):
        for category, dbytes, critical in (("Exploits", 400_000, True), ("Worms", 799_999, True), ("Exploits", 399_999, False), ("DoS", 799_999, False),
                                           (None, 799_999, False), ("DoS", 800_000, True), ("Exploits", 800_000, True)):
            self.assertEqual(self.rule.reason(flow(dbytes=dbytes), category) is not None, critical, (category, dbytes))
        self.assertIn("at least 400,000, the limit for Exploits and Worms", self.rule.reason(flow(dbytes=500_000), "Exploits"))
        for changed in (flow(dbytes=500_000, state="INT"), flow(dbytes=500_000, service="dns")):
            self.assertIsNone(self.rule.reason(changed, "Exploits"))

    def test_the_category_is_the_answer_of_the_classifier(self):
        for chances, severity in (({"Exploits": 0.7, "Normal": 0.3}, "Critical"), ({"DoS": 0.6, "Exploits": 0.4}, "High")):
            shown = fixed_level("High").assess(flow(dbytes=500_000), chances, PARTS0, 0.1, 0.75, critical_rule=self.rule)
            self.assertEqual((shown["severity"], "possible_critical" in shown), (severity, severity == "High"), chances)
        self.assertEqual(fixed_level("Medium").assess(flow(dbytes=500_000), {"Exploits": 1.0}, PARTS0, 0.1, 0.75, critical_rule=self.rule)["severity"], "Medium")


class TestSettings(unittest.TestCase):
    def test_v9_changes_only_the_critical_step_and_the_prompt(self):
        old, new = (load_pipeline_config(ROOT / f"configs/flow_pipeline_v{n}.json") for n in (8, 9))
        self.assertEqual({k for k in {*old, *new} if old.get(k) != new.get(k)}, {"pipeline_version", "changes_from_v8", "artifacts", "strict_evidence", "reasoned_actions"})
        self.assertEqual({k for k in new["artifacts"] if new["artifacts"][k] != old["artifacts"][k]}, {"risk_config", "critical_rule"})
        risk_old, risk_new = (load_flow_risk_config(ROOT / f"configs/flow_risk_v{n}.json") for n in (8, 9))
        self.assertEqual({k for k in risk_new if risk_new[k] != risk_old.get(k)}, {"config_id", "supersedes", "status", "validation_status", "severity_level"})
        self.assertEqual({k for k in risk_new["severity_level"] if risk_new["severity_level"][k] != risk_old["severity_level"].get(k)},
                         {"validation_status", "critical_rule", "critical_rule_dir", "critical_rule_chosen_by", "critical_rule_validation"})  # the first is a text

    def test_the_texts_and_the_rule_match_the_saved_results(self):
        decided, sixth = saved("critical_rule_v9"), saved("human_study_v1/severity_round6")
        self.assertTrue(decided["adopted"])
        self.assertEqual(sixth["groups"]["medium"]["reading"], "supported")
        self.assertEqual(decided["rule"]["lower"], LOWER)
        text, medium, before = (load_flow_risk_config(ROOT / "configs/flow_risk_v9.json")["severity_level"]["critical_rule_validation"], sixth["groups"]["medium"],
                                decided["earlier_rounds"]["v9"]["earlier_610"])
        for part in (f"{medium['critical']} of {medium['alerts']} Exploits and Worms alerts", f"{before['right']} of its {before['called']} Critical calls"):
            self.assertIn(part, text)
        self.assertTrue(saved("human_study_v1/grounding_actions_v1")["adoption"]["adopted"])

    def test_the_status_text_names_the_tests_on_new_alerts(self):
        third, fourth = saved("human_study_v1/severity_critical80")["models"]["app"], saved("human_study_v1/severity_round4")["models"]["app_v6"]
        risk = load_flow_risk_config(ROOT / "configs/flow_risk_v9.json")
        for text in (risk["validation_status"], risk["severity_level"]["validation_status"]):
            self.assertIn(f"(macro-F1 {third['macro_f1']['mean']:.2f} and {fourth['macro_f1']['mean']:.2f})", text)
            self.assertNotIn("no unused ratings remain", text)


class TestPrompt(unittest.TestCase):
    def sent(self, settings: dict, **options) -> str:
        pipeline, prompts_sent = make_pipeline({"Exploits": 0.9, "Normal": 0.1}), []
        pipeline.config = {**pipeline.config, **settings}
        pipeline.triage(row(), generator=lambda text: prompts_sent.append(text) or "{}", **options)
        return prompts_sent[0]

    def test_the_settings_choose_the_prompt_and_an_option_overrides_them(self):
        both = {"strict_evidence": True, "reasoned_actions": True}
        first, new = self.sent({}), self.sent(both)
        self.assertNotIn(prompts.STRICT_EVIDENCE_RULES, first)
        self.assertEqual(new.replace(prompts.STRICT_EVIDENCE_RULES + prompts.REASONED_ACTION_RULES, ""), first)
        self.assertEqual(self.sent(both, strict_evidence=False), first)
        self.assertNotIn(prompts.REASONED_ACTION_RULES, self.sent(both, reasoned_actions=False))

    def test_the_app_uses_the_new_prompt_and_the_studies_keep_theirs(self):
        self.assertTrue(load_pipeline_config()["strict_evidence"] and load_pipeline_config()["reasoned_actions"])
        for path in (STUDY_CONFIG, ROOT / "configs/flow_pipeline_v6.json"):
            self.assertFalse({"strict_evidence", "reasoned_actions"} & set(load_pipeline_config(path)))


class TestResultBlocks(unittest.TestCase):
    def words(self, name: str, load) -> str:
        from app.views import results_added as added

        with mock.patch.object(added.store, "load", load), mock.patch.object(added, "st") as st, mock.patch.object(added, "ui") as ui:
            getattr(added, name)()
            return " ".join(str(call) for call in [*st.mock_calls, *ui.mock_calls])

    def test_round_6_and_the_recommended_steps(self):
        load = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))  # noqa: E731
        for name, parts in (("severity_round6", ("98 flows are now Critical instead of 40", "only 5 of the 14", "reviewer 1 rated 11 of the 22", "reviewer 2 rated 21 so")),
                            ("recommended_steps", ("9.6% → 2.6%", "2 of 76", "-6.9 points", "-13.4 to -0.6", "1.9 → 1.3", "is used in the app"))):
            self.assertEqual(self.words(name, lambda path: None), "")
            text = self.words(name, load)
            for part in parts:
                self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main()
