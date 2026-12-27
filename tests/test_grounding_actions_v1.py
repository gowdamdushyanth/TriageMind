"""The third grounding study: the prompt rule for recommended steps, the comparison and the adoption rule. No model is called."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import grounding_actions_v1 as study  # noqa: E402
from src.ai import prompt_builder_v2 as prompts  # noqa: E402

INPUT = {"title": "t", "category": "c", "log_source": "s", "logs": "a: 1", "retrieved_techniques": []}


def frame(old: list[str], new: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"case_id": f"A{i}", "group": g, "final": a} for g, answers in (("old", old), ("new", new)) for i, a in enumerate(answers)])


def measures(**changes) -> dict:
    good = {"answers_with_a_step": 58, "answers_with_a_technique_outside_the_candidates": 0, "verifier": {"REVIEW_REQUIRED": 60},
            "other_statements_word_check": {"share": 0.1}, "other_statements_entailment_check": {"share": 0.2}}
    return {"old": good, "new": good | changes}


class GroundingActionsTests(unittest.TestCase):
    def test_the_new_rules_are_the_only_change_to_the_strict_prompt(self):
        strict = prompts.build_grounded_prompt_v2(**INPUT, strict_evidence=True)
        new = prompts.build_grounded_prompt_v2(**INPUT, strict_evidence=True, reasoned_actions=True)
        self.assertEqual(new["prompt"].replace(prompts.REASONED_ACTION_RULES, ""), strict["prompt"])
        self.assertEqual((strict["prompt_version"], new["prompt_version"]), (prompts.STRICT_PROMPT_VERSION, prompts.REASONED_ACTIONS_PROMPT_VERSION))
        for wrong in ({"strict_evidence": False}, {"strict_evidence": True, "allow_unretrieved_mappings": True}):
            with self.assertRaises(ValueError):
                prompts.build_grounded_prompt_v2(**INPUT, reasoned_actions=True, **wrong)

    def test_the_reading_follows_the_plan(self):
        alerts = [f"A{i}" for i in range(40)]
        clear = study.compare(frame(["no"] * 15 + ["yes"] * 25, ["yes"] * 40), alerts, 500)
        self.assertEqual((clear["reading"], clear["rates"]["old"]["unsupported"], clear["rates"]["new"]["rate"]), ("lower", 15, 0.0))
        weak = study.compare(frame(["no"] * 3 + ["yes"] * 37, ["yes"] * 38 + ["no"] * 2), alerts, 500)
        self.assertEqual(weak["reading"], "lower in this sample, not shown in general")
        self.assertEqual(study.compare(frame(["yes"] * 40, ["yes"] * 40), alerts, 500)["reading"], "not lower")

    def test_every_condition_of_the_adoption_rule_can_stop_it(self):
        better = {"new_minus_old": {"value": -0.05}}
        self.assertTrue(study.adoption(better, measures())["adopted"])
        self.assertFalse(study.adoption({"new_minus_old": {"value": 0.0}}, measures())["adopted"])
        for change in ({"answers_with_a_step": 53}, {"answers_with_a_technique_outside_the_candidates": 1}, {"verifier": {"REJECTED": 1}},
                       {"other_statements_word_check": {"share": 0.2}}, {"other_statements_entailment_check": {"share": 0.3}}):
            self.assertFalse(study.adoption(better, measures(**change))["adopted"], change)
        without_model = measures()
        for group in without_model:
            without_model[group] = {k: v for k, v in without_model[group].items() if k != "other_statements_entailment_check"}
        self.assertFalse(study.adoption(better, without_model)["adopted"])  # a check that did not run cannot pass


if __name__ == "__main__":
    unittest.main()
